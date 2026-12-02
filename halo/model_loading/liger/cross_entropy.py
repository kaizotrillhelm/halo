"""Liger-backed cross-entropy scoped to ``transformers.loss.loss_utils``, the fused-loss forward every
toolkit causal-LM spec installs, and the fused head loss a caller scoring hidden states itself runs."""

from __future__ import annotations

import functools
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from liger_kernel.transformers import LigerCrossEntropyLoss
from liger_kernel.transformers.functional import liger_fused_linear_cross_entropy
from liger_kernel.transformers.model.loss_utils import LigerForCausalLMLoss, unpack_cross_entropy_result
from liger_kernel.transformers.model.output_classes import LigerMoeCausalLMOutputWithPast
from transformers.loss import loss_utils
from trl.trainer.utils import entropy_from_logits

from halo.kernels.logprobs import LABEL_IGNORE_INDEX, chunked_token_sum, cross_entropy_sum, logit_chunk_rows
from halo.kernels.sft_head import fused_bf16_ce_metrics_bwd, scale_saved_grad_inplace
from halo.models.head_transform import HeadTransform, resolve_head_transform, resolve_head_transform_spec
from halo.models.introspection.config_access import get_config_field
from halo.models.introspection.unwrapping import base_transformers_model
from halo.models.upstream.upstream_guard import resolve_cache_name, takes_legacy_cache_names

# Captured before any patch so the CPU / unsupported-kwarg fallback below cannot recurse.
_TORCH_CROSS_ENTROPY = F.cross_entropy


@functools.lru_cache(maxsize=1)
def _default_ce():
    return LigerCrossEntropyLoss(ignore_index=LABEL_IGNORE_INDEX, reduction="mean")


def liger_cross_entropy(
    input: torch.Tensor,
    target: torch.Tensor,
    weight: torch.Tensor | None = None,
    size_average: bool | None = None,
    ignore_index: int = LABEL_IGNORE_INDEX,
    reduce: bool | None = None,
    reduction: str = "mean",
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    """Drop-in ``F.cross_entropy`` backed by Liger; CPU tensors and deprecated ``size_average``/``reduce`` stay on
    torch, as Liger is Triton/CUDA-only."""
    if not input.is_cuda or size_average is not None or reduce is not None:
        return _TORCH_CROSS_ENTROPY(
            input,
            target,
            weight=weight,
            size_average=size_average,
            ignore_index=ignore_index,
            reduce=reduce,
            reduction=reduction,
            label_smoothing=label_smoothing,
        )
    if weight is not None or (ignore_index, reduction, label_smoothing) != (LABEL_IGNORE_INDEX, "mean", 0.0):
        return LigerCrossEntropyLoss(
            weight=weight,
            ignore_index=ignore_index,
            reduction=reduction,
            label_smoothing=label_smoothing,
        )(input, target)
    return _default_ce()(input, target)


class _AttributeOverride:
    """Read-through view of a module with attributes replaced; writes reach the wrapped module, so a later writer
    through ``torch.nn`` (upstream Liger's appliers) mutates the real one."""

    def __init__(self, wrapped, **overrides):
        object.__setattr__(self, "_wrapped", wrapped)
        object.__setattr__(self, "_overrides", overrides)

    def __getattr__(self, name: str):
        overrides = self.__dict__["_overrides"]
        return overrides[name] if name in overrides else getattr(self.__dict__["_wrapped"], name)

    def __setattr__(self, name: str, value) -> None:
        setattr(self.__dict__["_wrapped"], name, value)


# ``loss_utils`` reaches cross-entropy only as ``nn.functional.cross_entropy``, so overriding its ``nn`` global
# redirects that call alone. Assigning ``torch.nn.functional.cross_entropy`` would swap the kernel process-wide,
# including CP's fp32 loss and any 3-D or soft-target call, which this replacement cannot serve.
_LOSS_UTILS_NN = _AttributeOverride(
    nn, functional=_AttributeOverride(nn.functional, cross_entropy=liger_cross_entropy)
)


def patch_loss_utils_cross_entropy() -> None:
    """Route ``transformers.loss.loss_utils``' cross-entropy through Liger. Idempotent."""
    loss_utils.nn = _LOSS_UTILS_NN


def _resolve_fused_scoring(model: nn.Module, skip_logits: bool | None, has_labels: bool) -> tuple[bool, HeadTransform]:
    """Whether a forward scores through the fused loss (unset, a training forward with labels does), and the family's
    head transform; checked before the backbone runs."""
    if skip_logits and not has_labels:
        raise ValueError("skip_logits is True, but labels and shift_labels are None")
    if skip_logits is None:
        skip_logits = model.training and has_labels
    transform = resolve_head_transform_spec(type(model)).transform(model.config)
    if skip_logits and (transform.softcap is not None or transform.vocab_size is not None):
        raise ValueError(
            f"Liger fused_linear_cross_entropy cannot reproduce the head of {type(model).__name__} "
            f"({transform}): the fused loss contracts the hidden states with lm_head.weight directly, "
            f"so a softcap or a vocabulary cut would be dropped. Set fused_linear_cross_entropy: false "
            f"in liger_kernel_config."
        )
    return skip_logits, transform


def _resolve_router_logits_flag(model: nn.Module, explicit: bool | None, router_aux_loss_in_head: bool) -> bool | None:
    """The ``output_router_logits`` to forward as the family's head does: an explicit value as given, True where only
    the config asks, else ``None`` (the backbone resolves an omitted flag from the config)."""
    requested = explicit if explicit is not None else get_config_field(model.config, "output_router_logits", False)
    if requested and router_aux_loss_in_head:
        raise ValueError(
            f"Liger fused_linear_cross_entropy on {type(model).__name__} requires "
            f"output_router_logits=False: the fused loss replaces the lm_head projection the "
            f"family's own head runs before assembling a router aux loss, so nothing would add "
            f"that term to the objective. Use moe_balancing: bias_update (or none), or set "
            f"fused_linear_cross_entropy: false in liger_kernel_config."
        )
    if explicit is not None:
        return explicit
    return True if requested else None


def _fused_causal_lm_loss(
    model: nn.Module, transform, hidden_states: torch.Tensor, labels, shift_labels, kwargs: dict
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """The fused loss and token accuracy over the kept hidden states, the logit scale folded onto them."""
    if getattr(model.lm_head, "bias", None) is not None:
        raise ValueError(
            f"Liger fused_linear_cross_entropy computes logits from lm_head.weight alone, but "
            f"{type(model).__name__} carries an lm_head bias — the fused loss would silently "
            f"differ from the unfused one. Set fused_linear_cross_entropy: false for this "
            f"checkpoint."
        )
    # LigerForCausalLMLoss applies the shift, the `num_items_in_batch` normalisation matching ForCausalLMLoss (a mean
    # would normalise per-rank, scaling the loss by world_size), and the token accuracy TRL reads under
    # use_liger_kernel.
    fused_hidden_states = transform.scale_hidden(hidden_states)
    if transform.logit_scale is not None:
        fused_hidden_states = fused_hidden_states * transform.logit_scale
    result = LigerForCausalLMLoss(
        hidden_states=fused_hidden_states,
        lm_head_weight=model.lm_head.weight,
        labels=labels,
        shift_labels=shift_labels,
        # Off the head, as a composite wrapper's `config.hidden_size` is the wrapper's.
        hidden_size=model.lm_head.weight.shape[-1],
        **kwargs,
    )
    loss, _, token_accuracy, _ = unpack_cross_entropy_result(result)
    return loss, token_accuracy


def build_lce_forward(router_aux_loss_in_head: bool = False, fp32_logits: bool = False) -> Callable:
    """A fused-loss ``forward`` applying the family's head transform. A logit scale folds onto the hidden states
    (``(s·h) @ Wᵀ == s·(h @ Wᵀ)``), bit-exact in bf16 for power-of-two scales; a softcap or vocabulary cut is refused.
    ``router_aux_loss_in_head`` refuses ``output_router_logits``, since nothing would add that term to the
    objective. ``fp32_logits`` casts the logits of a forward that returns them, as the family's own head does. The
    backbone takes and returns the cache under the name its forward declares, since remote code keeps the legacy one."""

    @takes_legacy_cache_names
    def lce_forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        skip_logits: bool | None = None,
        **kwargs,
    ) -> LigerMoeCausalLMOutputWithPast:
        shift_labels = kwargs.pop("shift_labels", None)
        # From kwargs: `honors_router_logits_flag` looks for this parameter on the forward, and declaring it would
        # report that a family whose head lacks it honors the flag, moving its router balancing off `bias_update`.
        explicit_router_logits = kwargs.pop("output_router_logits", None)
        skip_logits, transform = _resolve_fused_scoring(
            self, skip_logits, labels is not None or shift_labels is not None
        )
        router_logits_flag = _resolve_router_logits_flag(self, explicit_router_logits, router_aux_loss_in_head)
        if router_logits_flag is not None:
            kwargs["output_router_logits"] = router_logits_flag

        cache_name = resolve_cache_name(self.model.forward)
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **{cache_name: cache},
            **kwargs,
        )

        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        kept_hidden_states = outputs.last_hidden_state[:, slice_indices, :]
        logits = loss = token_accuracy = None
        if skip_logits:
            loss, token_accuracy = _fused_causal_lm_loss(
                self, transform, kept_hidden_states, labels, shift_labels, kwargs
            )
        else:
            logits = transform.project(self.lm_head, kept_hidden_states)
            if fp32_logits:
                logits = logits.float()
            if labels is not None or shift_labels is not None:
                loss = self.loss_function(
                    logits=logits, labels=labels, shift_labels=shift_labels, vocab_size=logits.shape[-1], **kwargs
                )

        # Liger's own output class: TRL reads token_accuracy off it whenever use_liger_kernel is on.
        return LigerMoeCausalLMOutputWithPast(
            loss=loss,
            aux_loss=None,
            token_accuracy=token_accuracy,
            logits=logits,
            cache=getattr(outputs, cache_name),
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            router_logits=getattr(outputs, "router_logits", None),
        )

    return lce_forward


class FusedHeadLossUnavailable(ValueError):
    """Liger's fused linear cross-entropy cannot reproduce a model's head path; the message says why."""


def fused_head_ce_sum(
    head: nn.Linear,
    transform: HeadTransform,
    hidden: torch.Tensor,
    targets: torch.Tensor,
    *,
    frozen_head: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The fp32 cross-entropy summed over the rows of ``hidden`` under ``transform.project(head, hidden)``, and each
    supervised row's argmax (``-1`` when ignored), through Liger's fused linear cross-entropy: a loop over row chunks,
    each a head GEMM and a Triton cross-entropy kernel that writes the gradients in the forward, so no ``[N, V]`` logits
    plane exists. A logit scale needs a bias-free head; the softcap runs in the cross-entropy kernel. ``frozen_head``
    leaves the head out of the graph, as Liger keys the weight gradient on the weight's ``requires_grad``."""
    weight, bias = transform.kept_rows(head.weight, head.bias)
    if frozen_head:
        weight, bias = weight.detach(), None if bias is None else bias.detach()
    fused_hidden = transform.scale_hidden(hidden)
    if transform.logit_scale is not None:
        fused_hidden = fused_hidden * transform.logit_scale
    result = liger_fused_linear_cross_entropy(
        fused_hidden,
        weight,
        targets,
        bias,
        ignore_index=LABEL_IGNORE_INDEX,
        reduction="sum",
        softcap=transform.softcap,
        accum_dtype=torch.float32,
        return_predicted_tokens=True,
    )
    return result.loss, result.predicted_tokens


def fused_head_loss(model: nn.Module) -> Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """:func:`fused_head_ce_sum` bound to ``model``'s head. Raises :class:`FusedHeadLossUnavailable` on a PEFT tuner or
    a low-precision module on the output embedding, an unverifiable head path, or a logit scale over a biased head."""
    base = base_transformers_model(model)
    head = base.get_output_embeddings()
    if not isinstance(head, nn.Linear) or type(head).forward is not nn.Linear.forward:
        raise FusedHeadLossUnavailable(
            f"{type(base).__name__}'s output embedding is a {type(head).__name__}, not a plain nn.Linear"
        )
    if any(getattr(module, "base_layer", None) is head for module in base.modules()):
        raise FusedHeadLossUnavailable(
            f"a PEFT tuner wraps {type(base).__name__}'s output embedding, whose delta the kernel would drop"
        )
    try:
        transform = resolve_head_transform(base)
    except (TypeError, ValueError) as error:
        raise FusedHeadLossUnavailable(str(error)) from error
    if transform.logit_scale is not None and head.bias is not None:
        raise FusedHeadLossUnavailable(
            f"{type(base).__name__}'s logit scale multiplies a biased head, so it cannot fold onto the hidden states"
        )
    return functools.partial(fused_head_ce_sum, head, transform)


def head_token_ce_sum(model: nn.Module, *, fused: bool) -> Callable[..., torch.Tensor]:
    """``(hidden [N, H], targets [N], *, frozen_head) -> fp32 CE sum`` under ``model``'s head path, for hidden states
    the forward's own loss does not score: Liger's fused linear cross-entropy where ``fused`` and the rows sit on a GPU,
    else chunked fp32 logits, the fallback CP and PP use. An empty plane skips Liger, whose chunking divides by its
    length."""
    base = base_transformers_model(model)
    head = base.get_output_embeddings()
    transform = resolve_head_transform(base)
    chunk_rows = logit_chunk_rows(head.out_features)
    fused_loss = fused_head_loss(base) if fused else None

    def chunk_ce(frozen_head: bool, hidden: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        project = head
        if frozen_head:
            weight, bias = head.weight.detach(), None if head.bias is None else head.bias.detach()
            project = functools.partial(F.linear, weight=weight, bias=bias)
        return cross_entropy_sum(transform.project(project, hidden), targets)

    def score(hidden: torch.Tensor, targets: torch.Tensor, *, frozen_head: bool = False) -> torch.Tensor:
        if fused_loss is not None and hidden.is_cuda and targets.numel() > 0:
            return fused_loss(hidden, targets, frozen_head=frozen_head)[0]
        return chunked_token_sum(functools.partial(chunk_ce, frozen_head), hidden, targets, chunk_rows)

    return score


# Cap each bf16/fp16 head logits tile at 512 MiB (1024 rows at 262k vocab, 4096 rows at <=65k vocab) so GEMMs stay
# Tensor-Core compute-bound (>700 FLOPs/byte) while saving 1.5 GiB on large-vocabulary heads.
SFT_HEAD_TILE_ROWS = 4096
SFT_HEAD_MAX_TILE_BYTES = 512 * 1024 * 1024


def sft_head_tile_rows(vocab_size: int) -> int:
    if vocab_size <= 0:
        return SFT_HEAD_TILE_ROWS
    max_rows = SFT_HEAD_MAX_TILE_BYTES // (2 * vocab_size)
    aligned = max(512, (max_rows // 256) * 256)
    return min(SFT_HEAD_TILE_ROWS, aligned)


@dataclass(frozen=True)
class CompactedHeadMetrics:
    """Detached GPU counters from a compacted SFT head forward; read by ``_record_loss_metrics`` with no host sync."""

    correct: torch.Tensor
    tokens: torch.Tensor
    entropy_sum: torch.Tensor


class _TiledCompactedHeadCE(torch.autograd.Function):
    """4096-row tiled GEMM + 1-pass bf16-in-place Triton CE, accuracy, entropy and grad over compacted rows."""

    @staticmethod
    def forward(
        ctx,
        scaled: torch.Tensor,
        targets: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        loss_factor: torch.Tensor,
        logit_scale: float | None,
        softcap: float | None,
        tile_rows: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n_rows = targets.numel()
        need_d_scaled = scaled.requires_grad
        need_d_weight = weight.requires_grad
        need_d_bias = bias is not None and bias.requires_grad
        need_grad = need_d_scaled or need_d_weight or need_d_bias

        loss_sum = torch.zeros((), device=scaled.device, dtype=torch.float32)
        corr_sum = torch.zeros((), device=scaled.device, dtype=torch.long)
        ent_sum = torch.zeros((), device=scaled.device, dtype=torch.float32)

        d_scaled = torch.empty_like(scaled) if need_d_scaled else None
        d_weight: torch.Tensor | None = None
        d_bias = torch.zeros(bias.shape, device=bias.device, dtype=torch.float32) if need_d_bias else None
        factor_fp32 = loss_factor.to(device=scaled.device, dtype=torch.float32)

        for start in range(0, n_rows, tile_rows):
            end = min(start + tile_rows, n_rows)
            h_tile = scaled[start:end]
            t_tile = targets[start:end]
            raw = F.linear(h_tile, weight, bias)
            if not raw.is_contiguous():
                raw = raw.contiguous()
            compute_dtype = raw.dtype

            if compute_dtype in (torch.bfloat16, torch.float16):
                tile_loss, tile_corr, tile_ent = fused_bf16_ce_metrics_bwd(
                    raw,
                    t_tile,
                    factor_fp32,
                    logit_scale=logit_scale,
                    softcap=softcap,
                    write_grad=need_grad,
                )
                loss_sum = loss_sum + tile_loss
                corr_sum = corr_sum + tile_corr
                ent_sum = ent_sum + tile_ent
                grad_c = raw
            else:
                # fp32 master head without autocast: exact fp32 fused kernel fallback.
                raw_bf16 = raw.to(torch.bfloat16)
                tile_loss, tile_corr, tile_ent = fused_bf16_ce_metrics_bwd(
                    raw_bf16,
                    t_tile,
                    factor_fp32,
                    logit_scale=logit_scale,
                    softcap=softcap,
                    write_grad=need_grad,
                )
                loss_sum = loss_sum + tile_loss
                corr_sum = corr_sum + tile_corr
                ent_sum = ent_sum + tile_ent
                grad_c = raw_bf16.to(compute_dtype) if need_grad else raw
                del raw_bf16

            if need_grad:
                if need_d_bias:
                    d_bias.add_(grad_c.float().sum(dim=0))
                w_c = weight if weight.dtype == compute_dtype else weight.to(compute_dtype)
                h_c = h_tile if h_tile.dtype == compute_dtype else h_tile.to(compute_dtype)
                if need_d_scaled:
                    if d_scaled.dtype == compute_dtype:
                        torch.matmul(grad_c, w_c, out=d_scaled[start:end])
                    else:
                        d_scaled[start:end].copy_((grad_c @ w_c).to(d_scaled.dtype))
                if need_d_weight:
                    if d_weight is None:
                        d_weight = torch.mm(grad_c.t(), h_c)
                    else:
                        d_weight.addmm_(grad_c.t(), h_c)
            del raw, grad_c

        d_weight_out = None if d_weight is None else d_weight.to(weight.dtype)
        d_bias_out = None if d_bias is None else d_bias.to(bias.dtype)
        ctx.save_for_backward(d_scaled, d_weight_out, d_bias_out)
        ctx.mark_non_differentiable(corr_sum, ent_sum)
        return loss_sum, corr_sum, ent_sum

    @staticmethod
    def backward(ctx, grad_loss: torch.Tensor, _grad_corr, _grad_ent):
        d_scaled, d_weight, d_bias = ctx.saved_tensors
        return (
            scale_saved_grad_inplace(d_scaled, grad_loss),
            None,
            scale_saved_grad_inplace(d_weight, grad_loss),
            scale_saved_grad_inplace(d_bias, grad_loss),
            None,
            None,
            None,
            None,
        )


class _TiledGeneralHeadCE(torch.autograd.Function):
    """Tile-by-tile autograd head CE for softcapped heads, LoRA on ``lm_head``, and CPU tests."""

    @staticmethod
    def forward(
        ctx,
        targets: torch.Tensor,
        loss_factor: torch.Tensor,
        transform: HeadTransform,
        adapter_scalings: tuple[float, ...],
        has_bias: bool,
        adapter_has_bias: tuple[bool, ...],
        tile_rows: int,
        *tensors: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # ``tensors`` layout: scaled, weight, [bias], then per adapter: dropped, lora_a, lora_b, [lora_b_bias].
        cursor = 2 + int(has_bias)
        scaled = tensors[0]
        weight = tensors[1]
        bias = tensors[2] if has_bias else None
        adapter_specs = []
        for scaling, a_has_bias in zip(adapter_scalings, adapter_has_bias, strict=True):
            dropped, lora_a, lora_b = tensors[cursor], tensors[cursor + 1], tensors[cursor + 2]
            cursor += 3
            lora_b_bias = tensors[cursor] if a_has_bias else None
            cursor += int(a_has_bias)
            adapter_specs.append((dropped, lora_a, lora_b, lora_b_bias, scaling))

        n_rows = targets.numel()
        factor_fp32 = loss_factor.to(device=scaled.device, dtype=torch.float32)
        loss_sum = torch.zeros((), device=scaled.device, dtype=torch.float32)
        corr_sum = torch.zeros((), device=scaled.device, dtype=torch.long)
        ent_sum = torch.zeros((), device=scaled.device, dtype=torch.float32)

        grads: list[torch.Tensor | None] = [torch.zeros_like(t) if t.requires_grad else None for t in tensors]
        any_grad = any(t.requires_grad for t in tensors)

        for start in range(0, n_rows, tile_rows):
            end = min(start + tile_rows, n_rows)
            t_tile = targets[start:end]
            with torch.enable_grad():
                h_leaf = scaled[start:end].detach().requires_grad_(scaled.requires_grad)
                drop_leaves = [
                    spec[0][start:end].detach().requires_grad_(spec[0].requires_grad) for spec in adapter_specs
                ]
                logits = F.linear(h_leaf, weight, bias)
                out_dtype = logits.dtype
                for (
                    (_, lora_a, lora_b, lora_b_bias, scaling),
                    d_leaf,
                ) in zip(adapter_specs, drop_leaves, strict=True):
                    delta = F.linear(F.linear(d_leaf, lora_a), lora_b, lora_b_bias)
                    logits = logits + delta * scaling
                logits = transform.scale_logits(logits.to(out_dtype))

                with torch.no_grad():
                    valid = t_tile != LABEL_IGNORE_INDEX
                    corr_sum = corr_sum + ((logits.argmax(dim=-1) == t_tile) & valid).sum()
                    ent_sum = ent_sum + (entropy_from_logits(logits).float() * valid).sum()

                tile_loss = liger_cross_entropy(logits.float(), t_tile, reduction="sum") * factor_fp32
                loss_sum = loss_sum + tile_loss.detach()

                if any_grad and tile_loss.requires_grad:
                    # Build exact leaf list matching ``tensors`` slot order.
                    slot_leaves: list[tuple[int, slice | None, torch.Tensor]] = []
                    if h_leaf.requires_grad:
                        slot_leaves.append((0, slice(start, end), h_leaf))
                    if weight.requires_grad:
                        slot_leaves.append((1, None, weight))
                    if has_bias and bias.requires_grad:
                        slot_leaves.append((2, None, bias))
                    slot = 2 + int(has_bias)
                    for (
                        (_, lora_a, lora_b, lora_b_bias, _),
                        a_has_bias,
                        d_leaf,
                    ) in zip(adapter_specs, adapter_has_bias, drop_leaves, strict=True):
                        if d_leaf.requires_grad:
                            slot_leaves.append((slot, slice(start, end), d_leaf))
                        if lora_a.requires_grad:
                            slot_leaves.append((slot + 1, None, lora_a))
                        if lora_b.requires_grad:
                            slot_leaves.append((slot + 2, None, lora_b))
                        if a_has_bias and lora_b_bias.requires_grad:
                            slot_leaves.append((slot + 3, None, lora_b_bias))
                        slot += 3 + int(a_has_bias)
                    if slot_leaves:
                        leaf_grads = torch.autograd.grad(tile_loss, [item[2] for item in slot_leaves])
                        for (idx, row_slice, _), g in zip(slot_leaves, leaf_grads, strict=True):
                            if row_slice is not None:
                                grads[idx][row_slice].copy_(g)
                            else:
                                grads[idx].add_(g)

        ctx.num_tensors = len(tensors)
        ctx.grad_slots = tuple(i for i, g in enumerate(grads) if g is not None)
        ctx.save_for_backward(*(g for g in grads if g is not None))
        ctx.mark_non_differentiable(corr_sum, ent_sum)
        return loss_sum, corr_sum, ent_sum

    @staticmethod
    def backward(ctx, grad_loss: torch.Tensor, _grad_corr, _grad_ent):
        out: list[torch.Tensor | None] = [None] * ctx.num_tensors
        for slot, saved in zip(ctx.grad_slots, ctx.saved_tensors, strict=True):
            out[slot] = scale_saved_grad_inplace(saved, grad_loss)
        return None, None, None, None, None, None, None, *out


def compacted_head_loss_and_metrics(
    scaled_active: torch.Tensor,
    targets_active: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    transform: HeadTransform,
    loss_factor: torch.Tensor,
    *,
    adapters: tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, float], ...] = (),
    tile_rows: int | None = None,
    valid_tokens: torch.Tensor | None = None,
) -> tuple[torch.Tensor, CompactedHeadMetrics]:
    """Normalized cross-entropy and GPU metrics over ``targets_active`` in VRAM-bounded ``tile_rows`` chunks with zero
    host synchronization; rows holding ``LABEL_IGNORE_INDEX`` contribute zero loss, metrics and gradients."""
    resolved_tile_rows = sft_head_tile_rows(weight.size(0)) if tile_rows is None else tile_rows
    tokens = (
        valid_tokens
        if valid_tokens is not None
        else (targets_active != LABEL_IGNORE_INDEX).sum(dtype=torch.long)
    )
    if scaled_active.is_cuda and not adapters:
        loss, corr, ent = _TiledCompactedHeadCE.apply(
            scaled_active,
            targets_active,
            weight,
            bias,
            loss_factor,
            transform.logit_scale,
            transform.softcap,
            resolved_tile_rows,
        )
        return loss, CompactedHeadMetrics(correct=corr, tokens=tokens, entropy_sum=ent)

    flat_tensors: list[torch.Tensor] = [scaled_active, weight]
    if bias is not None:
        flat_tensors.append(bias)
    scalings: list[float] = []
    has_b_biases: list[bool] = []
    for dropped, lora_a, lora_b, lora_b_bias, scaling in adapters:
        flat_tensors.extend((dropped, lora_a, lora_b))
        has_b = lora_b_bias is not None
        if has_b:
            flat_tensors.append(lora_b_bias)
        scalings.append(scaling)
        has_b_biases.append(has_b)
    loss, corr, ent = _TiledGeneralHeadCE.apply(
        targets_active,
        loss_factor,
        transform,
        tuple(scalings),
        bias is not None,
        tuple(has_b_biases),
        resolved_tile_rows,
        *flat_tensors,
    )
    return loss, CompactedHeadMetrics(correct=corr, tokens=tokens, entropy_sum=ent)
