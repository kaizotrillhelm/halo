"""TRL's SFTTrainer under the trainer spine, with tree packing, router aux-loss weighting, the CP loss and its own loss
metrics, folded across the world once per log."""

import inspect
import logging
import sys
from collections.abc import Callable
from functools import cached_property
from typing import ClassVar

import datasets
import torch
from torch import nn
from transformers import Trainer
from transformers.modeling_outputs import CausalLMOutputWithPast, MoeCausalLMOutputWithPast
from trl import SFTTrainer
from trl.models.utils import _ForwardRedirection
from trl.trainer.utils import entropy_from_logits

from halo.distributed.context_parallel.sequence_chunks import cp_local_targets, cp_shift_against_full_labels
from halo.env import sft_compact_head_enabled
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.model_loading.liger.cross_entropy import CompactedHeadMetrics, compacted_head_loss_and_metrics
from halo.model_loading.liger.dispatch import LIGER_APPLIED_CONFIG_ATTR
from halo.model_loading.parallel.peft_setup import peft_bf16_autocast
from halo.model_loading.tokenizer_setup import resolve_tokenizer
from halo.models.attention.prefix_lm import has_prefix_lm_attention
from halo.models.attention.tree_plan import TREE_ATTENTION_KEY
from halo.models.head_transform import resolve_head_transform
from halo.models.introspection.config_access import get_config_field, model_type_matches
from halo.models.introspection.module_tree import hidden_state_backbone
from halo.models.introspection.unwrapping import base_transformers_model, find_peft_model
from halo.models.moe.balancing import expert_load_token_weights
from halo.models.moe.config_fields import (
    require_router_aux_loss_coef,
    resolve_active_router_aux_loss_coef,
    resolve_expert_count,
    resolve_router_topk,
)
from halo.models.mtp.acceptance import MTP_ACCEPTANCE_GREEDY, MTP_ACCEPTANCE_TV, MTP_SCORED_POSITIONS, MTP_TOP1
from halo.models.mtp.head import find_mtp_head
from halo.runtime.ranks import is_global_main_process
from halo.trainers.construction.ctor_slots import get_ctor_arg, get_ctor_config, resolve_ctor_positions
from halo.trainers.construction.trainer_rules import reject_cp_packed_collator, reject_multi_document_collator
from halo.trainers.distributed_trainer import DistributedTrainerMixin
from halo.trainers.head_projection import resolve_output_embedding
from halo.trainers.hidden_state_forward import ProjectedModel, reject_backbone_without_image_inputs
from halo.trainers.metrics.world_metrics import WorldMetrics

logger = logging.getLogger(__name__)

_CTOR_POSITIONS = resolve_ctor_positions(SFTTrainer, "model", "args", "data_collator", "train_dataset")
_IMAGE_INPUT_KEYS = (
    "pixel_values",
    "pixel_values_videos",
    "image_grid_thw",
    "video_grid_thw",
    "image_sizes",
    "aspect_ratio_ids",
)


class _UniqueIndexSelect(torch.autograd.Function):
    """Row gather over strictly unique ``positions``; backward scatters via ``index_copy_`` with zero atomics."""

    @staticmethod
    def forward(ctx, inp: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(positions)
        ctx.num_rows = inp.size(0)
        return inp.index_select(0, positions)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (positions,) = ctx.saved_tensors
        grad_inp = grad_out.new_zeros((ctx.num_rows, *grad_out.shape[1:]))
        grad_inp.index_copy_(0, positions, grad_out)
        return grad_inp, None


def _hand_trl_a_row_stand_in(ctor_args: tuple, kwargs: dict) -> tuple[tuple, dict, torch.utils.data.Dataset | None]:
    """``(ctor_args, kwargs, rows)``: a map-style torch dataset of collated rows (the token mix) swapped for a one-row
    ``datasets.Dataset`` of its first row, and the dataset to restore after the base init, else ``rows`` None. TRL
    type-checks ``train_dataset`` against the ``datasets`` classes before it reads ``skip_prepare_dataset``, under
    which it reads only the first row's keys."""
    rows = get_ctor_arg(ctor_args, kwargs, "train_dataset", _CTOR_POSITIONS)
    if not isinstance(rows, torch.utils.data.Dataset) or isinstance(
        rows, datasets.Dataset | torch.utils.data.IterableDataset
    ):
        return ctor_args, kwargs, None
    training_args = get_ctor_config(ctor_args, kwargs, _CTOR_POSITIONS)
    if not (getattr(training_args, "dataset_kwargs", None) or {}).get("skip_prepare_dataset"):
        raise ValueError(
            f"train_dataset is a map-style {type(rows).__name__} of collated rows, which TRL's dataset preparation "
            "cannot map over. Pass it with dataset_kwargs={'skip_prepare_dataset': True}, as disable_trl_dataset_prep "
            "sets."
        )
    stand_in = datasets.Dataset.from_list([rows[0]])
    if "train_dataset" in kwargs:
        return ctor_args, {**kwargs, "train_dataset": stand_in}, rows
    slot = _CTOR_POSITIONS["train_dataset"]
    return (*ctor_args[:slot], stand_in, *ctor_args[slot + 1 :]), kwargs, rows


def _replace_chunked_nll_loss_type(training_args) -> None:
    """TRL defaults an unset ``loss_type`` to ``chunked_nll`` when ``use_liger_kernel`` is off, whose forward projects
    ``lm_head`` itself: it skips the family's head transform, the router aux loss and the logits a subclass's loss
    reads."""
    if training_args is None or getattr(training_args, "loss_type", None) != "chunked_nll":
        return
    if is_global_main_process():
        logger.warning(
            "Setting loss_type to 'nll': TRL's 'chunked_nll' replaces the model's forward with its own lm_head "
            "projection, which skips the family's head transform and the router aux loss."
        )
    training_args.loss_type = "nll"


@torch.no_grad()
def _record_loss_metrics(
    metrics: WorldMetrics, outputs, inputs, labels, cp_shard: tuple[int, int] | None, *, training: bool
) -> None:
    """No collective and no host read. ``cp_shard`` is ``(cp_rank, cp_size)`` when the forward covers its chunk alone;
    a non-final rank's last position then predicts the next chunk's first token, as in the loss."""
    logits = getattr(outputs, "logits", None)
    compacted: CompactedHeadMetrics | None = getattr(outputs, "_sft_head_metrics", None)
    if compacted is not None:
        metrics.fraction("mean_token_accuracy", compacted.correct, compacted.tokens)
        metrics.fraction("entropy", compacted.entropy_sum, compacted.tokens)
    elif labels is not None and logits is not None:
        if cp_shard is not None:
            shift_logits, shift_labels = cp_shift_against_full_labels(logits, labels, *cp_shard)
        else:
            # Prompt-learning adapters prepend virtual-token logits the labels do not cover.
            shift_logits, shift_labels = logits[:, logits.size(1) - labels.size(1) : -1], labels[:, 1:]
        mask = shift_labels != LABEL_IGNORE_INDEX
        tokens = mask.sum()
        metrics.fraction("mean_token_accuracy", ((shift_logits.argmax(dim=-1) == shift_labels) & mask).sum(), tokens)
        metrics.fraction("entropy", (entropy_from_logits(shift_logits) * mask).sum(), tokens)
    elif labels is not None and getattr(outputs, "token_accuracy", None) is not None:
        targets = labels[:, 1:] if cp_shard is None else cp_local_targets(labels, *cp_shard)
        tokens = (targets != LABEL_IGNORE_INDEX).sum()
        metrics.fraction("mean_token_accuracy", outputs.token_accuracy * tokens, tokens)
    # The whole batch on every rank, padding-free rows by their length: the flush divides the world sum by the ranks
    # sharing a batch. Only train advances the run's counter; eval contributes a structural zero.
    attention_mask = inputs.get("attention_mask")
    attended = attention_mask.sum() if attention_mask is not None else inputs["input_ids"].numel()
    metrics.sum("attended_tokens", attended * int(training))

    aux_loss = getattr(outputs, "aux_loss", None)
    if aux_loss is not None:
        # mean(): a family whose aux loss arrives per layer must still record one value.
        metrics.fraction("aux_loss", aux_loss.detach().mean(), 1)

    mtp_split = getattr(outputs, "mtp_loss_split", None)
    if mtp_split is not None:
        metrics.fraction("ntp_ce", mtp_split.next_token_sum, mtp_split.next_token_targets)
        metrics.fraction("mtp_ce", mtp_split.head_sum, mtp_split.head_targets)

    acceptance = getattr(outputs, "mtp_acceptance", None)
    if acceptance is not None:
        metrics.fraction(MTP_ACCEPTANCE_TV, acceptance.overlap_sum, acceptance.positions)
        metrics.fraction(MTP_ACCEPTANCE_GREEDY, acceptance.greedy_sum, acceptance.positions)
        metrics.fraction(MTP_TOP1, acceptance.top1_sum, acceptance.positions)
        metrics.sum(MTP_SCORED_POSITIONS, acceptance.positions)


class DistributedSFTTrainer(DistributedTrainerMixin, SFTTrainer):
    SUPPORTS_CP = True
    SUPPORTS_HYBRID_CP = True
    # Canonical last-stage loss; the PP-incompatible knobs are rejected in _split_pipeline_stage.
    PP_REFUSAL = None
    SUPPORTS_LOWP_PRECISION = True
    SUPPORTS_NATIVE_LOWP = True
    # Forwards with ``labels``, so ``*ForCausalLM.forward`` folds the router aux loss into outputs.loss.
    ROUTER_AUX_LOSS_ADDED_BY = "model_forward"
    # False lets loss-only eval take Liger's fused-CE ``skip_logits`` path; a subclass whose loss reads
    # ``outputs.logits`` must flip it (lce_forward returns None there, and raises without labels).
    LOSS_READS_LOGITS: ClassVar[bool] = False
    # False for a subclass whose own loss records none of the loss metrics below: their per-log flush would be a
    # world collective carrying nothing.
    RECORDS_LOSS_METRICS: ClassVar[bool] = True

    def __init__(self, *args, **kwargs):
        _replace_chunked_nll_loss_type(get_ctor_config(args, kwargs, _CTOR_POSITIONS))
        kwargs = self._init_distributed_config(kwargs, ctor_args=args, ctor_positions=_CTOR_POSITIONS)
        collator = get_ctor_arg(args, kwargs, "data_collator", _CTOR_POSITIONS)
        reject_cp_packed_collator(collator, is_cp_mode=self.parallelism_config.is_cp_mode)
        args, kwargs, rows = _hand_trl_a_row_stand_in(args, kwargs)
        super().__init__(*args, **kwargs)
        if rows is not None:
            # Every loader reads the dataset from here at train time; the base init kept the stand-in.
            self.train_dataset = rows
        # On the model the base built, so a model id handed to the constructor is checked too.
        reject_multi_document_collator(collator, getattr(self.model, "config", None))
        if self.parallelism_config.is_cp_mode:
            # The CP loss is its own mean: HF's num_items_in_batch scaling would inflate it cp_size x.
            self.model_accepts_loss_kwargs = False
        self._configure_distributed_modes()
        first_param = next(self.model.parameters(), None)
        if (
            first_param is not None
            and first_param.is_cuda
            and self.parallelism_config.stage_world_size == 1
            and not self._accelerate_manages_wrap
            and not self.parallelism_config.is_pp_mode
            and not self.parallelism_config.is_tp_mode
            and not self.parallelism_config.is_cp_mode
            and not self.parallelism_config.has_ep_group
            and not (self.parallelism_config.needs_ep_layers and self._ep_layers())
        ):
            self.accelerator.clip_grad_norm_ = self._global_norm_clip(
                "Single-GPU", lambda _params: None, defer_to_optimizer=True
            )

        self._loss_metrics = {"train": WorldMetrics(), "eval": WorldMetrics()}

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """Under CP, the wrapper's loss on this rank's chunk. Metrics are recorded for the once-per-log flush, where
        TRL gathers and reads them per micro-batch."""
        self._warn_once_on_empty_labels(inputs)
        prediction_loss_only = inputs.pop("_prediction_loss_only", None)
        inputs["use_cache"] = False
        config = self.parallelism_config
        cp_shard = (self.cp_config.cp_rank, config.cp_size) if config.is_cp_mode else None
        if cp_shard is not None:
            self._pad_to_cp_multiple(inputs)
        # Set aside: HF pops the labels under a label smoother or a compute_loss_func.
        labels = inputs.get("labels")
        if cp_shard is not None:
            # No num_items_in_batch: per-token loss scaling is wrong under CP.
            loss, outputs = Trainer.compute_loss(self, model, inputs, return_outputs=True)
        elif self._can_compact_sft_head(model, inputs, labels, prediction_loss_only):
            loss, outputs = self._compacted_sft_compute_loss(model, inputs, labels, num_items_in_batch)
        else:
            self._add_trl_forward_inputs(inputs, prediction_loss_only)
            tree_plan = inputs.get(TREE_ATTENTION_KEY)
            with expert_load_token_weights(None if tree_plan is None else tree_plan["leaf_count"]):
                loss, outputs = Trainer.compute_loss(
                    self, model, inputs, return_outputs=True, num_items_in_batch=num_items_in_batch
                )
            loss = self._weigh_router_aux_loss(model, loss, outputs, num_items_in_batch)
        training = self.model.training
        _record_loss_metrics(
            self._loss_metrics["train" if training else "eval"], outputs, inputs, labels, cp_shard, training=training
        )
        return (loss, outputs) if return_outputs else loss

    def _sft_compact_stream(self, device: torch.device) -> torch.cuda.Stream:
        streams = getattr(self, "_sft_compact_streams", None)
        if streams is None:
            streams = self._sft_compact_streams = {}
        idx = device.index if device.index is not None else torch.cuda.current_device()
        stream = streams.get(idx)
        if stream is None:
            stream = streams[idx] = torch.cuda.Stream(device=device)
        return stream

    def _sft_projected_model(self, model: nn.Module) -> tuple[ProjectedModel, Callable | None, bool] | None:
        """Cached ``(ProjectedModel, load_balancing_loss_func, accepts_images)`` for hidden-state head compaction."""
        base = base_transformers_model(model)
        cache = getattr(self, "_sft_projected_cache", None)
        if cache is None:
            cache = self._sft_projected_cache = {}
        key = id(base)
        if key not in cache:
            peft_model = find_peft_model(model)
            prompt_learning = peft_model is not None and any(
                getattr(cfg, "is_prompt_learning", False) for cfg in getattr(peft_model, "peft_config", {}).values()
            )
            resolved: tuple[ProjectedModel, Callable | None, bool] | None = None
            if not prompt_learning:
                accepts_images = True
                try:
                    reject_backbone_without_image_inputs(model)
                except ValueError:
                    accepts_images = False
                try:
                    transform = resolve_head_transform(base)
                    projected = ProjectedModel(
                        hidden_state_backbone(model), resolve_output_embedding(model, transform)
                    )
                    if (
                        isinstance(projected.head.linear, nn.Linear)
                        and type(projected.head.linear).forward is nn.Linear.forward
                    ):
                        mod = sys.modules.get(type(base).__module__)
                        resolved = (projected, getattr(mod, "load_balancing_loss_func", None), accepts_images)
                except (TypeError, ValueError):
                    resolved = None
            cache[key] = resolved
        return cache[key]

    def _can_compact_sft_head(
        self, model: nn.Module, inputs: dict, labels: torch.Tensor | None, prediction_loss_only: bool | None
    ) -> bool:
        if not sft_compact_head_enabled():
            return False
        if labels is None or not labels.is_cuda or labels.size(1) < 2 or "shift_labels" in inputs:
            return False
        if self.LOSS_READS_LOGITS or self._pp_runner is not None or self.parallelism_config.is_tp_mode:
            return False
        if (
            self.compute_loss_func is not None
            or self.label_smoother is not None
            or getattr(self.args, "loss_type", "nll") != "nll"
        ):
            return False
        skip_logits = (
            self.model.training
            or self.args.prediction_loss_only
            or (
                self.compute_metrics is None
                and self.preprocess_logits_for_metrics is None
                and prediction_loss_only is not False
            )
        )
        if not skip_logits:
            return False
        base = base_transformers_model(model)
        applied = getattr(base.config, LIGER_APPLIED_CONFIG_ATTR, None)
        liger_loss_on = bool(
            self.args.use_liger_kernel
            or model_type_matches(base.config, "muse_glimmer")
            or (
                isinstance(applied, dict)
                and (applied.get("cross_entropy") or applied.get("fused_linear_cross_entropy"))
            )
        )
        if not liger_loss_on or has_prefix_lm_attention(base.config):
            return False
        if find_mtp_head(base) is not None or (get_config_field(base.config, "mtp_loss_scaling_factor") or 0) > 0:
            return False
        resolved = self._sft_projected_model(model)
        if resolved is None:
            return False
        if not resolved[2] and any(inputs.get(k) is not None for k in _IMAGE_INPUT_KEYS):
            return False
        wants_router = (
            self.aux_loss_enabled
            or bool(get_config_field(base.config, "output_router_logits", False))
            or resolve_active_router_aux_loss_coef(base) > 0
        )
        return not (
            wants_router
            and (
                resolved[1] is None or resolve_expert_count(base.config) <= 0 or resolve_router_topk(base.config) <= 0
            )
        )

    def _compacted_sft_compute_loss(
        self, model: nn.Module, inputs: dict, labels: torch.Tensor, num_items_in_batch
    ) -> tuple[torch.Tensor, CausalLMOutputWithPast]:
        projected, aux_fn, _ = self._sft_projected_model(model)
        base = base_transformers_model(model)
        wants_router = (
            self.aux_loss_enabled
            or bool(get_config_field(base.config, "output_router_logits", False))
            or resolve_active_router_aux_loss_coef(base) > 0
        )
        backbone_inputs = {
            k: v
            for k, v in inputs.items()
            if k not in ("labels", "skip_logits", "return_token_accuracy", "use_token_scaling", "num_items_in_batch")
        }
        if wants_router:
            backbone_inputs["output_router_logits"] = True

        device = labels.device
        main_stream = torch.cuda.current_stream(device)
        compact_stream = self._sft_compact_stream(device)
        compact_stream.wait_stream(main_stream)

        shift_labels_flat = labels[:, 1:].reshape(-1)
        shift_labels_flat.record_stream(compact_stream)
        use_num_items = self.model_accepts_loss_kwargs and num_items_in_batch is not None
        if use_num_items and torch.is_tensor(num_items_in_batch) and num_items_in_batch.is_cuda:
            num_items_in_batch.record_stream(compact_stream)

        # Overlap .nonzero() compaction on a side stream while the host queues the full decoder backbone.
        with torch.cuda.stream(compact_stream):
            active_mask = shift_labels_flat != LABEL_IGNORE_INDEX
            positions = active_mask.nonzero().squeeze(-1)
            if use_num_items:
                denom = (
                    num_items_in_batch.to(device=device, dtype=torch.float32)
                    if torch.is_tensor(num_items_in_batch)
                    else torch.tensor(float(num_items_in_batch), device=device, dtype=torch.float32)
                )
                hf_scale = 1.0
                if self.args.average_tokens_across_devices:
                    hf_scale = float(
                        self.args.n_gpu
                        if self.args.n_gpu > 1
                        else self.accelerator.num_processes // self.get_tp_size()
                    )
                loss_factor = torch.tensor(hf_scale, device=device, dtype=torch.float32) / denom
            else:
                denom = active_mask.sum(dtype=torch.int64).clamp(min=1).to(dtype=torch.float32)
                loss_factor = denom.reciprocal()

        unwrapped = self.accelerator.unwrap_model(model)
        peft_cast = getattr(self, "_peft_has_been_casted_to_bf16", False)
        training = self.model.training
        attention_mask = inputs.get("attention_mask")

        def _forward_compacted(**fwd_inputs):
            with peft_bf16_autocast(peft_cast, self.accelerator.device):
                backbone_out = projected.backbone(**{**fwd_inputs, "use_cache": False})
                cur_stream = torch.cuda.current_stream(device)
                cur_stream.wait_stream(compact_stream)
                positions.record_stream(cur_stream)
                loss_factor.record_stream(cur_stream)

                hidden = backbone_out.last_hidden_state
                projector = projected.head.projector()
                head_inps = projector.head_inputs(hidden, dropout=training)
                offset = hidden.size(1) - labels.size(1)
                shifted_inps = [inp[:, offset:-1, :].reshape(-1, inp.size(-1)) for inp in head_inps]
                if positions.numel() == 0:
                    zero_pos = positions.new_zeros(1)
                    dummy = projector.project(*(_UniqueIndexSelect.apply(inp, zero_pos) for inp in shifted_inps))
                    ce_loss = dummy.float().sum() * 0.0
                    head_metrics = CompactedHeadMetrics(
                        correct=positions.new_zeros((), dtype=torch.long),
                        tokens=positions.new_zeros((), dtype=torch.long),
                        entropy_sum=hidden.new_zeros((), dtype=torch.float32),
                    )
                else:
                    active_inps = [_UniqueIndexSelect.apply(inp, positions) for inp in shifted_inps]
                    active_targets = shift_labels_flat.index_select(0, positions)
                    adapter_tuples = tuple(
                        (dropped, ad.lora_a, ad.lora_b, ad.lora_b_bias, ad.scaling)
                        for ad, dropped in zip(projector.adapters, active_inps[1:], strict=True)
                    )
                    ce_loss, head_metrics = compacted_head_loss_and_metrics(
                        active_inps[0],
                        active_targets,
                        projector.weight,
                        projector.bias,
                        projector.transform,
                        loss_factor,
                        adapters=adapter_tuples,
                    )

                if wants_router:
                    router_logits = getattr(backbone_out, "router_logits", None)
                    aux_loss = aux_fn(
                        router_logits,
                        resolve_expert_count(base.config),
                        resolve_router_topk(base.config),
                        attention_mask,
                    )
                    if use_num_items:
                        weighted = require_router_aux_loss_coef(base.config) * aux_loss.to(ce_loss.dtype)
                        target = weighted / self.current_gradient_accumulation_steps if model.training else weighted
                        total_loss = ce_loss + target
                    else:
                        coef = resolve_active_router_aux_loss_coef(base)
                        total_loss = ce_loss + coef * aux_loss.to(ce_loss.dtype) if coef > 0 else ce_loss
                    out = MoeCausalLMOutputWithPast(loss=total_loss, aux_loss=aux_loss, router_logits=router_logits)
                else:
                    out = CausalLMOutputWithPast(loss=ce_loss)
                object.__setattr__(out, "_sft_head_metrics", head_metrics)
                return out

        redirection = getattr(self, "_forward_redirection", None)
        if redirection is None:
            redirection = self._forward_redirection = _ForwardRedirection()
        tree_plan = inputs.get(TREE_ATTENTION_KEY)
        with expert_load_token_weights(None if tree_plan is None else tree_plan["leaf_count"]):
            outputs = redirection(model, unwrapped, _forward_compacted, **backbone_inputs)
        return outputs["loss"], outputs

    def _add_trl_forward_inputs(self, inputs, prediction_loss_only: bool | None) -> None:
        """The forward inputs ``SFTTrainer.compute_loss`` adds: router logits where TRL weighs the aux loss and, under
        Liger, the skip-logits verdict, token accuracy and DFT's token scaling."""
        if self.aux_loss_enabled:
            inputs["output_router_logits"] = True
        if self.args.use_liger_kernel:
            inputs["skip_logits"] = (
                self.model.training
                or self.args.prediction_loss_only
                or (
                    self.compute_metrics is None
                    and self.preprocess_logits_for_metrics is None
                    and prediction_loss_only is not False
                )
            )
            inputs["return_token_accuracy"] = True
            inputs["use_token_scaling"] = self.args.loss_type == "dft"

    def _pad_to_cp_multiple(self, inputs) -> None:
        """Pad sequence columns in place to a multiple of ``cp_size``, with the tokenizer's pad id (never vocabulary
        token 0) on ``input_ids`` and the ignore index on ``labels``."""
        cp_size = self.parallelism_config.cp_size
        labels = inputs.get("labels")
        if labels is None or labels.shape[1] % cp_size == 0:
            return
        pad_len = cp_size - labels.shape[1] % cp_size
        pad_token_id = resolve_tokenizer(self.processing_class).pad_token_id
        if pad_token_id is None:
            raise ValueError(
                "Context parallelism pads every sequence to a multiple of "
                "context_parallel_size and needs the tokenizer's pad_token_id; the "
                "processing_class passed to the trainer has none. Set one (commonly the "
                "EOS token) rather than padding with vocabulary token 0."
            )
        fills = {"input_ids": pad_token_id, "labels": LABEL_IGNORE_INDEX, "attention_mask": 0, "position_ids": 0}
        for key, fill in fills.items():
            if key in inputs:
                inputs[key] = torch.nn.functional.pad(inputs[key], (0, pad_len), value=fill)

    def _weigh_router_aux_loss(self, model, loss, outputs, num_items_in_batch):
        """``coef x mean(aux)`` per optimizer step, ``coef x aux`` in an eval batch; HF's ``num_items_in_batch`` path
        would weigh the aux mean ``processes x accumulation`` times. The forward adds the term only when handed labels,
        which HF withholds under a label smoother or ``compute_loss_func``; it is then added here alone."""
        aux = outputs.get("aux_loss") if isinstance(outputs, dict) else None
        if aux is None or num_items_in_batch is None:
            return loss
        weighted = require_router_aux_loss_coef(base_transformers_model(model).config) * aux.to(loss.dtype)
        forward_added = weighted if self.label_smoother is None and self.compute_loss_func is None else 0.0
        target = weighted / self.current_gradient_accumulation_steps if model.training else weighted
        # The factor Trainer.compute_loss multiplies a loss by on the num_items_in_batch path.
        if not self.args.average_tokens_across_devices:
            hf_loss_scale = 1
        elif self.args.n_gpu > 1:
            hf_loss_scale = self.args.n_gpu
        else:
            hf_loss_scale = self.accelerator.num_processes // self.get_tp_size()
        return loss - forward_added * hf_loss_scale + target

    def log(self, logs: dict[str, float], start_time: float | None = None):
        """Fold the deferred loss-metric sums into ``_metrics`` before the base trainer averages them."""
        self._drain_loss_metrics()
        super().log(logs, start_time)

    def _drain_loss_metrics(self):
        """COLLECTIVE outside PP. A window with no loss forward anywhere emits nothing rather than a 0.0 accuracy. PP
        records nothing here, so it skips the flush, as does a subclass with :attr:`RECORDS_LOSS_METRICS` off."""
        if self._pp_runner is not None or not self.RECORDS_LOSS_METRICS:
            return
        mode = "train" if self.model.training else "eval"
        world = self._loss_metrics[mode].flush()
        if not world:
            return
        # Every rank records its whole batch, which the ranks of a TP/ETP/CP group share.
        attended = int(world.pop("attended_tokens")) // self.parallelism_config.non_dp_replication_factor
        self._total_train_tokens += attended
        self._metrics[mode]["num_attended_tokens_seen"] = [self._total_train_tokens]
        for key, value in world.items():
            self._metrics[mode][key].append(value)

    @cached_property
    def _forward_accepts_skip_logits(self) -> bool:
        """Whether forward was patched with Liger ``lce_forward``; read at the first eval step, so both the class-level
        patch and TRL's instance-level re-application are visible."""
        model = self._top_level_model()
        try:
            return "skip_logits" in inspect.signature(model.forward).parameters
        except (TypeError, ValueError):
            return False

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        """Route loss-only eval through Liger's fused CE rather than materialize full ``[B, S, vocab]`` fp32 logits;
        every other clause names a consumer that still needs real logits."""
        if (
            prediction_loss_only
            and not self.LOSS_READS_LOGITS
            and not self.parallelism_config.is_cp_mode
            and self.args.use_liger_kernel
            and "skip_logits" not in inputs
            and inputs.get("labels") is not None
            and self._forward_accepts_skip_logits
        ):
            inputs = {**inputs, "skip_logits": True}
        return super().prediction_step(model, inputs, prediction_loss_only, ignore_keys=ignore_keys)
