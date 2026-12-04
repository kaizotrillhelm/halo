"""2D-flattened cuBLASLt LoRA linear forward and backward keeping dropout in activation precision."""

from __future__ import annotations

import types

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.env import fused_lora_linear_enabled

_ORIG_FORWARD_ATTR = "_halo_orig_lora_forward"


class FusedLoRALinearFn(torch.autograd.Function):
    """Single autograd node for ``base_layer(x) + lora_B(dropout(lora_A(x))) * scaling`` on 2D-flattened views."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_base: torch.Tensor,
        bias: torch.Tensor | None,
        lora_a: torch.Tensor,
        lora_b: torch.Tensor,
        scaling: float,
        dropout_p: float = 0.0,
        training: bool = True,
    ) -> torch.Tensor:
        orig_shape = x.shape
        in_dtype = x.dtype
        x_2d = x.reshape(-1, orig_shape[-1])
        if x_2d.dtype != w_base.dtype:
            x_2d = x_2d.to(w_base.dtype)
        out_2d = F.linear(x_2d, w_base, bias)
        if training and dropout_p > 0.0:
            x_drop_2d, drop_mask = torch.ops.aten.native_dropout(x_2d, dropout_p, True)
        else:
            x_drop_2d = x_2d
            drop_mask = None
        h = F.linear(x_drop_2d, lora_a.to(dtype=x_2d.dtype))
        out_2d.addmm_(h, lora_b.to(dtype=x_2d.dtype).t(), beta=1.0, alpha=scaling)
        empty_mask = torch.empty(0, device=x.device, dtype=torch.bool)
        ctx.save_for_backward(x_drop_2d, h, w_base, lora_a, lora_b, drop_mask if drop_mask is not None else empty_mask)
        ctx.has_mask = drop_mask is not None
        ctx.orig_shape = orig_shape
        ctx.in_dtype = in_dtype
        ctx.scaling = scaling
        ctx.dropout_p = dropout_p
        return out_2d.view(*orig_shape[:-1], w_base.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_drop_2d, h, w_base, lora_a, lora_b, mask_saved = ctx.saved_tensors
        scaling: float = ctx.scaling
        g_dtype = w_base.dtype
        grad_c = grad_out.reshape(-1, grad_out.shape[-1])
        if grad_c.dtype != g_dtype:
            grad_c = grad_c.to(g_dtype)
        grad_h = F.linear(grad_c, lora_b.to(dtype=g_dtype).t())
        grad_b = (
            torch.matmul(grad_c.float().t(), h.float()).mul_(scaling).to(lora_b.dtype)
            if ctx.needs_input_grad[4]
            else None
        )
        grad_a = (
            torch.matmul(grad_h.float().t(), x_drop_2d.float()).mul_(scaling).to(lora_a.dtype)
            if ctx.needs_input_grad[3]
            else None
        )
        grad_x = None
        if ctx.needs_input_grad[0]:
            grad_x_2d = F.linear(grad_c, w_base.t())
            if not ctx.has_mask:
                grad_x_2d.addmm_(grad_h, lora_a.to(dtype=g_dtype), beta=1.0, alpha=scaling)
            else:
                dx_lora = torch.ops.aten.native_dropout_backward(
                    F.linear(grad_h, lora_a.to(dtype=g_dtype).t()), mask_saved, 1.0 / (1.0 - ctx.dropout_p)
                )
                grad_x_2d.add_(dx_lora, alpha=scaling)
            grad_x = grad_x_2d.view(ctx.orig_shape).to(ctx.in_dtype)
        return grad_x, None, None, grad_a, grad_b, None, None, None


def _fused_lora_forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
    orig = getattr(self, _ORIG_FORWARD_ATTR)
    if args or kwargs or not fused_lora_linear_enabled() or self.disable_adapters or self.merged:
        return orig(x, *args, **kwargs)
    active = self.active_adapters
    if len(active) != 1 or active[0] not in self.lora_A:
        return orig(x, *args, **kwargs)
    adapter = active[0]
    if (
        getattr(self, "use_dora", {}).get(adapter, False)
        or getattr(self, "lora_variant", {}).get(adapter) is not None
        or (getattr(self, "lora_magnitude_vector", None) and self.lora_magnitude_vector.get(adapter) is not None)
    ):
        return orig(x, *args, **kwargs)
    base = self.base_layer
    lora_a_mod = self.lora_A[adapter]
    lora_b_mod = self.lora_B[adapter]
    drop_mod = self.lora_dropout[adapter]
    if not (isinstance(base, nn.Linear) and isinstance(lora_a_mod, nn.Linear) and isinstance(lora_b_mod, nn.Linear)):
        return orig(x, *args, **kwargs)
    if lora_a_mod.bias is not None or lora_b_mod.bias is not None:
        return orig(x, *args, **kwargs)
    w_base, bias = base.weight, base.bias
    w_a, w_b = lora_a_mod.weight, lora_b_mod.weight
    if any(type(t) not in (torch.Tensor, nn.Parameter) for t in (w_base, w_a, w_b)):
        return orig(x, *args, **kwargs)
    if w_base.requires_grad or (bias is not None and bias.requires_grad):
        return orig(x, *args, **kwargs)
    if isinstance(drop_mod, nn.Identity):
        dropout_p = 0.0
    elif isinstance(drop_mod, nn.Dropout) and not drop_mod.inplace and 0.0 <= drop_mod.p < 1.0:
        dropout_p = float(drop_mod.p)
    else:
        return orig(x, *args, **kwargs)
    return FusedLoRALinearFn.apply(x, w_base, bias, w_a, w_b, float(self.scaling[adapter]), dropout_p, self.training)


def install_fused_lora_linear(model: nn.Module) -> None:
    """Bind :func:`_fused_lora_forward` onto eligible single-adapter ``lora.Linear`` modules in ``model``."""
    for module in model.modules():
        if hasattr(module, _ORIG_FORWARD_ATTR):
            continue
        if (
            isinstance(getattr(module, "base_layer", None), nn.Linear)
            and hasattr(module, "lora_A")
            and hasattr(module, "lora_B")
            and hasattr(module, "lora_dropout")
            and hasattr(module, "scaling")
            and hasattr(module, "active_adapters")
        ):
            object.__setattr__(module, _ORIG_FORWARD_ATTR, module.forward)
            object.__setattr__(module, "forward", types.MethodType(_fused_lora_forward, module))
