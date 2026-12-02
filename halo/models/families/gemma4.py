"""Gemma 4's fused CUDA forwards: single-pass Triton rotary embedding across 256/512-dim sliding and full-attention
layers, and shared-memory histogram backward for ``Gemma4TextRouter.per_expert_scale``."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from transformers.models.gemma4 import modeling_gemma4

from halo.kernels.gemma4_rope import fused_gemma4_rotary_pos_emb
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.upstream.upstream_guard import verify_upstream_parameters

UPSTREAM_APPLY_ROTARY_POS_EMB = modeling_gemma4.apply_rotary_pos_emb
UPSTREAM_ROUTER_FORWARD = modeling_gemma4.Gemma4TextRouter.forward


class _PerExpertScaleGather(torch.autograd.Function):
    """Gather ``per_expert_scale[top_k_index]`` with shared-memory ``bincount`` backward instead of global atomics."""

    @staticmethod
    def forward(ctx, scale: torch.Tensor, top_k_index: torch.Tensor) -> torch.Tensor:
        flat_idx = top_k_index.reshape(-1)
        ctx.save_for_backward(flat_idx)
        ctx.num_experts = scale.numel()
        ctx.scale_dtype = scale.dtype
        return scale.index_select(0, flat_idx).view(top_k_index.shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (flat_idx,) = ctx.saved_tensors
        grad_scale = torch.bincount(flat_idx, weights=grad_out.reshape(-1).float(), minlength=ctx.num_experts)
        return grad_scale.to(ctx.scale_dtype), None


def _apply_rotary_pos_emb(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int = 1):
    if x.is_cuda and x.ndim == 4 and cos.ndim == 3 and unsqueeze_dim in (1, 2) and (x.shape[-1] % 2 == 0):
        return fused_gemma4_rotary_pos_emb(x, cos, sin, unsqueeze_dim=unsqueeze_dim)
    return UPSTREAM_APPLY_ROTARY_POS_EMB(x, cos, sin, unsqueeze_dim=unsqueeze_dim)


def _router_forward(self, hidden_states: torch.Tensor):
    if not hidden_states.is_cuda:
        return UPSTREAM_ROUTER_FORWARD(self, hidden_states)
    hidden_states = self.norm(hidden_states)
    hidden_states = hidden_states * self.scale * self.scalar_root_size
    expert_scores = self.proj(hidden_states)
    router_probabilities = F.softmax(expert_scores, dim=-1, dtype=torch.float32)
    top_k_weights, top_k_index = torch.topk(router_probabilities, k=self.config.top_k_experts, dim=-1)
    top_k_weights = top_k_weights / top_k_weights.sum(dim=-1, keepdim=True)
    expert_scales = _PerExpertScaleGather.apply(self.per_expert_scale, top_k_index)
    top_k_weights = top_k_weights * expert_scales
    return router_probabilities, top_k_weights, top_k_index


def apply_gemma4_patches() -> None:
    if modeling_gemma4.apply_rotary_pos_emb is _apply_rotary_pos_emb:
        return
    verify_upstream_parameters(
        modeling_gemma4.apply_rotary_pos_emb, ("x", "cos", "sin", "unsqueeze_dim"), "_apply_rotary_pos_emb"
    )
    verify_upstream_parameters(modeling_gemma4.Gemma4TextRouter.forward, ("self", "hidden_states"), "_router_forward")
    modeling_gemma4.apply_rotary_pos_emb = _apply_rotary_pos_emb
    patch_layer_forward(modeling_gemma4.Gemma4TextRouter, _router_forward)
