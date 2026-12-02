"""Gemma 4's fused CUDA rotary embedding across 256/512-dim sliding and full-attention layers."""

from __future__ import annotations

import torch
from transformers.models.gemma4 import modeling_gemma4

from halo.kernels.gemma4_rope import fused_gemma4_rotary_pos_emb
from halo.models.upstream.upstream_guard import verify_upstream_parameters

UPSTREAM_APPLY_ROTARY_POS_EMB = modeling_gemma4.apply_rotary_pos_emb


def _apply_rotary_pos_emb(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int = 1):
    if (
        x.is_cuda
        and x.ndim == 4
        and cos.ndim == 3
        and unsqueeze_dim in (1, 2)
        and (x.shape[-1] % 2 == 0)
        and cos.shape[-1] == x.shape[-1]
    ):
        return fused_gemma4_rotary_pos_emb(x, cos, sin, unsqueeze_dim=unsqueeze_dim)
    return UPSTREAM_APPLY_ROTARY_POS_EMB(x, cos, sin, unsqueeze_dim=unsqueeze_dim)


def apply_gemma4_patches() -> None:
    if modeling_gemma4.apply_rotary_pos_emb is _apply_rotary_pos_emb:
        return
    verify_upstream_parameters(
        modeling_gemma4.apply_rotary_pos_emb, ("x", "cos", "sin", "unsqueeze_dim"), "_apply_rotary_pos_emb"
    )
    modeling_gemma4.apply_rotary_pos_emb = _apply_rotary_pos_emb
