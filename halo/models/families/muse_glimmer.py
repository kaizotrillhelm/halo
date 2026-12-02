"""Muse Glimmer's fused CUDA forwards: Gemma-mode ``1 + w`` centered RMSNorm, native ``F.rms_norm`` for scaled and
weightless ``MuseGlimmerRMSNorm``, and fused GLU combine on ``MuseGlimmerTextMLP``."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from liger_kernel.transformers import LigerRMSNorm
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.kernels.fused_glu import fused_glu_enabled, resolve_fused_glu_mul
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.upstream.upstream_guard import verify_upstream_parameters

UPSTREAM_CENTERED_RMS_NORM_FORWARD = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm.forward
UPSTREAM_RMS_NORM_FORWARD = modeling_muse_glimmer.MuseGlimmerRMSNorm.forward
UPSTREAM_TEXT_MLP_FORWARD = modeling_muse_glimmer.MuseGlimmerTextMLP.forward

_GLU_CACHE_ATTR = "_halo_muse_glimmer_glu_mul"
_CENTERED_CONFIGURED_ATTR = "_halo_muse_glimmer_liger_norm"


def _centered_rms_norm_forward(self, x: torch.Tensor) -> torch.Tensor:
    if not x.is_cuda:
        return UPSTREAM_CENTERED_RMS_NORM_FORWARD(self, x)
    if not getattr(self, _CENTERED_CONFIGURED_ATTR, False):
        object.__setattr__(self, "variance_epsilon", self.eps)
        object.__setattr__(self, "offset", 1.0)
        object.__setattr__(self, "casting_mode", "gemma")
        object.__setattr__(self, "in_place", False)
        object.__setattr__(self, "row_mode", None)
        object.__setattr__(self, _CENTERED_CONFIGURED_ATTR, True)
    return LigerRMSNorm.forward(self, x)


def _rms_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    if not hidden_states.is_cuda:
        return UPSTREAM_RMS_NORM_FORWARD(self, hidden_states)
    weight = self.weight if getattr(self, "with_scale", True) else None
    shape = (hidden_states.shape[-1],)
    if weight is not None and weight.dtype != hidden_states.dtype:
        return F.rms_norm(hidden_states.float(), shape, weight.float(), self.eps).type_as(hidden_states)
    return F.rms_norm(hidden_states, shape, weight, self.eps)


def _text_mlp_forward(self, x: torch.Tensor) -> torch.Tensor:
    if not x.is_cuda or not fused_glu_enabled():
        return UPSTREAM_TEXT_MLP_FORWARD(self, x)
    glu_mul = getattr(self, _GLU_CACHE_ATTR, None)
    if glu_mul is None:
        glu_mul = resolve_fused_glu_mul(self.act_fn)
        if glu_mul is None:
            return UPSTREAM_TEXT_MLP_FORWARD(self, x)
        object.__setattr__(self, _GLU_CACHE_ATTR, glu_mul)
    return self.down_proj(glu_mul(self.gate_proj(x), self.up_proj(x)))


def apply_muse_glimmer_patches() -> None:
    centered = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm
    plain = modeling_muse_glimmer.MuseGlimmerRMSNorm
    mlp = modeling_muse_glimmer.MuseGlimmerTextMLP
    if centered.forward is _centered_rms_norm_forward:
        return
    verify_upstream_parameters(centered.forward, ("self", "x"), "_centered_rms_norm_forward")
    verify_upstream_parameters(plain.forward, ("self", "hidden_states"), "_rms_norm_forward")
    verify_upstream_parameters(mlp.forward, ("self", "x"), "_text_mlp_forward")
    patch_layer_forward(centered, _centered_rms_norm_forward)
    patch_layer_forward(plain, _rms_norm_forward)
    patch_layer_forward(mlp, _text_mlp_forward)
