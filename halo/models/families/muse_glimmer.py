"""Muse Glimmer CUDA forwards: Triton ``1 + w`` centered RMSNorm, native ``F.rms_norm``, fused SwiGLU MLP, and
text-only embedding fast path skipping redundant multimodal token cloning."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.kernels.centered_rms_norm import fused_centered_rms_norm
from halo.kernels.fused_glu import fused_glu_enabled, resolve_fused_glu_mul
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters

UPSTREAM_CENTERED_RMS_NORM_FORWARD = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm.forward
UPSTREAM_RMS_NORM_FORWARD = modeling_muse_glimmer.MuseGlimmerRMSNorm.forward
UPSTREAM_TEXT_MLP_FORWARD = modeling_muse_glimmer.MuseGlimmerTextMLP.forward
UPSTREAM_MODEL_FORWARD = modeling_muse_glimmer.MuseGlimmerModel.forward

_GLU_CACHE_ATTR = "_halo_muse_glimmer_glu_mul"


def _centered_rms_norm_forward(self, x: torch.Tensor) -> torch.Tensor:
    if not x.is_cuda or type(self.weight) not in (torch.Tensor, torch.nn.Parameter):
        return UPSTREAM_CENTERED_RMS_NORM_FORWARD(self, x)
    return fused_centered_rms_norm(x, self.weight, self.eps)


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


@takes_legacy_cache_names
def _model_forward(
    self,
    input_ids: torch.LongTensor | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    cache=None,
    inputs_embeds: torch.Tensor | None = None,
    use_cache: bool | None = None,
    pixel_values: torch.Tensor | None = None,
    image_grid_thw: torch.LongTensor | None = None,
    pixel_values_videos: torch.Tensor | None = None,
    video_grid_thw: torch.LongTensor | None = None,
    mm_encoder_outputs: dict | None = None,
    **kwargs,
):
    if (
        inputs_embeds is None
        and input_ids is not None
        and pixel_values is None
        and pixel_values_videos is None
        and not mm_encoder_outputs
    ):
        embeds = self.get_input_embeddings()(input_ids)
        outputs = self.language_model(
            input_ids=None,
            position_ids=position_ids,
            attention_mask=attention_mask,
            cache=cache,
            inputs_embeds=embeds,
            use_cache=use_cache,
            **kwargs,
        )
        return modeling_muse_glimmer.MuseGlimmerModelOutputWithPast(**outputs, image_outputs=None, video_outputs=None)
    return UPSTREAM_MODEL_FORWARD(
        self,
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        cache=cache,
        inputs_embeds=inputs_embeds,
        use_cache=use_cache,
        pixel_values=pixel_values,
        image_grid_thw=image_grid_thw,
        pixel_values_videos=pixel_values_videos,
        video_grid_thw=video_grid_thw,
        mm_encoder_outputs=mm_encoder_outputs,
        **kwargs,
    )


def apply_muse_glimmer_patches() -> None:
    centered = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm
    plain = modeling_muse_glimmer.MuseGlimmerRMSNorm
    mlp = modeling_muse_glimmer.MuseGlimmerTextMLP
    composite = modeling_muse_glimmer.MuseGlimmerModel
    if centered.forward is _centered_rms_norm_forward:
        return
    verify_upstream_parameters(centered.forward, ("self", "x"), "_centered_rms_norm_forward")
    verify_upstream_parameters(plain.forward, ("self", "hidden_states"), "_rms_norm_forward")
    verify_upstream_parameters(mlp.forward, ("self", "x"), "_text_mlp_forward")
    verify_upstream_parameters(
        composite.forward,
        (
            "self",
            "input_ids",
            "attention_mask",
            "position_ids",
            "cache",
            "inputs_embeds",
            "use_cache",
            "pixel_values",
            "image_grid_thw",
            "pixel_values_videos",
            "video_grid_thw",
            "mm_encoder_outputs",
            "kwargs",
        ),
        "_model_forward",
    )
    patch_layer_forward(centered, _centered_rms_norm_forward)
    patch_layer_forward(plain, _rms_norm_forward)
    patch_layer_forward(mlp, _text_mlp_forward)
    patch_layer_forward(composite, _model_forward)
