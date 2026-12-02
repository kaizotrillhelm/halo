"""Fused Triton forward and backward for Gemma 4's ``(x * cos) + (rotate_half(x) * sin)`` rotary embedding,
supporting full and proportional rotary across arbitrary ``head_dim`` (256 and 512) directly on ``[B, H, S, D]`` and
``[B, S, H, D]`` tensors with bit-exact BF16 rounding."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _rn_bf16_f32(val):
    """Round fp32 ``val`` to nearest-even bf16 and widen back to fp32 via PTX ``cvt.rn.bf16.f32``."""
    return tl.inline_asm_elementwise(
        "{\n.reg .b16 tmp;\ncvt.rn.bf16.f32 tmp, $1;\ncvt.f32.bf16 $0, tmp;\n}",
        "=f,f",
        [val],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit(do_not_specialize=["n_tokens", "seq_len"])
def _gemma4_rope_kernel(
    x_ptr,
    out_ptr,
    cos_ptr,
    sin_ptr,
    n_tokens,
    seq_len,
    n_heads: tl.constexpr,
    half_dim: tl.constexpr,
    stride_x_b,
    stride_x_s,
    stride_x_h,
    stride_o_b,
    stride_o_s,
    stride_o_h,
    stride_cos_b,
    stride_cos_s,
    stride_sin_b,
    stride_sin_s,
    cos_bs: tl.constexpr,
    IS_BF16: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BACKWARD: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    head_blk = tl.program_id(1).to(tl.int64)
    if tok >= n_tokens:
        return

    b_idx = tok // seq_len
    s_idx = tok % seq_len
    cos_base = cos_ptr + (s_idx * stride_cos_s if cos_bs == 1 else b_idx * stride_cos_b + s_idx * stride_cos_s)
    sin_base = sin_ptr + (s_idx * stride_sin_s if cos_bs == 1 else b_idx * stride_sin_b + s_idx * stride_sin_s)

    d_offs = tl.arange(0, BLOCK_D)
    d_mask = d_offs < half_dim
    cos1 = tl.load(cos_base + d_offs, mask=d_mask, other=1.0).to(tl.float32)
    cos2 = tl.load(cos_base + half_dim + d_offs, mask=d_mask, other=1.0).to(tl.float32)
    sin1 = tl.load(sin_base + d_offs, mask=d_mask, other=0.0).to(tl.float32)
    sin2 = tl.load(sin_base + half_dim + d_offs, mask=d_mask, other=0.0).to(tl.float32)

    h_offs = head_blk * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = (h_offs[:, None] < n_heads) & d_mask[None, :]

    x_row = x_ptr + b_idx * stride_x_b + s_idx * stride_x_s + h_offs[:, None] * stride_x_h
    o_row = out_ptr + b_idx * stride_o_b + s_idx * stride_o_s + h_offs[:, None] * stride_o_h

    x1 = tl.load(x_row + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
    x2 = tl.load(x_row + half_dim + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)

    if IS_BF16:
        if not BACKWARD:
            y1 = _rn_bf16_f32(x1 * cos1[None, :]) + _rn_bf16_f32((-x2) * sin1[None, :])
            y2 = _rn_bf16_f32(x2 * cos2[None, :]) + _rn_bf16_f32(x1 * sin2[None, :])
        else:
            y1 = _rn_bf16_f32(x1 * cos1[None, :]) + _rn_bf16_f32(x2 * sin2[None, :])
            y2 = _rn_bf16_f32(x2 * cos2[None, :]) + _rn_bf16_f32((-x1) * sin1[None, :])
    elif not BACKWARD:
        y1 = x1 * cos1[None, :] - x2 * sin1[None, :]
        y2 = x2 * cos2[None, :] + x1 * sin2[None, :]
    else:
        y1 = x1 * cos1[None, :] + x2 * sin2[None, :]
        y2 = x2 * cos2[None, :] - x1 * sin1[None, :]

    tl.store(o_row + d_offs[None, :], y1, mask=mask)
    tl.store(o_row + half_dim + d_offs[None, :], y2, mask=mask)


def _launch_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, *, unsqueeze_dim: int, backward: bool
) -> torch.Tensor:
    if unsqueeze_dim == 1:
        bsz, n_heads, seq_len, head_dim = x.shape
        stride_x_b, stride_x_h, stride_x_s = x.stride(0), x.stride(1), x.stride(2)
    else:
        bsz, seq_len, n_heads, head_dim = x.shape
        stride_x_b, stride_x_s, stride_x_h = x.stride(0), x.stride(1), x.stride(2)

    half_dim = head_dim // 2
    out = torch.empty_like(x, memory_format=torch.contiguous_format)
    if unsqueeze_dim == 1:
        stride_o_b, stride_o_h, stride_o_s = out.stride(0), out.stride(1), out.stride(2)
    else:
        stride_o_b, stride_o_s, stride_o_h = out.stride(0), out.stride(1), out.stride(2)

    n_tokens = bsz * seq_len
    if n_tokens == 0 or n_heads == 0 or half_dim == 0:
        return out
    block_d = max(32, triton.next_power_of_2(half_dim))
    block_h = 4 if block_d >= 256 else 8
    block_h = min(block_h, max(1, triton.next_power_of_2(n_heads)))
    grid = (n_tokens, triton.cdiv(n_heads, block_h))
    _gemma4_rope_kernel[grid](
        x,
        out,
        cos,
        sin,
        n_tokens,
        seq_len,
        n_heads=n_heads,
        half_dim=half_dim,
        stride_x_b=stride_x_b,
        stride_x_s=stride_x_s,
        stride_x_h=stride_x_h,
        stride_o_b=stride_o_b,
        stride_o_s=stride_o_s,
        stride_o_h=stride_o_h,
        stride_cos_b=cos.stride(0),
        stride_cos_s=cos.stride(1),
        stride_sin_b=sin.stride(0),
        stride_sin_s=sin.stride(1),
        cos_bs=cos.shape[0],
        IS_BF16=(x.dtype == torch.bfloat16),
        BLOCK_H=block_h,
        BLOCK_D=block_d,
        BACKWARD=backward,
        num_warps=4 if block_h * block_d <= 512 else 8,
    )
    return out


class _FusedGemma4RoPE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int) -> torch.Tensor:
        x_in = x if x.stride(-1) == 1 else x.contiguous()
        cos_c = cos if cos.stride(-1) == 1 else cos.contiguous()
        sin_c = sin if sin.stride(-1) == 1 else sin.contiguous()
        if x_in.dtype != cos_c.dtype:
            out_dtype = torch.promote_types(x_in.dtype, cos_c.dtype)
            x_in = x_in.to(out_dtype)
            cos_c = cos_c.to(out_dtype)
            sin_c = sin_c.to(out_dtype)
        out = _launch_rope(x_in, cos_c, sin_c, unsqueeze_dim=unsqueeze_dim, backward=False)
        ctx.save_for_backward(cos_c, sin_c)
        ctx.unsqueeze_dim = unsqueeze_dim
        ctx.in_dtype = x.dtype
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        cos_c, sin_c = ctx.saved_tensors
        dy = grad_out if grad_out.stride(-1) == 1 else grad_out.contiguous()
        if dy.dtype != cos_c.dtype:
            dy = dy.to(cos_c.dtype)
        dx = _launch_rope(dy, cos_c, sin_c, unsqueeze_dim=ctx.unsqueeze_dim, backward=True)
        if dx.dtype != ctx.in_dtype:
            dx = dx.to(ctx.in_dtype)
        return dx, None, None, None


def fused_gemma4_rotary_pos_emb(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int = 1
) -> torch.Tensor:
    return _FusedGemma4RoPE.apply(x, cos, sin, unsqueeze_dim)
