"""Fused Triton forward and backward for Gemma 4's ``(x * cos) + (rotate_half(x) * sin)`` rotary embedding,
supporting full and proportional/partial rotary across arbitrary ``head_dim`` (256 and 512)."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["n_tokens"])
def _gemma4_rope_kernel(
    x_ptr,
    out_ptr,
    cos_ptr,
    sin_ptr,
    n_tokens,
    seq_len,
    n_heads: tl.constexpr,
    half_dim: tl.constexpr,
    stride_x_tok,
    stride_x_head,
    stride_o_tok,
    stride_o_head,
    stride_cos_b,
    stride_cos_s,
    stride_sin_b,
    stride_sin_s,
    cos_bs: tl.constexpr,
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
    cos1 = tl.load(cos_base + d_offs, mask=d_mask, other=1.0)
    cos2 = tl.load(cos_base + half_dim + d_offs, mask=d_mask, other=1.0)
    sin1 = tl.load(sin_base + d_offs, mask=d_mask, other=0.0)
    sin2 = tl.load(sin_base + half_dim + d_offs, mask=d_mask, other=0.0)

    h_offs = head_blk * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = (h_offs[:, None] < n_heads) & d_mask[None, :]

    x_row = x_ptr + tok * stride_x_tok + h_offs[:, None] * stride_x_head
    o_row = out_ptr + tok * stride_o_tok + h_offs[:, None] * stride_o_head

    x1 = tl.load(x_row + d_offs[None, :], mask=mask, other=0.0)
    x2 = tl.load(x_row + half_dim + d_offs[None, :], mask=mask, other=0.0)

    xf1, xf2 = x1.to(tl.float32), x2.to(tl.float32)
    cf1, cf2 = cos1[None, :].to(tl.float32), cos2[None, :].to(tl.float32)
    sf1, sf2 = sin1[None, :].to(tl.float32), sin2[None, :].to(tl.float32)

    if not BACKWARD:
        y1 = xf1 * cf1 - xf2 * sf1
        y2 = xf2 * cf2 + xf1 * sf2
    else:
        y1 = xf1 * cf1 + xf2 * sf2
        y2 = xf2 * cf2 - xf1 * sf1

    tl.store(o_row + d_offs[None, :], y1, mask=mask)
    tl.store(o_row + half_dim + d_offs[None, :], y2, mask=mask)


def _launch_rope(x_bshd: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, *, backward: bool) -> torch.Tensor:
    bsz, seq_len, n_heads, head_dim = x_bshd.shape
    half_dim = head_dim // 2
    out = torch.empty_like(x_bshd, memory_format=torch.contiguous_format)
    n_tokens = bsz * seq_len
    if n_tokens == 0 or n_heads == 0 or half_dim == 0:
        return out
    block_d = max(32, triton.next_power_of_2(half_dim))
    block_h = 4 if block_d >= 256 else 8
    block_h = min(block_h, max(1, triton.next_power_of_2(n_heads)))
    grid = (n_tokens, triton.cdiv(n_heads, block_h))
    _gemma4_rope_kernel[grid](
        x_bshd,
        out,
        cos,
        sin,
        n_tokens,
        seq_len,
        n_heads=n_heads,
        half_dim=half_dim,
        stride_x_tok=x_bshd.stride(1),
        stride_x_head=x_bshd.stride(2),
        stride_o_tok=out.stride(1),
        stride_o_head=out.stride(2),
        stride_cos_b=cos.stride(0),
        stride_cos_s=cos.stride(1),
        stride_sin_b=sin.stride(0),
        stride_sin_s=sin.stride(1),
        cos_bs=cos.shape[0],
        BLOCK_H=block_h,
        BLOCK_D=block_d,
        BACKWARD=backward,
        num_warps=4 if block_h * block_d <= 512 else 8,
    )
    return out


class _FusedGemma4RoPE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int) -> torch.Tensor:
        x_bshd = x.transpose(1, 2) if unsqueeze_dim == 1 else x
        if x_bshd.stride(-1) != 1 or x_bshd.stride(0) != x_bshd.shape[1] * x_bshd.stride(1):
            x_bshd = x_bshd.contiguous()
        cos_c = cos if cos.stride(-1) == 1 else cos.contiguous()
        sin_c = sin if sin.stride(-1) == 1 else sin.contiguous()
        if x_bshd.dtype != cos_c.dtype:
            out_dtype = torch.promote_types(x_bshd.dtype, cos_c.dtype)
            x_bshd = x_bshd.to(out_dtype)
            cos_c = cos_c.to(out_dtype)
            sin_c = sin_c.to(out_dtype)
        out_bshd = _launch_rope(x_bshd, cos_c, sin_c, backward=False)
        ctx.save_for_backward(cos_c, sin_c)
        ctx.unsqueeze_dim = unsqueeze_dim
        ctx.in_dtype = x.dtype
        return out_bshd.transpose(1, 2) if unsqueeze_dim == 1 else out_bshd

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        cos_c, sin_c = ctx.saved_tensors
        dy_bshd = grad_out.transpose(1, 2) if ctx.unsqueeze_dim == 1 else grad_out
        if dy_bshd.stride(-1) != 1 or dy_bshd.stride(0) != dy_bshd.shape[1] * dy_bshd.stride(1):
            dy_bshd = dy_bshd.contiguous()
        if dy_bshd.dtype != cos_c.dtype:
            dy_bshd = dy_bshd.to(cos_c.dtype)
        dx_bshd = _launch_rope(dy_bshd, cos_c, sin_c, backward=True)
        if dx_bshd.dtype != ctx.in_dtype:
            dx_bshd = dx_bshd.to(ctx.in_dtype)
        dx = dx_bshd.transpose(1, 2) if ctx.unsqueeze_dim == 1 else dx_bshd
        return dx, None, None, None


def fused_gemma4_rotary_pos_emb(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int = 1
) -> torch.Tensor:
    return _FusedGemma4RoPE.apply(x, cos, sin, unsqueeze_dim)
