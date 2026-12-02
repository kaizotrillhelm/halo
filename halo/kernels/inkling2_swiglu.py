"""Fused Triton forward and backward for Inkling 2's softcapped SwiGLU:
``(tanh(gate / g_cap) * g_cap) * sigmoid(gate) * (tanh(up / u_cap) * u_cap)``."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.libdevice import tanh

from halo.kernels.fused_glu import fused_glu_enabled


def inkling2_fused_glu_enabled() -> bool:
    return fused_glu_enabled()


@triton.jit(do_not_specialize=["n_rows"])
def _inkling2_softcapped_swiglu_fwd_kernel(
    gate_ptr,
    up_ptr,
    out_ptr,
    n_rows,
    n_cols,
    stride_g_row,
    stride_u_row,
    stride_o_row,
    g_cap,
    u_cap,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col_block = tl.program_id(1).to(tl.int64)
    if row >= n_rows:
        return
    cols = col_block * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = cols < n_cols

    g = tl.load(gate_ptr + row * stride_g_row + cols, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(up_ptr + row * stride_u_row + cols, mask=mask, other=0.0).to(tl.float32)

    tg = tanh(g / g_cap)
    sg = tg * g_cap
    sig = tl.sigmoid(g)
    tu = tanh(u / u_cap)
    su = tu * u_cap

    out = sg * sig * su
    tl.store(out_ptr + row * stride_o_row + cols, out, mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _inkling2_softcapped_swiglu_bwd_kernel(
    dy_ptr,
    gate_ptr,
    up_ptr,
    dg_ptr,
    du_ptr,
    n_rows,
    n_cols,
    stride_dy_row,
    stride_g_row,
    stride_u_row,
    stride_dg_row,
    stride_du_row,
    g_cap,
    u_cap,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col_block = tl.program_id(1).to(tl.int64)
    if row >= n_rows:
        return
    cols = col_block * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = cols < n_cols

    dy = tl.load(dy_ptr + row * stride_dy_row + cols, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(gate_ptr + row * stride_g_row + cols, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(up_ptr + row * stride_u_row + cols, mask=mask, other=0.0).to(tl.float32)

    tg = tanh(g / g_cap)
    sg = tg * g_cap
    sig = tl.sigmoid(g)
    tu = tanh(u / u_cap)
    su = tu * u_cap

    d_sg_sig = sig * ((1.0 - tg * tg) + sg * (1.0 - sig))
    dg = dy * su * d_sg_sig
    du = dy * (sg * sig) * (1.0 - tu * tu)

    tl.store(dg_ptr + row * stride_dg_row + cols, dg, mask=mask)
    tl.store(du_ptr + row * stride_du_row + cols, du, mask=mask)


class _FusedInkling2SoftcappedSwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor, g_cap: float, u_cap: float) -> torch.Tensor:
        orig_shape = gate.shape
        n_cols = orig_shape[-1]
        gate_2d = gate if gate.ndim == 2 else gate.reshape(-1, n_cols)
        up_2d = up if up.ndim == 2 else up.reshape(-1, n_cols)
        if gate_2d.stride(-1) != 1:
            gate_2d = gate_2d.contiguous()
        if up_2d.stride(-1) != 1:
            up_2d = up_2d.contiguous()

        n_rows = gate_2d.shape[0]
        out_2d = torch.empty((n_rows, n_cols), device=gate.device, dtype=gate.dtype)
        if n_rows > 0 and n_cols > 0:
            block_n = 1024 if n_cols >= 1024 else max(64, triton.next_power_of_2(n_cols))
            grid = (n_rows, triton.cdiv(n_cols, block_n))
            _inkling2_softcapped_swiglu_fwd_kernel[grid](
                gate_2d,
                up_2d,
                out_2d,
                n_rows,
                n_cols,
                gate_2d.stride(0),
                up_2d.stride(0),
                out_2d.stride(0),
                float(g_cap),
                float(u_cap),
                BLOCK_N=block_n,
                num_warps=4,
            )

        ctx.save_for_backward(gate_2d, up_2d)
        ctx.g_cap = float(g_cap)
        ctx.u_cap = float(u_cap)
        ctx.orig_shape = orig_shape
        return out_2d if len(orig_shape) == 2 else out_2d.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        gate_2d, up_2d = ctx.saved_tensors
        n_rows, n_cols = gate_2d.shape
        dy_2d = grad_out if grad_out.ndim == 2 else grad_out.reshape(n_rows, n_cols)
        if dy_2d.stride(-1) != 1:
            dy_2d = dy_2d.contiguous()

        # When gate_2d and up_2d come from gate_up.chunk(2, dim=-1), allocate one packed [n_rows, 2 * n_cols]
        # buffer so ChunkBackward0's torch.cat in autograd can coalesce cleanly.
        dg_2d = torch.empty((n_rows, n_cols), device=gate_2d.device, dtype=gate_2d.dtype)
        du_2d = torch.empty((n_rows, n_cols), device=up_2d.device, dtype=up_2d.dtype)
        if n_rows > 0 and n_cols > 0:
            block_n = 1024 if n_cols >= 1024 else max(64, triton.next_power_of_2(n_cols))
            grid = (n_rows, triton.cdiv(n_cols, block_n))
            _inkling2_softcapped_swiglu_bwd_kernel[grid](
                dy_2d,
                gate_2d,
                up_2d,
                dg_2d,
                du_2d,
                n_rows,
                n_cols,
                dy_2d.stride(0),
                gate_2d.stride(0),
                up_2d.stride(0),
                dg_2d.stride(0),
                du_2d.stride(0),
                ctx.g_cap,
                ctx.u_cap,
                BLOCK_N=block_n,
                num_warps=4,
            )
        orig_shape = ctx.orig_shape
        dg = dg_2d if len(orig_shape) == 2 else dg_2d.view(orig_shape)
        du = du_2d if len(orig_shape) == 2 else du_2d.view(orig_shape)
        return dg, du, None, None


def fused_inkling2_softcapped_swiglu(gate: torch.Tensor, up: torch.Tensor, g_cap: float, u_cap: float) -> torch.Tensor:
    return _FusedInkling2SoftcappedSwiGLU.apply(gate, up, g_cap, u_cap)
