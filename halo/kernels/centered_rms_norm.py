"""Fused Triton forward and backward for ``(x * rstd) * (1 + weight)`` centered RMSNorm."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["n_rows"])
def _centered_rms_norm_fwd_kernel(x_ptr, w_ptr, y_ptr, rstd_ptr, stride_x, n_rows, n_cols, eps, BLOCK_N: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    cols = tl.arange(0, BLOCK_N)
    mask = cols < n_cols
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.math.rsqrt(tl.sum(x * x, axis=0) / n_cols + eps)
    tl.store(rstd_ptr + row, rstd)
    y = (x * rstd) * (1.0 + w)
    tl.store(y_ptr + row * stride_x + cols, y.to(y_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _centered_rms_norm_bwd_dx_kernel(
    dy_ptr, x_ptr, w_ptr, rstd_ptr, dx_ptr, stride_x, n_rows, n_cols, BLOCK_N: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    cols = tl.arange(0, BLOCK_N)
    mask = cols < n_cols
    dy = tl.load(dy_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + row).to(tl.float32)
    m = dy * (1.0 + w)
    x_hat = x * rstd
    c1 = tl.sum(m * x_hat, axis=0) / n_cols
    dx = rstd * (m - x_hat * c1)
    tl.store(dx_ptr + row * stride_x + cols, dx.to(dx_ptr.dtype.element_ty), mask=mask)


class _CenteredRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.contiguous().view(-1, orig_shape[-1])
        n_rows, n_cols = x_2d.shape
        block_n = max(64, triton.next_power_of_2(n_cols))
        y_2d = torch.empty_like(x_2d)
        rstd = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
        if n_rows > 0:
            with torch.cuda.device(x.device):
                _centered_rms_norm_fwd_kernel[(n_rows,)](
                    x_2d, weight, y_2d, rstd, x_2d.stride(0), n_rows, n_cols, eps, BLOCK_N=block_n, num_warps=8
                )
        ctx.save_for_backward(x_2d, weight, rstd)
        ctx.orig_shape = orig_shape
        ctx.block_n = block_n
        return y_2d.view(orig_shape)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x_2d, weight, rstd = ctx.saved_tensors
        n_rows, n_cols = x_2d.shape
        dy_2d = dy.contiguous().view(n_rows, n_cols)
        dx_2d = torch.empty_like(x_2d)
        if n_rows > 0:
            with torch.cuda.device(x_2d.device):
                _centered_rms_norm_bwd_dx_kernel[(n_rows,)](
                    dy_2d, x_2d, weight, rstd, dx_2d, x_2d.stride(0), n_rows, n_cols, BLOCK_N=ctx.block_n, num_warps=8
                )
        dw = None
        if weight.requires_grad:
            x_hat = x_2d.float() * rstd.unsqueeze(1)
            dw = (dy_2d.float() * x_hat).sum(dim=0).to(weight.dtype)
        return dx_2d.view(ctx.orig_shape), dw, None


def fused_centered_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return _CenteredRMSNormFn.apply(x, weight, eps)
