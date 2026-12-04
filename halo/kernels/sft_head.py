"""Single-pass Triton cross-entropy, token accuracy, Shannon entropy and in-place bf16/fp16 logit gradient over
supervised rows, with optional in-register logit scaling, tanh softcap, and padded-vocabulary tail masking."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.libdevice import tanh


def _sft_head_launch(vocab_size: int) -> tuple[int, int]:
    if vocab_size >= 65536:
        return 8192, 16
    if vocab_size >= 16384:
        return 4096, 16
    block_v = max(64, triton.next_power_of_2(vocab_size))
    return block_v, (8 if block_v >= 1024 else 4)


@triton.jit(do_not_specialize=["n_rows"])
def _fused_bf16_ce_metrics_bwd_kernel(
    logits_ptr,
    targets_ptr,
    loss_ptr,
    corr_ptr,
    ent_ptr,
    loss_factor_ptr,
    n_rows,
    vocab_size,
    eff_vocab,
    stride_row,
    logit_scale,
    softcap,
    HAS_LOGIT_SCALE: tl.constexpr,
    HAS_SOFTCAP: tl.constexpr,
    WRITE_GRAD: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return

    row_ptr = logits_ptr + row * stride_row
    target = tl.load(targets_ptr + row).to(tl.int64)
    if target < 0 or target >= eff_vocab:
        tl.store(loss_ptr + row, 0.0)
        tl.store(corr_ptr + row, 0)
        tl.store(ent_ptr + row, 0.0)
        if WRITE_GRAD:
            for off in range(0, vocab_size, BLOCK_V):
                cols = off + tl.arange(0, BLOCK_V)
                tl.store(row_ptr + cols, 0.0, mask=cols < vocab_size)
        return

    m_max = -float("inf")
    best_col = tl.zeros((), dtype=tl.int64)
    sum_exp = 0.0
    sum_z_exp = 0.0

    for off in range(0, eff_vocab, BLOCK_V):
        cols = off + tl.arange(0, BLOCK_V)
        mask = cols < eff_vocab
        raw = tl.load(row_ptr + cols, mask=mask, other=-float("inf")).to(tl.float32)
        z = raw * logit_scale if HAS_LOGIT_SCALE else raw
        if HAS_SOFTCAP:
            z = tanh(z / softcap) * softcap
        z_masked = tl.where(mask, z, -float("inf"))

        tile_max = tl.max(z_masked, axis=0)
        if tile_max > m_max:
            alpha = 0.0 if m_max == -float("inf") else tl.exp(m_max - tile_max)
            sum_exp = sum_exp * alpha
            sum_z_exp = sum_z_exp * alpha
            m_max = tile_max
            best_col = tl.min(tl.where(z_masked == tile_max, cols, eff_vocab), axis=0).to(tl.int64)

        p_unnorm = tl.where(mask, tl.exp(z_masked - m_max), 0.0)
        sum_exp += tl.sum(p_unnorm, axis=0)
        sum_z_exp += tl.sum(tl.where(mask, z_masked * p_unnorm, 0.0), axis=0)

    raw_y = tl.load(row_ptr + target).to(tl.float32)
    z_y = raw_y * logit_scale if HAS_LOGIT_SCALE else raw_y
    if HAS_SOFTCAP:
        z_y = tanh(z_y / softcap) * softcap

    lse = m_max + tl.log(sum_exp)
    tl.store(loss_ptr + row, lse - z_y)
    tl.store(corr_ptr + row, (best_col == target).to(tl.int32))
    tl.store(ent_ptr + row, lse - (sum_z_exp / sum_exp))

    if WRITE_GRAD:
        factor = tl.load(loss_factor_ptr).to(tl.float32)
        for off in range(0, vocab_size, BLOCK_V):
            cols = off + tl.arange(0, BLOCK_V)
            store_mask = cols < vocab_size
            valid_col = cols < eff_vocab
            raw = tl.load(row_ptr + cols, mask=valid_col, other=0.0).to(tl.float32)
            scaled_z = raw * logit_scale if HAS_LOGIT_SCALE else raw
            if HAS_SOFTCAP:
                t_val = tanh(scaled_z / softcap)
                z = t_val * softcap
            else:
                z = scaled_z
            grad = tl.exp(z - lse) - tl.where(cols.to(tl.int64) == target, 1.0, 0.0)
            if HAS_SOFTCAP:
                grad = grad * (1.0 - t_val * t_val)
            if HAS_LOGIT_SCALE:
                grad = grad * logit_scale
            grad = tl.where(valid_col, grad * factor, 0.0)
            tl.store(row_ptr + cols, grad, mask=store_mask)


def fused_bf16_ce_metrics_bwd(
    logits: torch.Tensor,
    targets: torch.Tensor,
    loss_factor: torch.Tensor,
    *,
    logit_scale: float | None = None,
    softcap: float | None = None,
    valid_vocab: int | None = None,
    write_grad: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Overwrites contiguous ``logits`` ``[N, V]`` in place with ``d_logits`` when ``write_grad`` is True and returns
    ``(scaled_loss_sum, correct_count, entropy_sum)`` with zero fp32 ``[N, V]`` allocation and zero host sync."""
    n_rows, vocab_size = logits.shape
    eff_vocab = vocab_size if valid_vocab is None else int(valid_vocab)
    if n_rows == 0:
        return (
            torch.zeros((), device=logits.device, dtype=torch.float32),
            torch.zeros((), device=logits.device, dtype=torch.long),
            torch.zeros((), device=logits.device, dtype=torch.float32),
        )
    loss_1d = torch.empty((n_rows,), device=logits.device, dtype=torch.float32)
    corr_1d = torch.empty((n_rows,), device=logits.device, dtype=torch.int32)
    ent_1d = torch.empty((n_rows,), device=logits.device, dtype=torch.float32)
    factor_fp32 = loss_factor.reshape(1)
    if factor_fp32.dtype != torch.float32:
        factor_fp32 = factor_fp32.to(dtype=torch.float32)
    block_v, num_warps = _sft_head_launch(vocab_size)
    with torch.cuda.device(logits.device):
        _fused_bf16_ce_metrics_bwd_kernel[(n_rows,)](
            logits,
            targets,
            loss_1d,
            corr_1d,
            ent_1d,
            factor_fp32,
            n_rows,
            vocab_size,
            eff_vocab,
            logits.stride(0),
            1.0 if logit_scale is None else float(logit_scale),
            1.0 if softcap is None else float(softcap),
            HAS_LOGIT_SCALE=logit_scale is not None,
            HAS_SOFTCAP=softcap is not None,
            WRITE_GRAD=write_grad,
            BLOCK_V=block_v,
            num_warps=num_warps,
        )
    return loss_1d.sum() * factor_fp32.squeeze(0), corr_1d.sum(dtype=torch.long), ent_1d.sum()


@triton.jit(do_not_specialize=["n_elements"])
def _scale_if_not_one_kernel(x_ptr, scale_ptr, n_elements, BLOCK: tl.constexpr):
    scale = tl.load(scale_ptr).to(tl.float32)
    if scale == 1.0:
        return
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    vals = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(x_ptr + offs, vals * scale, mask=mask)


def scale_saved_grad_inplace(grad: torch.Tensor | None, grad_loss: torch.Tensor) -> torch.Tensor | None:
    """Scale ``grad`` in place by ``grad_loss``; when ``grad_loss == 1`` on CUDA, touches zero HBM bytes."""
    if grad is None:
        return None
    if not grad.is_cuda or not grad.is_contiguous():
        return (grad.float() * grad_loss.float()).to(grad.dtype)
    n_elements = grad.numel()
    if n_elements == 0:
        return grad
    scale_f32 = grad_loss.reshape(1).to(dtype=torch.float32)
    block = 1024
    with torch.cuda.device(grad.device):
        _scale_if_not_one_kernel[(triton.cdiv(n_elements, block),)](
            grad, scale_f32, n_elements, BLOCK=block, num_warps=4
        )
    return grad
