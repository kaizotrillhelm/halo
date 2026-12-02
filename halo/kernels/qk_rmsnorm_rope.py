"""Fused per-head Q/K Llama-mode RMSNorm + rotate-half RoPE Triton kernel for Qwen3 / Qwen3-MoE attention."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["n_rows", "seq_len", "cos_bs"])
def _qk_rmsnorm_rope_fwd_kernel(
    q_ptr,
    k_ptr,
    qw_ptr,
    kw_ptr,
    cos_ptr,
    sin_ptr,
    q_out_ptr,
    k_out_ptr,
    qrstd_ptr,
    krstd_ptr,
    n_rows,
    seq_len,
    cos_bs,
    q_row_stride,
    k_row_stride,
    cos_row_stride,
    sin_row_stride,
    eps,
    N_QH: tl.constexpr,
    N_KH: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PAD_QH: tl.constexpr,
    PAD_KH: tl.constexpr,
    HALF_D: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    if pid >= n_rows:
        return

    batch_idx = pid // seq_len
    seq_idx = pid % seq_len
    cs_row = seq_idx if cos_bs == 1 else (batch_idx * seq_len + seq_idx)

    d_offs = tl.arange(0, HALF_D)
    d_mask = d_offs < (HEAD_DIM // 2)

    cos_h = tl.load(cos_ptr + cs_row * cos_row_stride + d_offs, mask=d_mask, other=0.0)
    sin_h = tl.load(sin_ptr + cs_row * sin_row_stride + d_offs, mask=d_mask, other=0.0)
    qw_1 = tl.load(qw_ptr + d_offs, mask=d_mask, other=0.0)
    qw_2 = tl.load(qw_ptr + (HEAD_DIM // 2) + d_offs, mask=d_mask, other=0.0)
    kw_1 = tl.load(kw_ptr + d_offs, mask=d_mask, other=0.0)
    kw_2 = tl.load(kw_ptr + (HEAD_DIM // 2) + d_offs, mask=d_mask, other=0.0)

    # --- Q heads ---
    qh_offs = tl.arange(0, PAD_QH)[:, None]
    q_mask = (qh_offs < N_QH) & d_mask[None, :]
    q_base = pid * q_row_stride + qh_offs * HEAD_DIM + d_offs[None, :]

    q1 = tl.load(q_ptr + q_base, mask=q_mask, other=0.0).to(tl.float32)
    q2 = tl.load(q_ptr + q_base + (HEAD_DIM // 2), mask=q_mask, other=0.0).to(tl.float32)
    q_var = (tl.sum(q1 * q1 + q2 * q2, axis=1) / HEAD_DIM) + eps
    q_rstd = tl.rsqrt(q_var)
    tl.store(qrstd_ptr + pid * N_QH + tl.arange(0, PAD_QH), q_rstd, mask=tl.arange(0, PAD_QH) < N_QH)

    # Llama casting mode: cast normalized x back to activation dtype, multiply weight (rounded to activation dtype), then rotate-half.
    qn1 = ((q1 * q_rstd[:, None]).to(qw_1.dtype) * qw_1[None, :]).to(qw_1.dtype).to(sin_h.dtype)
    qn2 = ((q2 * q_rstd[:, None]).to(qw_2.dtype) * qw_2[None, :]).to(qw_2.dtype).to(sin_h.dtype)
    qo1 = qn1 * cos_h[None, :] - qn2 * sin_h[None, :]
    qo2 = qn2 * cos_h[None, :] + qn1 * sin_h[None, :]
    tl.store(q_out_ptr + q_base, qo1, mask=q_mask)
    tl.store(q_out_ptr + q_base + (HEAD_DIM // 2), qo2, mask=q_mask)

    # --- K heads ---
    kh_offs = tl.arange(0, PAD_KH)[:, None]
    k_mask = (kh_offs < N_KH) & d_mask[None, :]
    k_base = pid * k_row_stride + kh_offs * HEAD_DIM + d_offs[None, :]

    k1 = tl.load(k_ptr + k_base, mask=k_mask, other=0.0).to(tl.float32)
    k2 = tl.load(k_ptr + k_base + (HEAD_DIM // 2), mask=k_mask, other=0.0).to(tl.float32)
    k_var = (tl.sum(k1 * k1 + k2 * k2, axis=1) / HEAD_DIM) + eps
    k_rstd = tl.rsqrt(k_var)
    tl.store(krstd_ptr + pid * N_KH + tl.arange(0, PAD_KH), k_rstd, mask=tl.arange(0, PAD_KH) < N_KH)

    kn1 = ((k1 * k_rstd[:, None]).to(kw_1.dtype) * kw_1[None, :]).to(kw_1.dtype).to(sin_h.dtype)
    kn2 = ((k2 * k_rstd[:, None]).to(kw_2.dtype) * kw_2[None, :]).to(kw_2.dtype).to(sin_h.dtype)
    ko1 = kn1 * cos_h[None, :] - kn2 * sin_h[None, :]
    ko2 = kn2 * cos_h[None, :] + kn1 * sin_h[None, :]
    tl.store(k_out_ptr + k_base, ko1, mask=k_mask)
    tl.store(k_out_ptr + k_base + (HEAD_DIM // 2), ko2, mask=k_mask)


@triton.jit(do_not_specialize=["n_rows", "seq_len", "cos_bs"])
def _qk_rmsnorm_rope_bwd_kernel(
    dq_out_ptr,
    dk_out_ptr,
    q_ptr,
    k_ptr,
    qw_ptr,
    kw_ptr,
    cos_ptr,
    sin_ptr,
    qrstd_ptr,
    krstd_ptr,
    dq_in_ptr,
    dk_in_ptr,
    dqw_part_ptr,
    dkw_part_ptr,
    n_rows,
    seq_len,
    cos_bs,
    dq_out_stride,
    dk_out_stride,
    q_row_stride,
    k_row_stride,
    cos_row_stride,
    sin_row_stride,
    N_QH: tl.constexpr,
    N_KH: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PAD_QH: tl.constexpr,
    PAD_KH: tl.constexpr,
    HALF_D: tl.constexpr,
    NUM_PROGS: tl.constexpr,
):
    prog_id = tl.program_id(0).to(tl.int64)
    d_offs = tl.arange(0, HALF_D)
    d_mask = d_offs < (HEAD_DIM // 2)

    qw_1 = tl.load(qw_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
    qw_2 = tl.load(qw_ptr + (HEAD_DIM // 2) + d_offs, mask=d_mask, other=0.0).to(tl.float32)
    kw_1 = tl.load(kw_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
    kw_2 = tl.load(kw_ptr + (HEAD_DIM // 2) + d_offs, mask=d_mask, other=0.0).to(tl.float32)

    dqw_acc_1 = tl.zeros((HALF_D,), dtype=tl.float32)
    dqw_acc_2 = tl.zeros((HALF_D,), dtype=tl.float32)
    dkw_acc_1 = tl.zeros((HALF_D,), dtype=tl.float32)
    dkw_acc_2 = tl.zeros((HALF_D,), dtype=tl.float32)

    qh_offs = tl.arange(0, PAD_QH)[:, None]
    kh_offs = tl.arange(0, PAD_KH)[:, None]
    q_mask = (qh_offs < N_QH) & d_mask[None, :]
    k_mask = (kh_offs < N_KH) & d_mask[None, :]

    for pid in range(prog_id, n_rows, NUM_PROGS):
        batch_idx = pid // seq_len
        seq_idx = pid % seq_len
        cs_row = seq_idx if cos_bs == 1 else (batch_idx * seq_len + seq_idx)

        cos_h = tl.load(cos_ptr + cs_row * cos_row_stride + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        sin_h = tl.load(sin_ptr + cs_row * sin_row_stride + d_offs, mask=d_mask, other=0.0).to(tl.float32)

        # --- Q backward ---
        dq_base = pid * dq_out_stride + qh_offs * HEAD_DIM + d_offs[None, :]
        q_base = pid * q_row_stride + qh_offs * HEAD_DIM + d_offs[None, :]
        dy_q1 = tl.load(dq_out_ptr + dq_base, mask=q_mask, other=0.0).to(tl.float32)
        dy_q2 = tl.load(dq_out_ptr + dq_base + (HEAD_DIM // 2), mask=q_mask, other=0.0).to(tl.float32)
        dqn1 = dy_q1 * cos_h[None, :] + dy_q2 * sin_h[None, :]
        dqn2 = dy_q2 * cos_h[None, :] - dy_q1 * sin_h[None, :]

        q1 = tl.load(q_ptr + q_base, mask=q_mask, other=0.0).to(tl.float32)
        q2 = tl.load(q_ptr + q_base + (HEAD_DIM // 2), mask=q_mask, other=0.0).to(tl.float32)
        q_rstd = tl.load(
            qrstd_ptr + pid * N_QH + tl.arange(0, PAD_QH), mask=tl.arange(0, PAD_QH) < N_QH, other=0.0
        )[:, None]
        qhat1 = q1 * q_rstd
        qhat2 = q2 * q_rstd

        dqw_acc_1 += tl.sum(tl.where(q_mask, dqn1 * qhat1.to(qw_ptr.dtype.element_ty).to(tl.float32), 0.0), axis=0)
        dqw_acc_2 += tl.sum(tl.where(q_mask, dqn2 * qhat2.to(qw_ptr.dtype.element_ty).to(tl.float32), 0.0), axis=0)

        gq1 = dqn1 * qw_1[None, :]
        gq2 = dqn2 * qw_2[None, :]
        c_q = tl.sum(tl.where(q_mask, gq1 * qhat1 + gq2 * qhat2, 0.0), axis=1)[:, None] / HEAD_DIM
        dq1 = q_rstd * (gq1 - qhat1 * c_q)
        dq2 = q_rstd * (gq2 - qhat2 * c_q)
        tl.store(dq_in_ptr + q_base, dq1, mask=q_mask)
        tl.store(dq_in_ptr + q_base + (HEAD_DIM // 2), dq2, mask=q_mask)

        # --- K backward ---
        dk_base = pid * dk_out_stride + kh_offs * HEAD_DIM + d_offs[None, :]
        k_base = pid * k_row_stride + kh_offs * HEAD_DIM + d_offs[None, :]
        dy_k1 = tl.load(dk_out_ptr + dk_base, mask=k_mask, other=0.0).to(tl.float32)
        dy_k2 = tl.load(dk_out_ptr + dk_base + (HEAD_DIM // 2), mask=k_mask, other=0.0).to(tl.float32)
        dkn1 = dy_k1 * cos_h[None, :] + dy_k2 * sin_h[None, :]
        dkn2 = dy_k2 * cos_h[None, :] - dy_k1 * sin_h[None, :]

        k1 = tl.load(k_ptr + k_base, mask=k_mask, other=0.0).to(tl.float32)
        k2 = tl.load(k_ptr + k_base + (HEAD_DIM // 2), mask=k_mask, other=0.0).to(tl.float32)
        k_rstd = tl.load(
            krstd_ptr + pid * N_KH + tl.arange(0, PAD_KH), mask=tl.arange(0, PAD_KH) < N_KH, other=0.0
        )[:, None]
        khat1 = k1 * k_rstd
        khat2 = k2 * k_rstd

        dkw_acc_1 += tl.sum(tl.where(k_mask, dkn1 * khat1.to(kw_ptr.dtype.element_ty).to(tl.float32), 0.0), axis=0)
        dkw_acc_2 += tl.sum(tl.where(k_mask, dkn2 * khat2.to(kw_ptr.dtype.element_ty).to(tl.float32), 0.0), axis=0)

        gk1 = dkn1 * kw_1[None, :]
        gk2 = dkn2 * kw_2[None, :]
        c_k = tl.sum(tl.where(k_mask, gk1 * khat1 + gk2 * khat2, 0.0), axis=1)[:, None] / HEAD_DIM
        dk1 = k_rstd * (gk1 - khat1 * c_k)
        dk2 = k_rstd * (gk2 - khat2 * c_k)
        tl.store(dk_in_ptr + k_base, dk1, mask=k_mask)
        tl.store(dk_in_ptr + k_base + (HEAD_DIM // 2), dk2, mask=k_mask)

    tl.store(dqw_part_ptr + prog_id * HEAD_DIM + d_offs, dqw_acc_1, mask=d_mask)
    tl.store(dqw_part_ptr + prog_id * HEAD_DIM + (HEAD_DIM // 2) + d_offs, dqw_acc_2, mask=d_mask)
    tl.store(dkw_part_ptr + prog_id * HEAD_DIM + d_offs, dkw_acc_1, mask=d_mask)
    tl.store(dkw_part_ptr + prog_id * HEAD_DIM + (HEAD_DIM // 2) + d_offs, dkw_acc_2, mask=d_mask)


class _FusedQKRmsNormRope(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q_c = q.contiguous()
        k_c = k.contiguous()
        cos_c = cos.contiguous()
        sin_c = sin.contiguous()

        bsz, seq_len, n_qh, head_dim = q_c.shape
        n_kh = k_c.shape[2]
        n_rows = bsz * seq_len
        pad_qh = max(1, triton.next_power_of_2(n_qh))
        pad_kh = max(1, triton.next_power_of_2(n_kh))
        half_d = max(16, triton.next_power_of_2(head_dim // 2))

        q_out = torch.empty_like(q_c)
        k_out = torch.empty_like(k_c)
        qrstd = torch.empty((n_rows, n_qh), device=q_c.device, dtype=torch.float32)
        krstd = torch.empty((n_rows, n_kh), device=k_c.device, dtype=torch.float32)

        num_warps = 8 if pad_qh * half_d >= 2048 else 4
        _qk_rmsnorm_rope_fwd_kernel[(n_rows,)](
            q_c,
            k_c,
            q_weight,
            k_weight,
            cos_c,
            sin_c,
            q_out,
            k_out,
            qrstd,
            krstd,
            n_rows,
            seq_len,
            cos_c.shape[0],
            n_qh * head_dim,
            n_kh * head_dim,
            cos_c.stride(-2),
            sin_c.stride(-2),
            eps,
            N_QH=n_qh,
            N_KH=n_kh,
            HEAD_DIM=head_dim,
            PAD_QH=pad_qh,
            PAD_KH=pad_kh,
            HALF_D=half_d,
            num_warps=num_warps,
        )
        ctx.save_for_backward(q_c, k_c, q_weight, k_weight, cos_c, sin_c, qrstd, krstd)
        ctx.meta = (bsz, seq_len, n_qh, n_kh, head_dim, pad_qh, pad_kh, half_d, num_warps)
        return q_out.transpose(1, 2), k_out.transpose(1, 2)

    @staticmethod
    def backward(ctx, dq_transposed: torch.Tensor, dk_transposed: torch.Tensor):
        q_c, k_c, q_weight, k_weight, cos_c, sin_c, qrstd, krstd = ctx.saved_tensors
        bsz, seq_len, n_qh, n_kh, head_dim, pad_qh, pad_kh, half_d, num_warps = ctx.meta
        n_rows = bsz * seq_len

        dq_out = dq_transposed.transpose(1, 2).contiguous()
        dk_out = dk_transposed.transpose(1, 2).contiguous()
        dq_in = torch.empty_like(q_c)
        dk_in = torch.empty_like(k_c)

        num_progs = 256 if n_rows >= 256 else max(1, triton.next_power_of_2(n_rows))
        dqw_part = torch.empty((num_progs, head_dim), device=q_c.device, dtype=torch.float32)
        dkw_part = torch.empty((num_progs, head_dim), device=k_c.device, dtype=torch.float32)

        _qk_rmsnorm_rope_bwd_kernel[(num_progs,)](
            dq_out,
            dk_out,
            q_c,
            k_c,
            q_weight,
            k_weight,
            cos_c,
            sin_c,
            qrstd,
            krstd,
            dq_in,
            dk_in,
            dqw_part,
            dkw_part,
            n_rows,
            seq_len,
            cos_c.shape[0],
            n_qh * head_dim,
            n_kh * head_dim,
            n_qh * head_dim,
            n_kh * head_dim,
            cos_c.stride(-2),
            sin_c.stride(-2),
            N_QH=n_qh,
            N_KH=n_kh,
            HEAD_DIM=head_dim,
            PAD_QH=pad_qh,
            PAD_KH=pad_kh,
            HALF_D=half_d,
            NUM_PROGS=num_progs,
            num_warps=num_warps,
        )
        dqw = dqw_part.sum(dim=0).to(q_weight.dtype) if q_weight.requires_grad else None
        dkw = dkw_part.sum(dim=0).to(k_weight.dtype) if k_weight.requires_grad else None
        return (
            dq_in if q_c.requires_grad else None,
            dk_in if k_c.requires_grad else None,
            dqw,
            dkw,
            None,
            None,
            None,
        )


def fused_qk_rmsnorm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``q`` ``[B, S, H_q, D]`` and ``k`` ``[B, S, H_kv, D]`` normalized and rotated in one pass, returned as
    ``[B, H, S, D]`` views backed by contiguous ``[B, S, H, D]`` storage."""
    return _FusedQKRmsNormRope.apply(q, k, q_weight, k_weight, cos, sin, eps)
