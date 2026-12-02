"""Unit tests for compacted supervised-token SFT head scoring and its environment gate."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from trl.trainer.utils import entropy_from_logits

from halo.distributed.rank_uniform_env import rank_uniform_settings
from halo.env import sft_compact_head_enabled
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.model_loading.liger.cross_entropy import compacted_head_loss_and_metrics, sft_head_tile_rows
from halo.models.head_transform import HeadTransform


def test_env_flags_default_on_and_appear_in_rank_uniform_settings(monkeypatch):
    monkeypatch.delenv("HALO_SFT_COMPACT_HEAD", raising=False)
    assert sft_compact_head_enabled() is True
    uniform = rank_uniform_settings()
    assert uniform["HALO_SFT_COMPACT_HEAD"] is True

    monkeypatch.setenv("HALO_SFT_COMPACT_HEAD", "0")
    assert sft_compact_head_enabled() is False


@pytest.mark.parametrize("softcap", [None, 30.0])
def test_cpu_compacted_head_loss_matches_full_sequence_reference(softcap):
    torch.manual_seed(7)
    bsz, seq_len, hidden_dim, vocab_size = 2, 16, 32, 128
    hidden = torch.randn(bsz, seq_len, hidden_dim, requires_grad=True)
    head = nn.Linear(hidden_dim, vocab_size, bias=True)
    labels = torch.randint(0, vocab_size, (bsz, seq_len))
    labels[:, :6] = LABEL_IGNORE_INDEX
    transform = HeadTransform(logit_scale=0.5, softcap=softcap)

    # Full-sequence reference
    full_logits = transform.project(head, hidden)
    shift_logits = full_logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    mask = shift_labels != LABEL_IGNORE_INDEX
    n_active = int(mask.sum().item())
    factor = torch.tensor(1.0 / n_active, dtype=torch.float32)

    ref_loss = F.cross_entropy(
        shift_logits.reshape(-1, vocab_size).float(),
        shift_labels.reshape(-1),
        ignore_index=LABEL_IGNORE_INDEX,
        reduction="sum",
    ) * factor
    ref_corr = int(((shift_logits.argmax(dim=-1) == shift_labels) & mask).sum().item())
    ref_ent = float((entropy_from_logits(shift_logits).float() * mask).sum().item())
    ref_loss.backward()
    ref_dh = hidden.grad.clone()
    ref_dw = head.weight.grad.clone()
    ref_db = head.bias.grad.clone()

    # Compacted path across multiple small tiles
    hidden2 = hidden.detach().clone().requires_grad_(True)
    head2 = nn.Linear(hidden_dim, vocab_size, bias=True)
    with torch.no_grad():
        head2.weight.copy_(head.weight)
        head2.bias.copy_(head.bias)

    shift_flat = shift_labels.reshape(-1)
    positions = (shift_flat != LABEL_IGNORE_INDEX).nonzero().squeeze(-1)
    active_h = transform.scale_hidden(hidden2)[:, :-1, :].reshape(-1, hidden_dim).index_select(0, positions)
    active_t = shift_flat.index_select(0, positions)

    loss, metrics = compacted_head_loss_and_metrics(
        active_h,
        active_t,
        head2.weight,
        head2.bias,
        transform,
        factor,
        tile_rows=5,
    )
    loss.backward()

    assert torch.allclose(loss, ref_loss, atol=1e-5, rtol=1e-5)
    assert int(metrics.correct.item()) == ref_corr
    assert int(metrics.tokens.item()) == n_active
    assert abs(float(metrics.entropy_sum.item()) - ref_ent) < 1e-4
    assert torch.allclose(hidden2.grad, ref_dh, atol=1e-5, rtol=1e-5)
    assert torch.allclose(head2.weight.grad, ref_dw, atol=1e-5, rtol=1e-5)
    assert torch.allclose(head2.bias.grad, ref_db, atol=1e-5, rtol=1e-5)


def test_uncompacted_ignore_index_and_tile_sizing():
    assert sft_head_tile_rows(262144) == 1024
    assert sft_head_tile_rows(65536) == 4096

    torch.manual_seed(11)
    bsz, seq_len, hidden_dim, vocab_size = 2, 12, 32, 96
    hidden = torch.randn(bsz, seq_len, hidden_dim, requires_grad=True)
    head = nn.Linear(hidden_dim, vocab_size, bias=False)
    labels = torch.randint(0, vocab_size, (bsz, seq_len))
    labels[:, :5] = LABEL_IGNORE_INDEX
    transform = HeadTransform(logit_scale=0.5, softcap=30.0)

    full_logits = transform.project(head, hidden)
    shift_logits = full_logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    mask = shift_labels != LABEL_IGNORE_INDEX
    n_active = int(mask.sum().item())
    factor = torch.tensor(1.0 / n_active, dtype=torch.float32)

    ref_loss = F.cross_entropy(
        shift_logits.reshape(-1, vocab_size).float(),
        shift_labels.reshape(-1),
        ignore_index=LABEL_IGNORE_INDEX,
        reduction="sum",
    ) * factor
    ref_corr = int(((shift_logits.argmax(dim=-1) == shift_labels) & mask).sum().item())
    ref_ent = float((entropy_from_logits(shift_logits).float() * mask).sum().item())
    ref_loss.backward()

    hidden2 = hidden.detach().clone().requires_grad_(True)
    head2 = nn.Linear(hidden_dim, vocab_size, bias=False)
    with torch.no_grad():
        head2.weight.copy_(head.weight)

    shifted_h = transform.scale_hidden(hidden2)[:, :-1, :].reshape(-1, hidden_dim)
    shift_flat = shift_labels.reshape(-1)
    loss, metrics = compacted_head_loss_and_metrics(
        shifted_h,
        shift_flat,
        head2.weight,
        None,
        transform,
        factor,
        tile_rows=4,
    )
    loss.backward()

    assert torch.allclose(loss, ref_loss, atol=1e-5, rtol=1e-5)
    assert int(metrics.correct.item()) == ref_corr
    assert int(metrics.tokens.item()) == n_active
    assert abs(float(metrics.entropy_sum.item()) - ref_ent) < 1e-4
    assert torch.allclose(hidden2.grad, hidden.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(head2.weight.grad, head.weight.grad, atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

