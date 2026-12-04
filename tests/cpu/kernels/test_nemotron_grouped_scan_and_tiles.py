#!/usr/bin/env python
"""Equivalence pins for Nemotron-H grouped ``torch.bmm`` chunk scan and wide-vocabulary ``head_logprobs`` tiles."""

import pytest
import torch
from transformers.models.nemotron_h import modeling_nemotron_h as nemotron_modeling

from halo.kernels import head_logprobs
from halo.models.families.nemotron_h import _grouped_chunk_scan


def test_grouped_chunk_scan_matches_upstream_scan_forward_and_backward():
    """Grouped ``torch.bmm`` scan matches upstream ``mamba2_chunk_scan`` across non-aligned lengths and gradients."""
    gen = torch.Generator().manual_seed(77)
    batch, length, heads, head_dim, groups, state_size, chunk_size = 2, 19, 8, 8, 2, 8, 8
    h0 = torch.randn(batch, length, heads, head_dim, generator=gen, requires_grad=True)
    dt0 = (torch.randn(batch, length, heads, generator=gen) - 2.5).requires_grad_(True)
    b0 = torch.randn(batch, length, groups, state_size, generator=gen, requires_grad=True)
    c0 = torch.randn(batch, length, groups, state_size, generator=gen, requires_grad=True)
    a_vec = -torch.exp(torch.randn(heads, generator=gen))
    d_vec = torch.randn(heads, generator=gen)
    dt_bias = torch.randn(heads, generator=gen) * 0.1
    init_state = torch.randn(batch, heads, head_dim, state_size, generator=gen)

    out_fast, st_fast = _grouped_chunk_scan(
        h0, dt0, a_vec, b0, c0, chunk_size, d_vec, dt_bias, init_state, True, (0.0, 10.0)
    )
    loss_fast = out_fast.square().mean() + st_fast.square().mean()
    loss_fast.backward()
    grads_fast = [t.grad.clone() for t in (h0, dt0, b0, c0)]

    h1 = h0.detach().clone().requires_grad_(True)
    dt1 = dt0.detach().clone().requires_grad_(True)
    b1 = b0.detach().clone().requires_grad_(True)
    c1 = c0.detach().clone().requires_grad_(True)
    b_rep = b1.repeat_interleave(heads // groups, dim=2)
    c_rep = c1.repeat_interleave(heads // groups, dim=2)
    out_ref, st_ref = nemotron_modeling.mamba2_chunk_scan(
        h1,
        dt1,
        a_vec,
        b_rep,
        c_rep,
        chunk_size,
        D=d_vec,
        dt_bias=dt_bias,
        initial_states=init_state,
        dt_softplus=True,
        dt_limit=(0.0, 10.0),
        return_final_states=True,
    )
    (out_ref.square().mean() + st_ref.square().mean()).backward()
    grads_ref = [t.grad.clone() for t in (h1, dt1, b1, c1)]

    assert torch.allclose(out_fast, out_ref, atol=1e-5, rtol=1e-4)
    assert torch.allclose(st_fast, st_ref, atol=1e-5, rtol=1e-4)
    for gf, gr in zip(grads_fast, grads_ref, strict=True):
        assert torch.allclose(gf, gr, atol=1e-5, rtol=1e-4)


def test_head_logprobs_wide_vocab_matches_dense_log_softmax(monkeypatch):
    """Chunked ``head_logprobs`` matches dense ``log_softmax`` across wide vocabularies (>65,536 rows)."""
    monkeypatch.setattr(head_logprobs, "_COMPILED_DEVICE_TYPES", frozenset())
    gen = torch.Generator().manual_seed(99)
    rows, hidden_dim, vocab = 6, 16, 66000
    hidden = torch.randn(rows, hidden_dim, generator=gen, dtype=torch.bfloat16, requires_grad=True)
    weight = (torch.randn(vocab, hidden_dim, generator=gen, dtype=torch.bfloat16) * 0.2).requires_grad_(True)
    targets = torch.randint(0, vocab, (rows,), generator=gen)
    targets[2] = -100

    lp_got, ent_got = head_logprobs.chunked_head_logprobs(
        hidden, weight, targets, None, temperature=1.0, compute_entropy=True
    )
    lp_got.sum().backward()
    gh_got, gw_got = hidden.grad.float().clone(), weight.grad.float().clone()

    h_ref = hidden.detach().float().requires_grad_(True)
    w_ref = weight.detach().float().requires_grad_(True)
    logits = h_ref @ w_ref.t()
    lsm = torch.log_softmax(logits, dim=-1)
    safe_t = targets.clamp_min(0)
    lp_ref = torch.where(
        targets >= 0,
        lsm.gather(-1, safe_t.unsqueeze(-1)).squeeze(-1),
        -torch.logsumexp(logits, dim=-1),
    )
    lp_ref.sum().backward()

    assert ent_got is not None
    assert torch.allclose(lp_got.float(), lp_ref, atol=5e-2, rtol=1e-2)
    assert torch.allclose(gh_got, h_ref.grad, atol=5e-2, rtol=2e-2)
    assert torch.allclose(gw_got, w_ref.grad, atol=5e-2, rtol=2e-2)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
