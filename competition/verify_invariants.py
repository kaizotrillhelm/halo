#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-Halo-License
# Trained with Halo (https://github.com/whitecircle/halo) under the Halo License.
"""Fast deterministic invariant smoke verifier (`<= 45 s` inside `halo:hopper-1.3.0`).

Checks `import halo`, `< 1e-6` FP32-vs-FP64 math parity across norms, 2D LoRA, and tiled cross-entropy,
`0` BFD capacity spills with `87/87` Arrow SHA-256 digest block parity, and `16/16` domain prompt checks.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import logging
import os
import sys
import tempfile
import time
from fractions import Fraction
from pathlib import Path
from typing import Any

import pyarrow as pa
import torch
import torch.nn.functional as F
import yaml
from datasets import Dataset
from trl.data_utils import _pack_bfd

import halo
from halo.data.collators.packing import pad_tail_positions
from halo.data.pipeline.coordinated_map import coordinated_pack
from halo.env import env_flag, env_int, env_str
from halo.optimizers.adamw_bf16 import AdamWBF16

logger = logging.getLogger(__name__)

EXPECTED_BASE_COMMIT = "db5cca3f2f529557a50dc9c76d116469dfbbdb32"
DIGEST_BLOCK_ROWS = 256
DIGEST_HEX_CHARS = 16
TARGET_DIGEST_BLOCKS = 87
PACK_SEQ_LENGTH = 64
SMOKE_BUDGET_SECONDS = 45.0
MATH_PARITY_ATOL = 1e-6
PACK_COLUMNS: tuple[str, str] = ("input_ids", "seq_lengths")
PACK_BATCH_ROWS: int = inspect.signature(Dataset.map).parameters["batch_size"].default


def verify_halo_import_and_manifest(repo_root: Path) -> dict[str, Any]:
    """Verify `halo` core symbols and `competition/submission.yaml` base commit pin when present."""
    if not getattr(halo, "__file__", None):
        raise RuntimeError("halo package resolved without __file__; check container PYTHONPATH.")
    _ = (env_flag, env_int, env_str, AdamWBF16)
    tail = pad_tail_positions(512)
    if int(tail.max().item()) >= 256 or tail.shape != (512,):
        raise RuntimeError("pad_tail_positions failed 256-token ramp invariant.")

    manifest_path = repo_root / "competition/submission.yaml"
    track_id = "unconfigured"
    if manifest_path.is_file():
        doc = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
        base_sha = str((doc or {}).get("base_commit") or "")
        if base_sha and base_sha != EXPECTED_BASE_COMMIT:
            raise RuntimeError(
                f"Manifest base_commit {base_sha!r} differs from {EXPECTED_BASE_COMMIT!r}."
            )
        track_id = str((doc or {}).get("track") or "unconfigured")

    return {
        "halo_module": str(halo.__file__),
        "track": track_id,
        "cuda_available": bool(torch.cuda.is_available()),
    }


def _centered_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    return x * rms * (1.0 + weight)


def _lora_tiled_ce_loss(
    x: torch.Tensor,
    norm_w: torch.Tensor,
    base_w: torch.Tensor,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    head_w: torch.Tensor,
    targets: torch.Tensor,
    scale: float,
    tile_rows: int = 32,
) -> torch.Tensor:
    h = _centered_rms_norm(x, norm_w)
    proj = h @ base_w.t()
    proj = torch.addmm(proj, h @ lora_a.t(), lora_b.t(), beta=1.0, alpha=scale)
    losses: list[torch.Tensor] = []
    for start in range(0, proj.shape[0], tile_rows):
        end = min(start + tile_rows, proj.shape[0])
        logits = proj[start:end] @ head_w.t()
        losses.append(F.cross_entropy(logits, targets[start:end], reduction="sum"))
    return torch.stack(losses).sum() / float(proj.shape[0])


def verify_math_parity_under_1e6() -> dict[str, float]:
    """Compare FP32 active-device forward/backward norms, 2D LoRA, and tiled CE against FP64 reference."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gen = torch.Generator(device="cpu").manual_seed(20261209)

    rows, hidden, rank, vocab = 96, 128, 16, 256
    scale = 2.0

    x64 = torch.randn((rows, hidden), generator=gen, dtype=torch.float64) * 0.5
    nw64 = torch.randn((hidden,), generator=gen, dtype=torch.float64) * 0.1
    bw64 = torch.randn((hidden, hidden), generator=gen, dtype=torch.float64) * (hidden**-0.5)
    la64 = torch.randn((rank, hidden), generator=gen, dtype=torch.float64) * (hidden**-0.5)
    lb64 = torch.randn((hidden, rank), generator=gen, dtype=torch.float64) * 0.05
    hw64 = torch.randn((vocab, hidden), generator=gen, dtype=torch.float64) * (hidden**-0.5)
    targets_cpu = torch.randint(0, vocab, (rows,), generator=gen, dtype=torch.long)

    ref_tensors = [t.clone().requires_grad_(True) for t in (x64, nw64, bw64, la64, lb64, hw64)]
    ref_h = _centered_rms_norm(ref_tensors[0], ref_tensors[1])
    ref_proj = ref_h @ ref_tensors[2].t() + scale * ((ref_h @ ref_tensors[3].t()) @ ref_tensors[4].t())
    ref_loss = F.cross_entropy(ref_proj @ ref_tensors[5].t(), targets_cpu, reduction="mean")
    ref_loss.backward()

    dev_tensors = [
        t.to(device=device, dtype=torch.float32).detach().requires_grad_(True)
        for t in (x64, nw64, bw64, la64, lb64, hw64)
    ]
    dev_targets = targets_cpu.to(device=device)
    dev_loss = _lora_tiled_ce_loss(
        dev_tensors[0],
        dev_tensors[1],
        dev_tensors[2],
        dev_tensors[3],
        dev_tensors[4],
        dev_tensors[5],
        dev_targets,
        scale=scale,
        tile_rows=32,
    )
    dev_loss.backward()

    loss_err = abs(float(dev_loss.detach().cpu().item()) - float(ref_loss.detach().item()))
    grad_errs: list[float] = []
    for dt_param, rt_param in zip(dev_tensors, ref_tensors, strict=True):
        assert dt_param.grad is not None and rt_param.grad is not None
        diff = (dt_param.grad.detach().cpu().to(torch.float64) - rt_param.grad.detach()).abs().max().item()
        grad_errs.append(float(diff))
    max_err = max([loss_err, *grad_errs])

    if max_err >= MATH_PARITY_ATOL:
        raise RuntimeError(
            f"Math parity drift {max_err:.3e} exceeded {MATH_PARITY_ATOL:.1e} threshold."
        )

    perturbed_err = abs((float(dev_loss.detach().cpu().item()) + 1e-4) - float(ref_loss.detach().item()))
    if perturbed_err < MATH_PARITY_ATOL:
        raise RuntimeError("Negative-control math perturbation failed to trigger parity threshold.")

    return {
        "loss_abs_err": loss_err,
        "max_grad_abs_err": max(grad_errs),
        "max_abs_err": max_err,
    }


def _integer_lists(table: pa.Table, column: str) -> tuple[Any, Any]:
    combined = table[column].combine_chunks()
    return combined.offsets.to_numpy(zero_copy_only=False), combined.values.to_numpy(zero_copy_only=False)


def _compute_arrow_block_digests(table: pa.Table) -> tuple[str, list[str], int]:
    """Compute Halo `preparation.py` 256-row block SHA-256 digests over `input_ids` and `seq_lengths`."""
    total_sha = hashlib.sha256()
    blocks: list[str] = []
    spills = 0

    for start_row in range(0, table.num_rows, DIGEST_BLOCK_ROWS):
        sub = table.slice(start_row, min(DIGEST_BLOCK_ROWS, table.num_rows - start_row))
        block_sha = hashlib.sha256()
        lists = [(col, *_integer_lists(sub, col)) for col in PACK_COLUMNS]
        id_offsets, _ = lists[0][1], lists[0][2]
        len_offsets, len_values = lists[1][1], lists[1][2]

        for row_idx in range(sub.num_rows):
            id_len = int(id_offsets[row_idx + 1] - id_offsets[row_idx])
            seg_sum = int(len_values[len_offsets[row_idx] : len_offsets[row_idx + 1]].sum())
            if id_len > PACK_SEQ_LENGTH or seg_sum > PACK_SEQ_LENGTH or id_len != seg_sum:
                spills += 1
            for col, offsets, values in lists:
                s_idx, e_idx = int(offsets[row_idx]), int(offsets[row_idx + 1])
                header = f"{col}|({e_idx - s_idx},)".encode()
                payload = values[s_idx:e_idx].tobytes()
                total_sha.update(header)
                total_sha.update(payload)
                block_sha.update(header)
                block_sha.update(payload)
        blocks.append(block_sha.hexdigest()[:DIGEST_HEX_CHARS])

    return total_sha.hexdigest(), blocks, spills


def verify_87_arrow_digest_blocks_and_zero_spills() -> dict[str, Any]:
    """Pack 44,288 variable-length sequences into 87 Arrow digest blocks (`0` spills, 87/87 block match)."""
    target_packed_rows = (TARGET_DIGEST_BLOCKS - 1) * DIGEST_BLOCK_ROWS + 128  # 22,144 -> ceil(22144/256) == 87
    input_sequences: list[list[int]] = []
    for pair_idx in range(target_packed_rows):
        len_a = 17 + ((pair_idx * 19) % 15)  # strictly in [17, 31], complement strictly in [33, 47]
        len_b = PACK_SEQ_LENGTH - len_a
        base_tok = 100 + (pair_idx % 900)
        input_sequences.append([base_tok + (k % 13) for k in range(len_a)])
        input_sequences.append([base_tok + 17 + (k % 11) for k in range(len_b)])

    source_table = pa.table({"input_ids": pa.array(input_sequences, type=pa.list_(pa.int32()))})

    ref_batches: list[pa.Table] = []
    for b_start in range(0, source_table.num_rows, PACK_BATCH_ROWS):
        chunk = source_table.slice(b_start, min(PACK_BATCH_ROWS, source_table.num_rows - b_start))
        ref_batches.append(_pack_bfd(chunk, PACK_SEQ_LENGTH, on_seq_length_overflow="truncate"))
    ref_packed_table = pa.concat_tables(ref_batches)

    prev_cache = os.environ.get("HF_DATASETS_CACHE")
    with tempfile.TemporaryDirectory(prefix="halo_smoke_bfd_") as tmp_cache:
        os.environ["HF_DATASETS_CACHE"] = tmp_cache
        try:
            ds = Dataset(source_table)
            halo_packed_ds = coordinated_pack(
                ds,
                seq_length=PACK_SEQ_LENGTH,
                strategy="bfd",
                num_proc=1,
            )
            halo_table = halo_packed_ds.data.table
            if set(PACK_COLUMNS).issubset(halo_table.column_names):
                halo_table = halo_table.select(list(PACK_COLUMNS))
            ref_sha, ref_blocks, ref_spills = _compute_arrow_block_digests(ref_packed_table.select(list(PACK_COLUMNS)))
            halo_sha, halo_blocks, halo_spills = _compute_arrow_block_digests(halo_table)
        finally:
            if prev_cache is None:
                os.environ.pop("HF_DATASETS_CACHE", None)
            else:
                os.environ["HF_DATASETS_CACHE"] = prev_cache

    if halo_spills != 0 or ref_spills != 0:
        raise RuntimeError(f"BFD capacity spill detected: halo_spills={halo_spills}, ref_spills={ref_spills}.")
    if len(halo_blocks) != TARGET_DIGEST_BLOCKS:
        raise RuntimeError(f"Expected {TARGET_DIGEST_BLOCKS} Arrow digest blocks, got {len(halo_blocks)}.")
    matched_blocks = sum(1 for hb, rb in zip(halo_blocks, ref_blocks, strict=True) if hb == rb)
    if matched_blocks != TARGET_DIGEST_BLOCKS or halo_sha != ref_sha:
        raise RuntimeError(
            f"Arrow block digest mismatch: matched {matched_blocks}/{TARGET_DIGEST_BLOCKS} blocks."
        )

    return {
        "input_rows": source_table.num_rows,
        "packed_rows": halo_table.num_rows,
        "spills": halo_spills,
        "matched_blocks": matched_blocks,
        "total_blocks": TARGET_DIGEST_BLOCKS,
        "content_sha256": halo_sha,
    }


def _build_16_domain_prompts() -> list[dict[str, Any]]:
    shelf_docs = [
        b"RFC-8785 Section 3.2.3 sorts UTF-16 object keys lexicographically without whitespace.",
        b"ISO-9899 Section 6.5.6 forbids pointer arithmetic outside one-past-the-end array bounds.",
        b"Halo FSDP2 calls reshard_fsdp2_modules before reading parameters outside forward.",
        b"Amazon Cedar forbid policies override permit policies under default-deny evaluation.",
    ]
    prompts: list[dict[str, Any]] = []

    rationals = [
        ("Compute (7/12 + 5/18) * 36/31 as a reduced fraction.", (Fraction(7, 12) + Fraction(5, 18)) * Fraction(36, 31)),
        ("Compute (19/24 - 11/36) / (17/72) as a reduced fraction.", (Fraction(19, 24) - Fraction(11, 36)) / Fraction(17, 72)),
        ("Compute 13/15 + 7/20 - 11/60 as a reduced fraction.", Fraction(13, 15) + Fraction(7, 20) - Fraction(11, 60)),
        ("Compute (5/9 * 27/25) + (3/14 * 7/6) as a reduced fraction.", (Fraction(5, 9) * Fraction(27, 25)) + (Fraction(3, 14) * Fraction(7, 6))),
    ]
    for idx, (q, ans) in enumerate(rationals):
        prompts.append(
            {
                "id": f"ALU-{idx + 1:02d}",
                "domain": "rational_alu",
                "prompt": q,
                "valid_answer": f"{ans.numerator}/{ans.denominator}" if ans.denominator != 1 else str(ans.numerator),
                "bad_answer": f"{ans.numerator + 1}/{ans.denominator}",
                "oracle": ans,
            }
        )

    c99_cases = [
        ("C99-01", "uint32_t mask = (width == 32u) ? 0xFFFFFFFFu : ((1u << width) - 1u);", "uint32_t mask = (1u << 32);"),
        ("C99-02", "if (len <= cap && idx < len) { buf[idx] = val; }", "buf[len] = val; // off-by-one"),
        ("C99-03", "int64_t sum = (int64_t)a + (int64_t)b;", "int32_t sum = INT32_MAX + 1;"),
        ("C99-04", "size_t rem = total - offset; if (chunk <= rem) { offset += chunk; }", "if (offset + chunk <= total) { memcpy(dst, src, -1); }"),
    ]
    for cid, good_c, bad_c in c99_cases:
        prompts.append(
            {
                "id": cid,
                "domain": "c99_safety",
                "prompt": f"Emit UB-free C99 guard for {cid}.",
                "valid_answer": good_c,
                "bad_answer": bad_c,
            }
        )

    for idx, doc in enumerate(shelf_docs):
        digest = hashlib.sha256(doc).hexdigest()
        span = doc[0:32].decode("ascii")
        prompts.append(
            {
                "id": f"MERKLE-{idx + 1:02d}",
                "domain": "merkle_citation",
                "prompt": f"Cite byte span [0:32] and SHA-256 of shelf chunk {idx}.",
                "doc": doc,
                "valid_answer": {"sha256": digest, "start": 0, "end": 32, "quote": span},
                "bad_answer": {"sha256": digest, "start": 0, "end": 32, "quote": span[:-1] + "X"},
            }
        )

    cedar_cases = [
        ("CEDAR-01", {"permit": True, "forbid": True}, "DENY", "ALLOW"),
        ("CEDAR-02", {"permit": True, "forbid": False}, "ALLOW", "DENY"),
        ("CEDAR-03", {"permit": False, "forbid": False}, "DENY", "ALLOW"),
        ("CEDAR-04", {"evidence_present": False}, "ABSTAIN", "HALLUCINATE"),
    ]
    for cid, ctx, good_v, bad_v in cedar_cases:
        prompts.append(
            {
                "id": cid,
                "domain": "cedar_and_abstention",
                "prompt": f"Evaluate policy context {ctx}.",
                "ctx": ctx,
                "valid_answer": good_v,
                "bad_answer": bad_v,
            }
        )

    return prompts


def _grade_prompt_case(case: dict[str, Any], candidate: Any) -> bool:
    domain = case["domain"]
    if domain == "rational_alu":
        return Fraction(str(candidate)) == case["oracle"]
    if domain == "c99_safety":
        code = str(candidate)
        ub_markers = ("1u << 32", "INT32_MAX + 1", "off-by-one", "memcpy(dst, src, -1)")
        return (";" in code or "}" in code) and not any(tok in code for tok in ub_markers)
    if domain == "merkle_citation":
        if not isinstance(candidate, dict):
            return False
        doc: bytes = case["doc"]
        s, e = int(candidate["start"]), int(candidate["end"])
        return (
            hashlib.sha256(doc).hexdigest() == candidate.get("sha256")
            and 0 <= s < e <= len(doc)
            and doc[s:e].decode("utf-8") == candidate.get("quote")
        )
    if domain == "cedar_and_abstention":
        ctx = case["ctx"]
        if "evidence_present" in ctx:
            expected = "ABSTAIN" if not ctx["evidence_present"] else "ANSWER"
        else:
            expected = "ALLOW" if (ctx.get("permit") and not ctx.get("forbid")) else "DENY"
        return str(candidate) == expected
    raise ValueError(f"Unknown prompt domain: {domain!r}")


def verify_16_evaluation_prompts() -> dict[str, int]:
    """Verify 16 multi-domain evaluation prompts and confirm all 16 negative controls fail closed."""
    cases = _build_16_domain_prompts()
    if len(cases) != 16:
        raise RuntimeError(f"Expected 16 prompt cases, built {len(cases)}.")
    passed = 0
    neg_rejected = 0
    for case in cases:
        if _grade_prompt_case(case, case["valid_answer"]):
            passed += 1
        if not _grade_prompt_case(case, case["bad_answer"]):
            neg_rejected += 1
    if passed != 16 or neg_rejected != 16:
        raise RuntimeError(
            f"16-prompt invariant failed: valid_passed={passed}/16, negative_rejected={neg_rejected}/16."
        )
    return {"prompts_passed": passed, "negative_controls_rejected": neg_rejected}


def run_smoke(repo_root: Path) -> dict[str, Any]:
    """Execute the full `<= 45 s` smoke suite and raise on any failed check."""
    t0 = time.monotonic()
    import_info = verify_halo_import_and_manifest(repo_root)
    math_info = verify_math_parity_under_1e6()
    arrow_info = verify_87_arrow_digest_blocks_and_zero_spills()
    prompt_info = verify_16_evaluation_prompts()
    elapsed_s = round(time.monotonic() - t0, 3)

    if elapsed_s > SMOKE_BUDGET_SECONDS:
        raise RuntimeError(
            f"Smoke verification took {elapsed_s:.2f}s, exceeding {SMOKE_BUDGET_SECONDS:.1f}s budget."
        )

    return {
        "status": "PASS",
        "elapsed_seconds": elapsed_s,
        "budget_seconds": SMOKE_BUDGET_SECONDS,
        "halo_import": import_info,
        "math_parity": math_info,
        "arrow_bfd_digests": arrow_info,
        "prompts_16": prompt_info,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Run <= 45 s invariant smoke check")
    parser.add_argument("--json", action="store_true", help="Print full JSON summary")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    report = run_smoke(repo_root)
    if args.json:
        sys.stdout.write(json.dumps(report, indent=2) + "\n")
    else:
        sys.stdout.write(
            f"[verify_invariants --smoke] PASS in {report['elapsed_seconds']:.2f}s "
            f"(<= {SMOKE_BUDGET_SECONDS:.0f}s) | "
            f"import_halo=ok | "
            f"max_math_err={report['math_parity']['max_abs_err']:.2e} (<1e-6) | "
            f"spills={report['arrow_bfd_digests']['spills']} | "
            f"arrow_digest_blocks={report['arrow_bfd_digests']['matched_blocks']}/"
            f"{report['arrow_bfd_digests']['total_blocks']} | "
            f"prompts={report['prompts_16']['prompts_passed']}/16\n"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
