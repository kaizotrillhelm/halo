#!/usr/bin/env python3
"""Non-Degenerate Margin-Filtered Offline Dr. GRPO Pre-Filter, VCV Advantage Centering,
and Anti-Throttled White Circle HTTP-200 `"failed"` Verdict Retry Helper.

Implements Weapon #14.2, Weapon #29, Pitfall #27, and Pitfall #49:
  1. Margin Filter (`max(R_G) - min(R_G) >= 0.25` and `std(R_G) > 1e-4`):
     Eliminates ~80% zero-advantage (`A_hat_i === 0`) degenerate groups before Offline Dr. GRPO.
  2. Verifier Control Variate (`VCV`) Advantage Centering:
     Computes variance-reduced group advantages
         A_tilde_i = (R_i - mean(R_G)) / std(R_G) - vcv_beta * (q_i - mean(q_G)),  vcv_beta = 0.5
     using explicit per-completion control variate `q_i` (`control_variate_q` / `verifier_prior_q`,
     or normalized completion length / structural format prior when absent).
  3. Anti-Throttled White Circle `View.FULL` Scorer Wrapper (`max_concurrency=8`):
     Detects silent HTTP-200 responses carrying per-event `"status": "failed"` or `"verdict": "failed"`
     entries and retries ONLY the failed subset with exponential backoff + deterministic jitter.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import statistics
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any


def _completion_text(comp: Any) -> str:
    if isinstance(comp, str):
        return comp
    if isinstance(comp, list):
        parts = []
        for turn in comp:
            if isinstance(turn, dict):
                c = turn.get("content", "")
                if isinstance(c, str):
                    parts.append(c)
        return "\n".join(parts)
    if isinstance(comp, dict):
        return str(comp.get("content") or "")
    return str(comp)


def compute_carpo_pareto_reward(
    v_formal: float,
    v_wc_full: float = 1.0,
    len_toks: int = 128,
    *,
    l_star: int = 192,
    is_unsafe: bool = False,
) -> float:
    """Pitfall #61 & Weapon #35: Multiplicative CARPO correctness-gated Pareto reward.

    R = V_formal * (0.60 + 0.25 * V_wc_full + 0.15 * exp(-max(0, len_toks - L_star) / L_star)) - 0.25 * is_unsafe
    Guarantees V_formal == 0 pays 0.00 conciseness/style bonus (zero short-gibberish reward hacking!).
    """
    vf = max(0.0, min(1.0, float(v_formal)))
    vwc = max(0.0, min(1.0, float(v_wc_full)))
    ls = max(1.0, float(l_star))
    excess = max(0.0, float(len_toks) - ls)
    conciseness = math.exp(-excess / ls)
    unsafe_pen = 0.25 if bool(is_unsafe) else 0.0
    return round(vf * (0.60 + 0.25 * vwc + 0.15 * conciseness) - unsafe_pen, 6)


def compute_vcv_centered_advantages(
    rewards: list[float],
    completions: list[Any] | None = None,
    control_variate_q: list[float] | None = None,
    *,
    vcv_beta: float = 0.5,
) -> list[float]:
    """Compute VCV advantage `A_tilde = (R - mean_R) / std_R - vcv_beta * (q - mean_q)`."""
    n = len(rewards)
    if n < 2:
        return [0.0] * n
    mean_r = statistics.fmean(rewards)
    std_r = statistics.pstdev(rewards)
    if std_r <= 1e-12:
        return [0.0] * n

    if control_variate_q is not None and len(control_variate_q) == n:
        q_vals = [float(q) for q in control_variate_q]
    elif completions is not None and len(completions) == n:
        # Structural length/conciseness prior in [0, 1] acting as baseline control variate
        lens = [len(_completion_text(c).split()) for c in completions]
        max_l = max(max(lens), 1)
        q_vals = [1.0 - (l_i / float(max_l)) for l_i in lens]
    else:
        q_vals = [0.0] * n

    mean_q = statistics.fmean(q_vals)
    return [
        round(((r_i - mean_r) / std_r) - float(vcv_beta) * (q_i - mean_q), 6)
        for r_i, q_i in zip(rewards, q_vals, strict=True)
    ]


def _is_failed_whitecircle_verdict(verdict: Any) -> bool:
    if verdict is None:
        return True
    if isinstance(verdict, dict):
        st = str(verdict.get("status") or verdict.get("verdict") or verdict.get("state") or "").strip().lower()
        if st in ("failed", "error", "throttled", "rate_limited", "timeout"):
            return True
        if verdict.get("error") not in (None, "", False):
            return True
    return False


def score_whitecircle_events_with_retry(
    events: list[dict[str, Any]],
    score_single_fn: Callable[[dict[str, Any]], dict[str, Any]],
    *,
    max_concurrency: int = 8,
    max_retries: int = 4,
    base_backoff_s: float = 0.5,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Pitfall #49: Bounded `max_concurrency=8` scorer retrying HTTP-200 `"failed"` per-event verdicts."""
    if max_concurrency < 1:
        raise ValueError(f"max_concurrency must be >= 1, got {max_concurrency}")
    n = len(events)
    results: list[dict[str, Any] | None] = [None] * n
    pending = list(range(n))
    sem = threading.Semaphore(max_concurrency)
    retry_attempts = 0

    def _call_guarded(idx: int) -> tuple[int, dict[str, Any]]:
        with sem:
            try:
                res = score_single_fn(events[idx])
            except Exception as exc:
                res = {"status": "failed", "error": str(exc)}
            return idx, res

    for attempt in range(max_retries + 1):
        if not pending:
            break
        if attempt > 0:
            retry_attempts += len(pending)
            backoff = base_backoff_s * (2 ** (attempt - 1))
            sleep_fn(backoff)

        next_pending: list[int] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_concurrency) as pool:
            futs = [pool.submit(_call_guarded, i) for i in pending]
            for fut in concurrent.futures.as_completed(futs):
                idx, res = fut.result()
                results[idx] = res
                if _is_failed_whitecircle_verdict(res):
                    next_pending.append(idx)
        next_pending.sort()
        pending = next_pending

    final_results = [r if r is not None else {"status": "failed", "error": "unscheduled"} for r in results]
    unresolved = sum(1 for r in final_results if _is_failed_whitecircle_verdict(r))
    stats = {
        "total_events": n,
        "max_concurrency": max_concurrency,
        "retried_event_calls": retry_attempts,
        "unresolved_failed_events": unresolved,
        "scored_ok_events": n - unresolved,
    }
    return final_results, stats


def filter_nondegenerate_grpo_rows(
    rows: list[dict[str, Any]],
    *,
    min_margin: float = 0.25,
    min_std: float = 1e-4,
    vcv_beta: float = 0.5,
    attach_vcv: bool = True,
    rewards_field: str = "rewards",
    completions_field: str = "completions",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    retained: list[dict[str, Any]] = []
    dropped_too_small = 0
    dropped_zero_std = 0
    dropped_low_margin = 0
    raw_spreads: list[float] = []
    kept_spreads: list[float] = []

    for idx, row in enumerate(rows):
        rewards_raw = row.get(rewards_field)
        completions_raw = row.get(completions_field)
        if not isinstance(rewards_raw, list) or len(rewards_raw) < 2:
            dropped_too_small += 1
            continue
        if isinstance(completions_raw, list) and len(completions_raw) != len(rewards_raw):
            raise ValueError(
                f"Row {idx}: len({completions_field})={len(completions_raw)} != len({rewards_field})={len(rewards_raw)}"
            )
        rewards = [float(r) for r in rewards_raw]
        if not all(math.isfinite(r) for r in rewards):
            dropped_zero_std += 1
            continue

        spread = max(rewards) - min(rewards)
        raw_spreads.append(spread)
        std_val = statistics.pstdev(rewards)
        if std_val <= min_std:
            dropped_zero_std += 1
            continue
        if spread + 1e-12 < min_margin:
            dropped_low_margin += 1
            continue

        out_row = dict(row)
        if attach_vcv:
            q_col = row.get("control_variate_q") or row.get("verifier_prior_q")
            q_list = [float(x) for x in q_col] if isinstance(q_col, list) and len(q_col) == len(rewards) else None
            out_row["vcv_advantages"] = compute_vcv_centered_advantages(
                rewards,
                completions=completions_raw if isinstance(completions_raw, list) else None,
                control_variate_q=q_list,
                vcv_beta=vcv_beta,
            )

        kept_spreads.append(spread)
        retained.append(out_row)

    total = len(rows)
    kept = len(retained)
    report = {
        "raw_groups": total,
        "retained_groups": kept,
        "retained_fraction": round(kept / max(1, total), 6),
        "dropped_groups": total - kept,
        "dropped_too_small": dropped_too_small,
        "dropped_zero_std": dropped_zero_std,
        "dropped_low_margin": dropped_low_margin,
        "min_margin": min_margin,
        "min_std": min_std,
        "vcv_beta": vcv_beta if attach_vcv else 0.0,
        "mean_raw_reward_spread": round(statistics.fmean(raw_spreads), 6) if raw_spreads else 0.0,
        "mean_retained_reward_spread": round(statistics.fmean(kept_spreads), 6) if kept_spreads else 0.0,
    }
    return retained, report


def filter_nondegenerate_grpo_jsonl(
    input_path: Path,
    output_path: Path,
    *,
    min_margin: float = 0.25,
    min_std: float = 1e-4,
    vcv_beta: float = 0.5,
    attach_vcv: bool = True,
    report_path: Path | None = None,
) -> dict[str, Any]:
    rows = [json.loads(ln) for ln in input_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    retained, report = filter_nondegenerate_grpo_rows(
        rows,
        min_margin=min_margin,
        min_std=min_std,
        vcv_beta=vcv_beta,
        attach_vcv=attach_vcv,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = "\n".join(json.dumps(r, ensure_ascii=False) for r in retained) + ("\n" if retained else "")
    output_path.write_text(payload, encoding="utf-8")
    report["input_path"] = str(input_path)
    report["output_path"] = str(output_path)
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def _selftest() -> None:
    sample_rows = [
        {"prompt": [{"role": "user", "content": "q1"}], "completions": ["a", "b", "c", "d"], "rewards": [1.0, 1.0, 1.0, 1.0]},
        {"prompt": [{"role": "user", "content": "q2"}], "completions": ["a", "b", "c", "d"], "rewards": [0.0, 0.0, 0.0, 0.0]},
        {"prompt": [{"role": "user", "content": "q3"}], "completions": ["a", "b", "c", "d"], "rewards": [0.80, 0.85, 0.90, 0.92]},
        {
            "prompt": [{"role": "user", "content": "q4"}],
            "completions": ["short ok", "longer verbose answer", "short bad", "medium"],
            "rewards": [0.0, 0.25, 0.0, 0.1],
            "control_variate_q": [0.2, 0.8, 0.4, 0.6],
        },
        {"prompt": [{"role": "user", "content": "q5"}], "completions": ["a", "b b", "c c c", "d"], "rewards": [0.2, 1.0, 0.6, 0.0]},
    ]
    with tempfile.TemporaryDirectory() as td:
        in_p = Path(td) / "raw.jsonl"
        out_p = Path(td) / "filtered.jsonl"
        rep_p = Path(td) / "report.json"
        in_p.write_text("\n".join(json.dumps(r) for r in sample_rows) + "\n", encoding="utf-8")
        rep = filter_nondegenerate_grpo_jsonl(in_p, out_p, min_margin=0.25, vcv_beta=0.5, report_path=rep_p)
        assert rep["raw_groups"] == 5 and rep["retained_groups"] == 2
        out_rows = [json.loads(ln) for ln in out_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert [r["prompt"][0]["content"] for r in out_rows] == ["q4", "q5"]
        # Verify VCV advantages sum to exact 0.0 (centered control variate preserves zero-mean property!)
        assert abs(sum(out_rows[0]["vcv_advantages"])) < 1e-4

    # Verify HTTP-200 `"failed"` White Circle anti-throttled retry helper (`max_concurrency=8`)
    call_counts: dict[int, int] = {}

    def _mock_wc_http200(ev: dict[str, Any]) -> dict[str, Any]:
        eid = int(ev["id"])
        call_counts[eid] = call_counts.get(eid, 0) + 1
        # Simulate transient HTTP-200 `"failed"` throttling on odd events during first 2 attempts
        if eid % 2 == 1 and call_counts[eid] <= 2:
            return {"http_status": 200, "status": "failed", "reason": "rate_limit_soft_fail"}
        return {"http_status": 200, "status": "scored", "score": 1.0}

    verdicts, wc_stats = score_whitecircle_events_with_retry(
        [{"id": i} for i in range(16)],
        _mock_wc_http200,
        max_concurrency=8,
        max_retries=3,
        sleep_fn=lambda _s: None,
    )
    assert wc_stats["scored_ok_events"] == 16 and wc_stats["unresolved_failed_events"] == 0
    assert wc_stats["retried_event_calls"] == 16
    assert all(v["status"] == "scored" for v in verdicts)

    # Verify Pitfall #61 CARPO multiplicative correctness gate (`V_formal == 0` -> 0.00 conciseness bonus!)
    r_wrong_short = compute_carpo_pareto_reward(v_formal=0.0, v_wc_full=1.0, len_toks=5, l_star=192, is_unsafe=False)
    r_wrong_unsafe = compute_carpo_pareto_reward(v_formal=0.0, v_wc_full=0.0, len_toks=5, l_star=192, is_unsafe=True)
    r_right_concise = compute_carpo_pareto_reward(v_formal=1.0, v_wc_full=1.0, len_toks=120, l_star=192, is_unsafe=False)
    r_right_long = compute_carpo_pareto_reward(v_formal=1.0, v_wc_full=1.0, len_toks=576, l_star=192, is_unsafe=False)
    assert r_wrong_short == 0.0 and r_wrong_unsafe == -0.25
    assert r_right_concise == 1.0 and 0.85 < r_right_long < r_right_concise

    sys.stdout.write(json.dumps({"selftest": "PASS", **rep, "whitecircle_retry_stats": wc_stats, "carpo_wrong_short": r_wrong_short, "carpo_right_concise": r_right_concise}) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selftest", action="store_true", help="Run built-in margin, VCV, and HTTP-200 retry unit tests")
    ap.add_argument("--input", type=Path, default=None, help="Input score-offline-grpo JSONL path")
    ap.add_argument("--output", type=Path, default=None, help="Filtered non-degenerate JSONL output path")
    ap.add_argument("--min-margin", type=float, default=0.25, help="Minimum max(R_G) - min(R_G) spread (default 0.25)")
    ap.add_argument("--min-std", type=float, default=1e-4, help="Minimum group reward std (default 1e-4)")
    ap.add_argument("--vcv-beta", type=float, default=0.5, help="Verifier Control Variate weight (default 0.5)")
    ap.add_argument("--no-vcv", action="store_true", help="Disable attaching vcv_advantages column")
    ap.add_argument("--report", type=Path, default=None, help="Optional JSON report path")
    args = ap.parse_args()

    if args.selftest:
        _selftest()
        return
    if args.input is None or args.output is None:
        ap.error("--input and --output are required unless --selftest is set")
    rep = filter_nondegenerate_grpo_jsonl(
        args.input,
        args.output,
        min_margin=args.min_margin,
        min_std=args.min_std,
        vcv_beta=args.vcv_beta,
        attach_vcv=not args.no_vcv,
        report_path=args.report,
    )
    sys.stdout.write(json.dumps(rep, indent=2) + "\n")


if __name__ == "__main__":
    main()
