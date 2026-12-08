#!/usr/bin/env python3
"""Hamilton quota apportionment, truncated-fence/tool/CoT audit, and SimHash + 8-gram contamination gate."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections.abc import Sequence
from typing import Any

WORD_RE = re.compile(r"[a-z0-9_]+")
FENCE_RE = re.compile(r"```")
INLINE_TOOL_JSON_RE = re.compile(
    r"(?:<tool_call>\s*(\{.*?\})\s*</tool_call>|<\|content_invoke_tool_json\|>\s*(\{.*?\})\s*<\|end_message\|>)",
    re.DOTALL,
)


def hamilton_quota_counts(weights: dict[str, float], total_n: int) -> dict[str, int]:
    """Exact Hamilton Largest-Remainder integer apportionment summing strictly to total_n."""
    if total_n <= 0 or not weights:
        return {k: 0 for k in weights}
    keys = sorted(weights.keys())
    w_sum = sum(max(0.0, float(weights[k])) for k in keys)
    if w_sum <= 0.0:
        raise ValueError("Sum of quota weights must be positive")

    raw: list[tuple[float, str, int]] = []
    floor_sum = 0
    for k in keys:
        exact = (total_n * max(0.0, float(weights[k]))) / w_sum
        fl = math.floor(exact)
        floor_sum += fl
        raw.append((exact - fl, k, fl))

    rem = total_n - floor_sum
    raw.sort(key=lambda item: (-item[0], item[1]))
    out = {k: fl for _, k, fl in raw}
    for i in range(rem):
        out[raw[i % len(raw)][1]] += 1
    return out


def audit_training_row_hygiene(
    prompt_text: str,
    target_text: str,
    *,
    tool_calls: Sequence[dict[str, Any]] | None = None,
    is_step4_general_anchor: bool = False,
    user_requested_answer_tag: bool = False,
) -> list[str]:
    """Catch clipped code fences, unclosed 7-family CoT blocks, malformed tool JSON, and Step-4 <answer> tags."""
    issues: list[str] = []
    has_tools = bool(tool_calls)
    if not (prompt_text or "").strip() or (not (target_text or "").strip() and not has_tools):
        issues.append("empty_prompt_or_target")
        return issues

    fences = len(FENCE_RE.findall(target_text or ""))
    if fences % 2 != 0:
        issues.append("odd_backtick_fence_count_truncated")

    thought_checks = (
        ("<think>", "</think>", "unclosed_think_block"),
        ("<|channel>thought", "<channel|>", "unclosed_gemma4_thought_block"),
        ("<|content_thinking|>", "<|end_message|>", "unclosed_inkling2_thought_block"),
        ("to=self<|message|>", "<|eom|>", "unclosed_muse_thought_block"),
        ("<|channel|>analysis<|message|>", "<|end|>", "unclosed_harmony_thought_block"),
    )
    for open_tag, close_tag, err_code in thought_checks:
        if open_tag in (target_text or ""):
            last_open = target_text.rfind(open_tag)
            if target_text.find(close_tag, last_open + len(open_tag)) == -1:
                issues.append(err_code)

    for m in INLINE_TOOL_JSON_RE.finditer(target_text or ""):
        blob = m.group(1) or m.group(2) or ""
        try:
            parsed = json.loads(blob)
            if not isinstance(parsed, dict):
                issues.append("invalid_tool_call_json_payload")
        except Exception:
            issues.append("invalid_tool_call_json_payload")

    for tc in tool_calls or ():
        fn = tc.get("function") if isinstance(tc, dict) else None
        if not isinstance(fn, dict) or not fn.get("name"):
            issues.append("invalid_tool_call_schema")
            continue
        args = fn.get("arguments")
        if isinstance(args, str):
            try:
                parsed_args = json.loads(args)
                if not isinstance(parsed_args, dict):
                    issues.append("invalid_tool_call_json_payload")
            except Exception:
                issues.append("invalid_tool_call_json_payload")
        elif args is not None and not isinstance(args, dict):
            issues.append("invalid_tool_call_json_payload")

    if (
        is_step4_general_anchor
        and not user_requested_answer_tag
        and ("<answer>" in (target_text or "") or "</answer>" in (target_text or ""))
    ):
        issues.append("step4_anchor_contaminated_with_answer_wrapper")
    return issues


def _msg_content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        chunks = [
            str(blk.get("text", "")).strip()
            for blk in content
            if isinstance(blk, dict) and blk.get("type") == "text" and str(blk.get("text", "")).strip()
        ]
        return "\n".join(chunks).strip()
    return ""


def extract_row_prompt_parts(row: str | dict[str, Any]) -> tuple[str, str, str]:
    """Extract `(sys_text, dev_text, user_text)` from a prompt string or Halo row dict."""
    if isinstance(row, str):
        txt = row.strip()
        if not txt:
            raise ValueError("Prompt string is blank")
        return "", "", txt
    if not isinstance(row, dict):
        raise ValueError(f"Unsupported row type: {type(row).__name__}")
    if isinstance(row.get("prompt"), str):
        txt = row["prompt"].strip()
        if not txt:
            raise ValueError("row['prompt'] string is blank")
        return "", "", txt
    msgs = row.get("conversation") or row.get("prompt") or row.get("messages") or row.get("conversations")
    if not isinstance(msgs, list) or not msgs:
        raise ValueError("Row lacks non-empty 'conversation', 'prompt', 'messages', or 'conversations' list")
    sys_parts: list[str] = []
    dev_parts: list[str] = []
    user_parts: list[str] = []
    for msg in msgs:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        txt = _msg_content_to_text(msg.get("content", ""))
        if not txt:
            continue
        if role == "system":
            sys_parts.append(txt)
        elif role == "developer":
            dev_parts.append(txt)
        elif role in {"user", "human"}:
            user_parts.append(txt)
    if not user_parts:
        raise ValueError("Row prompt list contains no non-empty 'user'/'human' message")
    return "\n".join(sys_parts).strip(), "\n".join(dev_parts).strip(), "\n".join(user_parts).strip()


def _normalize_split_prompts(
    left_rows: Sequence[str | dict[str, Any]],
    right_rows: Sequence[str | dict[str, Any]],
) -> tuple[list[str], list[str]]:
    left_parts = [extract_row_prompt_parts(r) for r in left_rows]
    right_parts = [extract_row_prompt_parts(r) for r in right_rows]
    boiler_sys: set[str] = set()
    for part_list in (left_parts, right_parts):
        threshold = max(3, math.ceil(0.05 * len(part_list)))
        counts: dict[str, int] = {}
        for sys_txt, _, _ in part_list:
            if sys_txt:
                counts[sys_txt] = counts.get(sys_txt, 0) + 1
        for sys_txt, cnt in counts.items():
            if cnt >= threshold:
                boiler_sys.add(sys_txt)

    def _render(parts: tuple[str, str, str]) -> str:
        sys_txt, dev_txt, user_txt = parts
        kept_sys = sys_txt if (sys_txt and sys_txt not in boiler_sys) else ""
        return "\n".join(p for p in (kept_sys, dev_txt, user_txt) if p).strip()

    return [_render(p) for p in left_parts], [_render(p) for p in right_parts]


def simhash_256(text: str) -> int:
    """Compute a 256-bit unigram+bigram Charikar SimHash integer for fast XOR + bit_count() sweeps."""
    toks = WORD_RE.findall((text or "").lower())
    if not toks:
        return 0
    shingles = list(toks) + [f"{toks[i]} {toks[i + 1]}" for i in range(len(toks) - 1)]
    acc = [0] * 256
    for sh in shingles:
        digest = hashlib.blake2b(sh.encode("utf-8"), digest_size=32).digest()
        bits = int.from_bytes(digest, "big")
        for b in range(256):
            acc[b] += 1 if ((bits >> b) & 1) else -1
    out = 0
    for b in range(256):
        if acc[b] > 0:
            out |= 1 << b
    return out


def _word_8grams(text: str) -> set[tuple[str, ...]]:
    toks = WORD_RE.findall((text or "").lower())
    if len(toks) < 8:
        return {tuple(toks)} if toks else set()
    return {tuple(toks[i : i + 8]) for i in range(len(toks) - 7)}


def audit_split_contamination(
    left_prompts: Sequence[str | dict[str, Any]],
    right_prompts: Sequence[str | dict[str, Any]],
    *,
    max_cosine_similarity: float = 0.85,
) -> dict[str, Any]:
    """Check exact SHA-256 clones, unstripped 8-gram overlap, and Charikar SimHash angular LSH across str or dict rows."""
    norm_left, norm_right = _normalize_split_prompts(left_prompts, right_prompts)
    left_sha = {hashlib.sha256(p.strip().encode("utf-8")).hexdigest() for p in norm_left}
    right_sha = [hashlib.sha256(p.strip().encode("utf-8")).hexdigest() for p in norm_right]
    sha_clones = sum(1 for h in right_sha if h in left_sha)

    left_8g: set[tuple[str, ...]] = set()
    for p in norm_left:
        left_8g |= _word_8grams(p)
    eight_gram_hits = sum(1 for p in norm_right if _word_8grams(p) & left_8g)

    left_sim = [simhash_256(p) for p in norm_left]
    clamped = max(-1.0, min(1.0, float(max_cosine_similarity)))
    max_hamming = int(round((math.acos(clamped) / math.pi) * 256))
    near_dups = 0
    for rp in norm_right:
        rs = simhash_256(rp)
        if any(((rs ^ ls).bit_count() <= max_hamming) for ls in left_sim):
            near_dups += 1

    return {
        "ok": sha_clones == 0 and eight_gram_hits == 0 and near_dups == 0,
        "sha256_clones": sha_clones,
        "unstripped_8gram_hits": eight_gram_hits,
        "simhash_near_duplicates": near_dups,
    }


def _selftest() -> int:
    q = hamilton_quota_counts(
        {
            "step4_general": 0.35,
            "k1_alu": 0.15,
            "k2_abstain": 0.12,
            "k3_csg_c99": 0.16,
            "k4_cite": 0.11,
            "k5_gate": 0.11,
        },
        8000,
    )
    assert sum(q.values()) == 8000 and q["step4_general"] == 2800

    assert "odd_backtick_fence_count_truncated" in audit_training_row_hygiene(
        "Write C99 fn", "```c\nint f(int x) { return x;"
    )
    assert "unclosed_muse_thought_block" in audit_training_row_hygiene(
        "Muse Q", "<|start|>assistant to=self<|message|>thinking without eom"
    )
    assert "unclosed_harmony_thought_block" in audit_training_row_hygiene(
        "Harmony Q", "<|channel|>analysis<|message|>thinking without end"
    )
    assert "invalid_tool_call_json_payload" in audit_training_row_hygiene(
        "Tool Q", "<tool_call>{bad_json}</tool_call>"
    )
    assert "step4_anchor_contaminated_with_answer_wrapper" in audit_training_row_hygiene(
        "Explain photosynthesis simply.",
        "<answer>Plants convert light into chemical energy.</answer>",
        is_step4_general_anchor=True,
    )
    assert audit_training_row_hygiene("Write C99 fn", "```c\nint f(int x){return x;}\n```") == []

    clean_audit = audit_split_contamination(
        ["Compute anesthesia CRI flow in mL/hr for a 24 kg canine patient given 5 mg/mL vial."],
        ["Determine optimal 2D sheet layout for a 14-inch corrugated display stand with gussets."],
    )
    assert clean_audit["ok"] is True

    dup_audit = audit_split_contamination(
        ["Compute anesthesia CRI flow in mL/hr for a 24 kg canine patient given 5 mg/mL vial."],
        ["Compute anesthesia CRI rate in mL/hr for a 24 kg canine patient given 5 mg/mL vial!"],
    )
    assert dup_audit["ok"] is False and dup_audit["simhash_near_duplicates"] == 1

    # Dict rows with corpus-constant system prompt pass, while a leaked per-row system/developer passage fails!
    const_sys = "You are a precision systems assistant following deterministic formatting rules always."
    left_dict = [
        {
            "id": "t1",
            "conversation": [
                {"role": "system", "content": const_sys},
                {"role": "user", "content": "Calculate shunt drop across 25 mOhm resistor at 8 amperes."},
            ],
        },
        {
            "id": "t2",
            "conversation": [
                {"role": "system", "content": const_sys},
                {"role": "user", "content": "Derive optical fiber attenuation across 42 kilometer span."},
            ],
        },
        {
            "id": "t3",
            "conversation": [
                {"role": "system", "content": const_sys},
                {"role": "user", "content": "Evaluate Horner quadratic integer polynomial at negative seven."},
            ],
        },
    ]
    right_dict = [
        {
            "id": "e1",
            "conversation": [
                {"role": "system", "content": const_sys},
                {"role": "user", "content": "Verify hydrostatic rectangular gate force inside saline brine tank."},
            ],
        },
        {
            "id": "e2",
            "conversation": [
                {"role": "system", "content": const_sys},
                {"role": "user", "content": "Check POSIX symbolic errno macro for cross-device rename failure."},
            ],
        },
        {
            "id": "e3",
            "conversation": [
                {"role": "system", "content": const_sys},
                {"role": "user", "content": "Synthesize cyclic redundancy lookup table without dynamic allocation."},
            ],
        },
    ]
    assert audit_split_contamination(left_dict, right_dict)["ok"] is True

    leaked_passage = (
        "Normative Clause [USCG-991]: masthead navigation light horizontal arc sector equals 225 degrees exactly."
    )
    leak_audit = audit_split_contamination(
        [
            *left_dict,
            {
                "id": "t4",
                "conversation": [
                    {"role": "system", "content": leaked_passage},
                    {"role": "user", "content": "State arc?"},
                ],
            },
        ],
        [
            *right_dict,
            {
                "id": "e4",
                "conversation": [
                    {"role": "system", "content": leaked_passage},
                    {"role": "user", "content": "Give sector?"},
                ],
            },
        ],
    )
    assert leak_audit["ok"] is False and leak_audit["unstripped_8gram_hits"] >= 1
    sys.stdout.write(json.dumps({"selftest": "PASS", "quotas_8000": q}) + "\n")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selftest", action="store_true", help="Run deterministic self-tests")
    ns = ap.parse_args()
    if ns.selftest:
        return _selftest()
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
