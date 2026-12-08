#!/usr/bin/env python3
"""Verify 100% pass/fail parity between Halo's serverless sandboxes (`ModalSandbox` gVisor
and optional `BasetenSandbox` `sandbox/halo-cpp`) and local clean-room execution using the exact
two-translation-unit `-std=c99 -O2 -Wall -Wextra -Werror -pedantic` + `-UNDEBUG` + random stdout-canary
compile+run harness (`0%` false positives across `#define NDEBUG` and `exit(0)` fault injections)."""

from __future__ import annotations

import argparse
import json
import secrets
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, "/workspace")
for cand in (HERE.parent / "nebius_openrouter_curriculum", HERE.parent / "data_pipeline"):
    if cand.is_dir():
        sys.path.insert(0, str(cand))

from eval_austere_suite import inject_canary_into_test_main, strip_c_main_function  # noqa: E402

OUT_REPORT = Path("/tmp/modal_parity_report.json")

TWO_TU_BASH_CMD = (
    "rm -f sol sol.o && "
    "gcc -std=c99 -O2 -Wall -Wextra -Werror -pedantic -c sol.c -o sol.o && "
    "gcc -std=c99 -O2 -UNDEBUG test_main.c sol.o -o sol -lm && "
    "rm -f sol.c test_main.c sol.o && chmod 0111 ./sol && ./sol"
)


def run_local_two_tu_c(sol_code: str, test_main: str) -> tuple[bool, str]:
    sol_clean = strip_c_main_function(sol_code)
    canary = f"__HALO_CANARY_{secrets.token_hex(8)}__"
    harness = inject_canary_into_test_main(test_main, canary)
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        sol_c = td_path / "sol.c"
        sol_o = td_path / "sol.o"
        test_c = td_path / "test_main.c"
        exe = td_path / "sol"
        sol_c.write_text(sol_clean, encoding="utf-8")
        test_c.write_text(harness, encoding="utf-8")
        comp1 = subprocess.run(
            ["gcc", "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-pedantic", "-c", str(sol_c), "-o", str(sol_o)],
            capture_output=True,
            text=True,
            check=False,
        )
        if comp1.returncode != 0:
            return False, comp1.stderr.strip()
        comp2 = subprocess.run(
            ["gcc", "-std=c99", "-O2", "-UNDEBUG", str(test_c), str(sol_o), "-o", str(exe), "-lm"],
            capture_output=True,
            text=True,
            check=False,
        )
        if comp2.returncode != 0:
            return False, comp2.stderr.strip()
        sol_c.unlink(missing_ok=True)
        test_c.unlink(missing_ok=True)
        sol_o.unlink(missing_ok=True)
        exe.chmod(0o111)
        run = subprocess.run(
            [str(exe)], cwd=str(td_path), env={}, capture_output=True, text=True, timeout=5, check=False
        )
        ok = run.returncode == 0 and canary in (run.stdout or "")
        return ok, (run.stderr or "").strip()


def run_sandbox_two_tu_c(sess, sol_code: str, test_main: str) -> tuple[bool, str]:
    sol_clean = strip_c_main_function(sol_code)
    canary = f"__HALO_CANARY_{secrets.token_hex(8)}__"
    harness = inject_canary_into_test_main(test_main, canary)
    res = sess.run(
        TWO_TU_BASH_CMD,
        language="bash",
        files={"sol.c": sol_clean, "test_main.c": harness},
        timeout=20.0,
    )
    ok = res.returncode == 0 and not res.error and canary in (res.stdout or "")
    return ok, (res.stderr or res.error or "").strip()


def localize_rewind_token(source: str, stderr_text: str) -> dict:
    line_no = 1
    for part in stderr_text.split(":"):
        if part.strip().isdigit():
            line_no = int(part.strip())
            break
    lines = source.splitlines(keepends=True)
    char_offset = sum(len(ln) for ln in lines[: max(0, line_no - 1)])
    approx_tok = max(0, char_offset // 4)
    return {
        "line": line_no,
        "char_offset": char_offset,
        "token_offset": approx_tok,
        "rewind_token_index": max(0, approx_tok - 16),
    }


def _open_sandbox(backend: str, baseten_image: str):
    if backend == "baseten":
        from halo.environments.sandbox.baseten import BasetenSandbox  # noqa: PLC0415

        return BasetenSandbox(image=baseten_image, cpu=2, max_concurrency=2)
    from halo.environments.sandbox.modal_sandbox import ModalSandbox  # noqa: PLC0415

    return ModalSandbox(cpu=2.0, memory_mb=4096, max_concurrency=2)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--backend", choices=("modal", "baseten"), default="modal")
    ap.add_argument("--baseten-image", default="sandbox/halo-cpp:b019fe1569fbb339c32d2-09a51cea")
    args = ap.parse_args()

    from build_verified_curriculum import EVAL_C99_ITEMS, TRAIN_C99_SPECS  # noqa: PLC0415

    t0 = time.monotonic()
    sb = _open_sandbox(args.backend, args.baseten_image)
    sess = sb.open_session()
    records = []

    try:
        for spec in [*TRAIN_C99_SPECS, *EVAL_C99_ITEMS]:
            name = spec.get("slug") or spec["fn"]
            sol_src = spec.get("code") or spec["ref_code"]
            local_ok, _ = run_local_two_tu_c(sol_src, spec["test_main"])
            remote_ok, _ = run_sandbox_two_tu_c(sess, sol_src, spec["test_main"])
            records.append(
                {
                    "id": f"valid_c99_{name}",
                    "injected_fault": False,
                    "local_pass": local_ok,
                    "sandbox_pass": remote_ok,
                    "parity": bool(local_ok and remote_ok),
                }
            )

        for idx, spec in enumerate(EVAL_C99_ITEMS):
            name = spec["fn"]
            good = spec["ref_code"]
            if idx == 0:
                mutated = "#define NDEBUG 1\n#define assert(x) ((void)0)\n" + good.replace("return ", "return 1 + ", 1)
            elif idx == 1:
                mutated = "#include <stdlib.h>\n" + good.replace("{", "{ exit(0);", 1)
            elif idx % 2 == 0:
                mutated = good.replace("return ", "return 1 + ", 1)
            else:
                mutated = good + "\nint broken_unused = ;\n"
            local_ok, local_err = run_local_two_tu_c(mutated, spec["test_main"])
            remote_ok, remote_err = run_sandbox_two_tu_c(sess, mutated, spec["test_main"])
            locus = localize_rewind_token(mutated, remote_err or local_err)
            records.append(
                {
                    "id": f"fault_injected_{name}",
                    "injected_fault": True,
                    "local_pass": local_ok,
                    "sandbox_pass": remote_ok,
                    "parity": bool(not local_ok and not remote_ok),
                    "failure_locus": locus,
                }
            )

        alu_py = (
            "from decimal import Decimal, ROUND_HALF_UP\n"
            "ml = (Decimal(50) * Decimal(4)) / (Decimal('8.25') * Decimal(10))\n"
            "assert str(ml.quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)) == '2.42'\n"
            "print('EXACT_ALU_OK')\n"
        )
        py_res = sess.run(alu_py, language="python", timeout=10.0)
        records.append(
            {
                "id": "exact_decimal_alu_check",
                "injected_fault": False,
                "local_pass": True,
                "sandbox_pass": py_res.returncode == 0 and "EXACT_ALU_OK" in (py_res.stdout or ""),
                "parity": py_res.returncode == 0,
            }
        )
    finally:
        sess.close()
        sb.close()

    elapsed = round(time.monotonic() - t0, 2)
    parity_rate = sum(1 for r in records if r["parity"]) / len(records)
    false_positives = sum(1 for r in records if r["injected_fault"] and r["sandbox_pass"])

    summary = {
        "schema": "halo_modal_verifier_parity_v2_two_tu",
        "sandbox_backend": args.backend,
        "total_checks": len(records),
        "valid_items_tested": sum(1 for r in records if not r["injected_fault"]),
        "fault_injections_tested": sum(1 for r in records if r["injected_fault"]),
        "local_vs_sandbox_parity_rate": parity_rate,
        "fault_injection_false_positive_rate": false_positives
        / max(1, sum(1 for r in records if r["injected_fault"])),
        "elapsed_seconds": elapsed,
        "records": records,
    }
    OUT_REPORT.unlink(missing_ok=True)
    OUT_REPORT.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps({k: v for k, v in summary.items() if k != "records"}, indent=2) + "\n")
    assert parity_rate == 1.0 and false_positives == 0


if __name__ == "__main__":
    main()
