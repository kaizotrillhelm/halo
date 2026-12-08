#!/usr/bin/env python3
"""Two-stage PEFT LoRA merge and rank-sum block-diagonal adapter composition for Halo ft-inkling.

Implements the exact algebraic identity:
    (alpha / r) * B1 @ A1 + (alpha / r) * B2 @ A2 == (2 * alpha / (2 * r)) * [B1 | B2] @ [A1; A2]
preserving exact base_model_name_or_path provenance without lossy bf16 base-weight rounding.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path


def resolve_latest_checkpoint(out_dir: str | Path) -> Path:
    p = Path(out_dir)
    if (p / "adapter_config.json").is_file() or (p / "config.json").is_file():
        return p
    ckpts = [c for c in p.glob("checkpoint-*") if c.is_dir() and c.name.split("-")[-1].isdigit()]
    if ckpts:
        return max(ckpts, key=lambda c: int(c.name.split("-")[-1]))
    return p


def rewrite_stage2_yaml_base(stage2_yaml_text: str, merged_s1_dir: str) -> str:
    out_lines: list[str] = []
    for ln in stage2_yaml_text.splitlines():
        stripped = ln.strip()
        if stripped.startswith("model_name_or_path:"):
            out_lines.append(f"model_name_or_path: {merged_s1_dir}")
        elif stripped.startswith("model_revision:"):
            continue
        else:
            out_lines.append(ln)
    return "\n".join(out_lines) + "\n"


def prepare_stage2(
    base_model: str,
    stage1_dir: Path,
    stage2_recipe: Path,
    merged_model_dir: Path,
    out_recipe: Path,
) -> None:
    import torch  # noqa: PLC0415
    from peft import PeftModel  # noqa: PLC0415
    from transformers import (  # noqa: PLC0415
        AutoConfig,
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
        AutoProcessor,
        AutoTokenizer,
    )

    s1_ckpt = resolve_latest_checkpoint(stage1_dir)
    cfg = AutoConfig.from_pretrained(base_model, trust_remote_code=True)
    archs = getattr(cfg, "architectures", None) or []
    is_vlm = any(
        "ForConditionalGeneration" in a or "ImageTextToText" in a or "Inkling2ForConditionalGeneration" in a
        for a in archs
    ) or hasattr(cfg, "vision_config")
    loader = AutoModelForImageTextToText if is_vlm else AutoModelForCausalLM
    base = loader.from_pretrained(base_model, torch_dtype=torch.bfloat16, trust_remote_code=True)
    peft_model = PeftModel.from_pretrained(base, str(s1_ckpt))
    merged = peft_model.merge_and_unload()
    if merged_model_dir.exists():
        shutil.rmtree(merged_model_dir)
    merged_model_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(merged_model_dir), safe_serialization=True)
    tok = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    tok.save_pretrained(str(merged_model_dir))
    try:
        proc = AutoProcessor.from_pretrained(base_model, trust_remote_code=True)
        proc.save_pretrained(str(merged_model_dir))
    except Exception:
        pass
    out_recipe.parent.mkdir(parents=True, exist_ok=True)
    out_recipe.write_text(
        rewrite_stage2_yaml_base(stage2_recipe.read_text(encoding="utf-8"), str(merged_model_dir)),
        encoding="utf-8",
    )


def compose_two_stage_lora(s1_dir: Path, s2_dir: Path, out_dir: Path) -> None:
    import torch  # noqa: PLC0415
    from safetensors.torch import load_file, save_file  # noqa: PLC0415

    s1_ckpt = resolve_latest_checkpoint(s1_dir)
    s2_ckpt = resolve_latest_checkpoint(s2_dir)
    s1_cfg_p = s1_ckpt / "adapter_config.json"
    s2_cfg_p = s2_ckpt / "adapter_config.json"
    s1_wt_p = s1_ckpt / "adapter_model.safetensors"
    s2_wt_p = s2_ckpt / "adapter_model.safetensors"
    if not (s1_cfg_p.is_file() and s2_cfg_p.is_file() and s1_wt_p.is_file() and s2_wt_p.is_file()):
        raise FileNotFoundError(f"Missing adapter_config.json or adapter_model.safetensors in {s1_ckpt} or {s2_ckpt}")

    cfg = json.loads(s1_cfg_p.read_text(encoding="utf-8"))
    cfg2 = json.loads(s2_cfg_p.read_text(encoding="utf-8"))
    if cfg.get("r") != cfg2.get("r") or cfg.get("lora_alpha") != cfg2.get("lora_alpha"):
        raise ValueError(
            f"Mismatched Stage-1/Stage-2 rank or alpha: {cfg.get('r')}/{cfg.get('lora_alpha')} vs {cfg2.get('r')}/{cfg2.get('lora_alpha')}"
        )

    t1 = load_file(str(s1_wt_p))
    t2 = load_file(str(s2_wt_p))
    if set(t1.keys()) != set(t2.keys()):
        raise ValueError("Stage-1 and Stage-2 adapter tensor key sets do not match")

    combined: dict[str, torch.Tensor] = {}
    for k, v1 in t1.items():
        v2 = t2[k]
        if v1.shape != v2.shape:
            raise ValueError(f"Shape mismatch on {k}: {v1.shape} vs {v2.shape}")
        if v1.ndim == 2 and "lora_A" in k:
            combined[k] = torch.cat([v1, v2], dim=0).contiguous()
        elif v1.ndim == 2 and "lora_B" in k:
            combined[k] = torch.cat([v1, v2], dim=1).contiguous()
        elif v1.ndim == 3 and "_lora_A" in k:
            combined[k] = torch.cat([v1, v2], dim=2).contiguous()
        elif v1.ndim == 3 and "_lora_B" in k:
            combined[k] = torch.cat([v1, v2], dim=1).contiguous()
        else:
            raise ValueError(f"Unsupported LoRA tensor layout for {k}: shape={tuple(v1.shape)}")

    if out_dir.exists():
        shutil.rmtree(out_dir)
    shutil.copytree(
        s1_ckpt,
        out_dir,
        ignore=shutil.ignore_patterns("scheduler.pt", "optimizer.pt", "rng_state*.pth"),
    )
    cfg["r"] = int(cfg["r"]) * 2
    cfg["lora_alpha"] = int(cfg["lora_alpha"]) * 2
    if isinstance(cfg.get("expert_lora"), dict):
        cfg["expert_lora"]["r"] = int(cfg["expert_lora"]["r"]) * 2
        cfg["expert_lora"]["lora_alpha"] = int(cfg["expert_lora"]["lora_alpha"]) * 2
    (out_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    save_file(combined, str(out_dir / "adapter_model.safetensors"))


def _selftest() -> None:
    import torch  # noqa: PLC0415
    from safetensors.torch import load_file, save_file  # noqa: PLC0415

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        s1 = td_p / "s1"
        s2 = td_p / "s2"
        out = td_p / "out"
        s1.mkdir()
        s2.mkdir()
        base_cfg = {"base_model_name_or_path": "thinkingmachines/Inkling-2-Mini", "r": 32, "lora_alpha": 64}
        (s1 / "adapter_config.json").write_text(json.dumps(base_cfg), encoding="utf-8")
        (s2 / "adapter_config.json").write_text(json.dumps(base_cfg), encoding="utf-8")
        a1 = torch.randn(32, 64)
        b1 = torch.randn(48, 32)
        a2 = torch.randn(32, 64)
        b2 = torch.randn(48, 32)
        save_file({"base.lora_A.weight": a1, "base.lora_B.weight": b1}, str(s1 / "adapter_model.safetensors"))
        save_file({"base.lora_A.weight": a2, "base.lora_B.weight": b2}, str(s2 / "adapter_model.safetensors"))
        compose_two_stage_lora(s1, s2, out)
        out_cfg = json.loads((out / "adapter_config.json").read_text(encoding="utf-8"))
        assert out_cfg["r"] == 64 and out_cfg["lora_alpha"] == 128
        out_t = load_file(str(out / "adapter_model.safetensors"))
        lhs = (64.0 / 32.0) * (b1 @ a1) + (64.0 / 32.0) * (b2 @ a2)
        rhs = (128.0 / 64.0) * (out_t["base.lora_B.weight"] @ out_t["base.lora_A.weight"])
        assert torch.allclose(lhs, rhs, atol=1e-5, rtol=1e-5)
    sys.stdout.write('{"selftest": "PASS", "composed_rank": 64, "composed_alpha": 128}\n')


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selftest", action="store_true", help="Run algebraic rank-sum composition self-test")
    sub = ap.add_subparsers(dest="cmd")

    p_prep = sub.add_parser("prepare-stage2", help="Merge Stage-1 adapter and emit Stage-2 recipe YAML")
    p_prep.add_argument("--base-model", required=True)
    p_prep.add_argument("--stage1-dir", type=Path, required=True)
    p_prep.add_argument("--stage2-recipe", type=Path, required=True)
    p_prep.add_argument("--merged-model-dir", type=Path, required=True)
    p_prep.add_argument("--out-recipe", type=Path, required=True)

    p_comp = sub.add_parser("compose", help="Compose Stage-1 and Stage-2 LoRA adapters into rank-2r adapter")
    p_comp.add_argument("--stage1-dir", type=Path, required=True)
    p_comp.add_argument("--stage2-dir", type=Path, required=True)
    p_comp.add_argument("--out-dir", type=Path, required=True)

    args = ap.parse_args()
    if args.selftest:
        _selftest()
        return
    if args.cmd == "prepare-stage2":
        prepare_stage2(args.base_model, args.stage1_dir, args.stage2_recipe, args.merged_model_dir, args.out_recipe)
    elif args.cmd == "compose":
        compose_two_stage_lora(args.stage1_dir, args.stage2_dir, args.out_dir)
    else:
        ap.error("Specify --selftest, prepare-stage2, or compose")


if __name__ == "__main__":
    main()
