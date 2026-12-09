#!/usr/bin/env python3
"""Weighted Block-Rank LoRA Soup, Lossless 2-Stage Reweighter, and Exact FP64 Thin QR-SVD Compressor.

Implements Weapon #3.2, Weapon #8.2, Weapon #14.1, Pitfall #3, and Pitfall #26:
  1. Heterogeneous-Rank & Heterogeneous-Alpha Weighted LoRA Soup (`compose`):
       Supports arbitrary `(r_1, alpha_1)` and `(r_2, alpha_2)` (e.g. `32 + 16 = 48`, `32 + 32 = 64`,
       or `64 + 16 = 80`), stage weights `--tau-sft` (default 0.85) and `--tau-grpo` (default 0.65),
       and top-50% decoder-layer output-projection (`o_proj`, `down_proj`, `out_proj`) damping
       `--late-out-scale`:
           r_cat = r_1 + r_2,  alpha_cat = r_cat
           w_1 = tau_sft * gamma_late * (alpha_1 / r_1) / (alpha_cat / r_cat)
           w_2 = tau_grpo * gamma_late * (alpha_2 / r_2) / (alpha_cat / r_cat)
           B_soup = [w_1 * B_1 | w_2 * B_2],   A_soup = [A_1; A_2]
  2. Lossless Post-Hoc 2-Stage Reweighter (`reweight-composed`):
       Re-weights Stage-1 (`[:s1_rank]`) and Stage-2 (`[s1_rank:]`) blocks of an already-concatenated
       adapter + late-layer output projections + canonical `base_model_name_or_path` at `$0`.
  3. Exact FP64 Thin QR-SVD Power-of-Two Rank Compression (`--target-rank <pow2>`):
       Compresses `r_cat > 64` (or pads `r_cat = 48 -> 64`) to Punica-native power-of-two `r = 64`
       in ~0.08 s at Eckart-Young optimal Frobenius fidelity while keeping `alpha_pattern: {}` and
       `rank_pattern: {}` 100% clean for `vLLM --enable-lora` and `adapter_sync.py`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

LAYER_IDX_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")
MODAL_MODELS_RE = re.compile(r"models--([^/]+?)--([^/]+?)(?:/|$)")
OUT_PROJ_NAMES: frozenset[str] = frozenset({"o_proj", "down_proj", "out_proj"})
VISION_KEY_MARKERS: tuple[str, ...] = (
    "vision_tower",
    "vision_model",
    "visual.",
    "multi_modal_projector",
    "mm_projector",
    "img_projector",
)


def resolve_latest_checkpoint(out_dir: str | Path) -> Path:
    p = Path(out_dir)
    if (p / "adapter_config.json").is_file() or (p / "config.json").is_file():
        return p
    ckpts = [c for c in p.glob("checkpoint-*") if c.is_dir() and c.name.split("-")[-1].isdigit()]
    if ckpts:
        return max(ckpts, key=lambda c: int(c.name.split("-")[-1]))
    return p


def normalize_canonical_base_model(raw_base: str | None, override: str | None = None) -> str | None:
    if override and override.strip():
        return override.strip()
    if not raw_base:
        return raw_base
    cand = str(raw_base).strip()
    m = MODAL_MODELS_RE.search(cand)
    if m:
        return f"{m.group(1)}/{m.group(2)}"
    return cand


def is_vision_tower_key(key: str) -> bool:
    low = key.lower()
    return any(m in low for m in VISION_KEY_MARKERS)


def extract_layer_index(key: str) -> int | None:
    m = LAYER_IDX_RE.search(key)
    return int(m.group(1)) if m else None


def is_lora_a_key(key: str) -> bool:
    return ".lora_A." in key or key.endswith((".lora_A", "._lora_A"))


def is_lora_b_key(key: str) -> bool:
    return ".lora_B." in key or key.endswith((".lora_B", "._lora_B"))


def paired_lora_b_key(a_key: str) -> str:
    if ".lora_A." in a_key:
        return a_key.replace(".lora_A.", ".lora_B.")
    if a_key.endswith("._lora_A"):
        return a_key[: -len("._lora_A")] + "._lora_B"
    if a_key.endswith(".lora_A"):
        return a_key[: -len(".lora_A")] + ".lora_B"
    raise ValueError(f"Unrecognized LoRA A key spelling: {a_key!r}")


def is_output_projection_key(key: str) -> bool:
    clean = (
        key.replace("._lora_A", "")
        .replace("._lora_B", "")
        .removesuffix(".lora_A")
        .removesuffix(".lora_B")
    )
    parts = clean.split(".")
    return any(p in OUT_PROJ_NAMES for p in parts)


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
    base = loader.from_pretrained(base_model, dtype=torch.bfloat16, trust_remote_code=True)
    peft_model = PeftModel.from_pretrained(base, str(s1_ckpt))
    merged = peft_model.merge_and_unload()
    if merged_model_dir.exists():
        shutil.rmtree(merged_model_dir)
    merged_model_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(merged_model_dir), safe_serialization=True)
    tok = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    tok.save_pretrained(str(merged_model_dir))
    if is_vlm:
        proc = AutoProcessor.from_pretrained(base_model, trust_remote_code=True)
        proc.save_pretrained(str(merged_model_dir))
    base_dir = Path(base_model)
    if base_dir.is_dir():
        for aux_name in ("chat_template.jinja", "processor_config.json", "preprocessor_config.json", "generation_config.json"):
            src_aux = base_dir / aux_name
            if src_aux.is_file():
                shutil.copy2(src_aux, merged_model_dir / aux_name)
    out_recipe.parent.mkdir(parents=True, exist_ok=True)
    out_recipe.write_text(
        rewrite_stage2_yaml_base(stage2_recipe.read_text(encoding="utf-8"), str(merged_model_dir)),
        encoding="utf-8",
    )


def qr_svd_compress_ab_pair(
    a_tensor: Any,
    b_tensor: Any,
    target_rank: int,
    input_scale: float = 1.0,
) -> tuple[Any, Any, float]:
    """Exact FP64 Thin QR-SVD compression/padding to Punica power-of-two `target_rank` (`alpha_out = target_rank`)."""
    import torch  # noqa: PLC0415

    if target_rank <= 0 or (target_rank & (target_rank - 1)) != 0:
        raise ValueError(f"target_rank must be a positive power of two (8, 16, 32, 64, 128), got {target_rank}")

    orig_a_dtype = a_tensor.dtype
    orig_b_dtype = b_tensor.dtype

    if a_tensor.ndim == 2 and b_tensor.ndim == 2:
        import numpy as np  # noqa: PLC0415

        a64 = a_tensor.detach().to(dtype=torch.float64, device="cpu").numpy()
        b64 = b_tensor.detach().to(dtype=torch.float64, device="cpu").numpy() * float(input_scale)
        d_out, r_cat = b64.shape
        r_a, d_in = a64.shape
        if r_cat != r_a:
            raise ValueError(f"Mismatched rank between B {tuple(b64.shape)} and A {tuple(a64.shape)}")

        qb, rb = np.linalg.qr(b64, mode="reduced")
        qa, ra = np.linalg.qr(a64.T, mode="reduced")
        core = rb @ ra.T
        u_core, s_vals, vh_core = np.linalg.svd(core, full_matrices=False)

        total_energy = float(np.sum(s_vals * s_vals))
        keep = min(target_rank, int(s_vals.shape[0]))
        kept_energy = float(np.sum(s_vals[:keep] * s_vals[:keep]))
        energy_ratio = 1.0 if total_energy <= 1e-30 else min(1.0, kept_energy / total_energy)

        sqrt_s = np.sqrt(np.clip(s_vals[:keep], a_min=0.0, a_max=None))
        b_keep = (qb @ u_core[:, :keep]) * sqrt_s[None, :]
        a_keep = (vh_core[:keep, :] * sqrt_s[:, None]) @ qa.T

        if keep < target_rank:
            pad_r = target_rank - keep
            b_final = np.concatenate([b_keep, np.zeros((d_out, pad_r), dtype=np.float64)], axis=1)
            a_final = np.concatenate([a_keep, np.zeros((pad_r, d_in), dtype=np.float64)], axis=0)
        else:
            b_final = b_keep
            a_final = a_keep

        return (
            torch.from_numpy(a_final).to(dtype=orig_a_dtype).contiguous(),
            torch.from_numpy(b_final).to(dtype=orig_b_dtype).contiguous(),
            energy_ratio,
        )

    if a_tensor.ndim == 3 and b_tensor.ndim == 3:
        # Halo 3D expert LoRA: `_lora_A` [E, d_in, r], `_lora_B` [E, r, d_out]
        num_e = a_tensor.shape[0]
        a_slices = []
        b_slices = []
        energies = []
        for e_idx in range(num_e):
            ae_out, be_out, er = qr_svd_compress_ab_pair(
                a_tensor[e_idx].T,
                b_tensor[e_idx].T,
                target_rank=target_rank,
                input_scale=input_scale,
            )
            a_slices.append(ae_out.T)
            b_slices.append(be_out.T)
            energies.append(er)
        return (
            torch.stack(a_slices, dim=0).to(dtype=orig_a_dtype).contiguous(),
            torch.stack(b_slices, dim=0).to(dtype=orig_b_dtype).contiguous(),
            sum(energies) / max(1, len(energies)),
        )

    raise ValueError(f"Unsupported AB pair shapes: A={tuple(a_tensor.shape)}, B={tuple(b_tensor.shape)}")


def _compress_tensor_dict_qr_svd(
    tensors: dict[str, Any],
    r_in: int,
    alpha_in: float,
    target_rank: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    t0 = time.monotonic()
    input_scale = float(alpha_in) / float(r_in)
    compressed: dict[str, Any] = {}
    energies: list[float] = []
    a_keys = [k for k in tensors if is_lora_a_key(k)]
    for a_key in a_keys:
        b_key = paired_lora_b_key(a_key)
        if b_key not in tensors:
            raise KeyError(f"Missing paired B tensor {b_key!r} for {a_key!r}")
        a_new, b_new, er = qr_svd_compress_ab_pair(
            tensors[a_key],
            tensors[b_key],
            target_rank=target_rank,
            input_scale=input_scale,
        )
        compressed[a_key] = a_new
        compressed[b_key] = b_new
        energies.append(er)
    stats = {
        "r_in": int(r_in),
        "alpha_in": float(alpha_in),
        "target_rank": int(target_rank),
        "compressed_pairs": len(energies),
        "min_frobenius_energy_retained": round(min(energies, default=1.0), 6),
        "mean_frobenius_energy_retained": round(sum(energies) / max(1, len(energies)), 6),
        "qr_svd_seconds": round(time.monotonic() - t0, 4),
    }
    return compressed, stats


def compose_two_stage_lora(
    s1_dir: Path,
    s2_dir: Path,
    out_dir: Path,
    *,
    tau_sft: float = 1.0,
    tau_grpo: float = 1.0,
    late_out_scale: float = 1.0,
    canonical_base_model: str | None = None,
    target_rank: int | None = None,
    auto_compress_above_64: bool = True,
) -> dict[str, Any]:
    """Compose heterogeneous-rank Stage-1 & Stage-2 LoRA adapters with FP32 weighting and optional QR-SVD."""
    import torch  # noqa: PLC0415
    from safetensors.torch import load_file, save_file  # noqa: PLC0415

    t0 = time.monotonic()
    s1_ckpt = resolve_latest_checkpoint(s1_dir)
    s2_ckpt = resolve_latest_checkpoint(s2_dir)
    s1_cfg_p = s1_ckpt / "adapter_config.json"
    s2_cfg_p = s2_ckpt / "adapter_config.json"
    s1_wt_p = s1_ckpt / "adapter_model.safetensors"
    s2_wt_p = s2_ckpt / "adapter_model.safetensors"
    if not (s1_cfg_p.is_file() and s2_cfg_p.is_file() and s1_wt_p.is_file() and s2_wt_p.is_file()):
        raise FileNotFoundError(f"Missing adapter_config.json or adapter_model.safetensors in {s1_ckpt} or {s2_ckpt}")

    cfg1 = json.loads(s1_cfg_p.read_text(encoding="utf-8"))
    cfg2 = json.loads(s2_cfg_p.read_text(encoding="utf-8"))
    r1 = int(cfg1["r"])
    r2 = int(cfg2["r"])
    alpha1 = float(cfg1.get("lora_alpha", r1))
    alpha2 = float(cfg2.get("lora_alpha", r2))
    r_out = r1 + r2
    alpha_out = r_out  # alpha_out / r_out == 1.0

    raw_t1 = load_file(str(s1_wt_p))
    raw_t2 = load_file(str(s2_wt_p))
    t1 = {k: v for k, v in raw_t1.items() if not is_vision_tower_key(k)}
    t2 = {k: v for k, v in raw_t2.items() if not is_vision_tower_key(k)}
    dropped_vision = (len(raw_t1) - len(t1)) + (len(raw_t2) - len(t2))
    if set(t1.keys()) != set(t2.keys()):
        only1 = sorted(set(t1.keys()) - set(t2.keys()))[:5]
        only2 = sorted(set(t2.keys()) - set(t1.keys()))[:5]
        raise ValueError(f"Stage-1 and Stage-2 adapter tensor key sets do not match: only_s1={only1}, only_s2={only2}")

    layer_indices = [idx for k in t1 if (idx := extract_layer_index(k)) is not None]
    num_layers = (max(layer_indices) + 1) if layer_indices else 0
    late_start = num_layers // 2

    base_w1 = float(tau_sft) * (alpha1 / float(r1)) / (float(alpha_out) / float(r_out))
    base_w2 = float(tau_grpo) * (alpha2 / float(r2)) / (float(alpha_out) / float(r_out))

    combined: dict[str, torch.Tensor] = {}
    late_damped_count = 0
    for k, v1 in t1.items():
        v2 = t2[k]
        orig_dtype = v1.dtype
        l_idx = extract_layer_index(k)
        is_late_out = (
            (l_idx is not None)
            and (l_idx >= late_start)
            and is_output_projection_key(k)
            and abs(float(late_out_scale) - 1.0) > 1e-12
        )
        gamma = float(late_out_scale) if is_late_out else 1.0

        if v1.ndim == 2 and "lora_A" in k:
            if v1.shape[0] != r1 or v2.shape[0] != r2 or v1.shape[1] != v2.shape[1]:
                raise ValueError(f"Incompatible 2D lora_A shapes on {k}: {tuple(v1.shape)} vs {tuple(v2.shape)}")
            combined[k] = torch.cat([v1.to(torch.float32), v2.to(torch.float32)], dim=0).to(orig_dtype).contiguous()
        elif v1.ndim == 2 and "lora_B" in k:
            if v1.shape[1] != r1 or v2.shape[1] != r2 or v1.shape[0] != v2.shape[0]:
                raise ValueError(f"Incompatible 2D lora_B shapes on {k}: {tuple(v1.shape)} vs {tuple(v2.shape)}")
            if is_late_out:
                late_damped_count += 1
            b1_s = v1.to(torch.float32) * (base_w1 * gamma)
            b2_s = v2.to(torch.float32) * (base_w2 * gamma)
            combined[k] = torch.cat([b1_s, b2_s], dim=1).to(orig_dtype).contiguous()
        elif v1.ndim == 3 and is_lora_a_key(k):
            # Halo 3D expert `*.experts.<attr>.lora_A` or `_lora_A`: `[E, d_in, r]`
            if v1.shape[:2] != v2.shape[:2]:
                raise ValueError(f"Incompatible 3D expert lora_A shapes on {k}: {tuple(v1.shape)} vs {tuple(v2.shape)}")
            combined[k] = torch.cat([v1.to(torch.float32), v2.to(torch.float32)], dim=2).to(orig_dtype).contiguous()
        elif v1.ndim == 3 and is_lora_b_key(k):
            # Halo 3D expert `*.experts.<attr>.lora_B` or `_lora_B`: `[E, r, d_out]`
            if v1.shape[0] != v2.shape[0] or v1.shape[2] != v2.shape[2]:
                raise ValueError(f"Incompatible 3D expert lora_B shapes on {k}: {tuple(v1.shape)} vs {tuple(v2.shape)}")
            if is_late_out:
                late_damped_count += 1
            b1_s = v1.to(torch.float32) * (base_w1 * gamma)
            b2_s = v2.to(torch.float32) * (base_w2 * gamma)
            combined[k] = torch.cat([b1_s, b2_s], dim=1).to(orig_dtype).contiguous()
        else:
            raise ValueError(f"Unsupported LoRA tensor layout for {k}: shape={tuple(v1.shape)}")

    eff_target_rank = target_rank
    if eff_target_rank is None and auto_compress_above_64 and r_out > 64:
        eff_target_rank = 64

    qr_svd_stats: dict[str, Any] | None = None
    if eff_target_rank is not None:
        combined, qr_svd_stats = _compress_tensor_dict_qr_svd(
            combined,
            r_in=r_out,
            alpha_in=float(alpha_out),
            target_rank=eff_target_rank,
        )
        r_final = int(eff_target_rank)
        alpha_final = int(eff_target_rank)
    else:
        r_final = r_out
        alpha_final = alpha_out

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(
        s1_ckpt,
        out_dir,
        symlinks=False,
        ignore=shutil.ignore_patterns("scheduler.pt", "optimizer.pt", "rng_state*.pth"),
    )

    out_cfg = dict(cfg1)
    out_cfg["base_model_name_or_path"] = normalize_canonical_base_model(
        out_cfg.get("base_model_name_or_path"),
        override=canonical_base_model,
    )
    out_cfg["r"] = r_final
    out_cfg["lora_alpha"] = alpha_final
    out_cfg["alpha_pattern"] = {}
    out_cfg["rank_pattern"] = {}
    out_cfg["inference_mode"] = True
    for ep_cfg_key in ("ep_expert_lora", "expert_lora"):
        if isinstance(out_cfg.get(ep_cfg_key), dict):
            out_cfg[ep_cfg_key]["r"] = r_final
            out_cfg[ep_cfg_key]["lora_alpha"] = alpha_final

    (out_dir / "adapter_config.json").write_text(json.dumps(out_cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp_wt = out_dir / "adapter_model.safetensors.compose_tmp"
    save_file(combined, str(tmp_wt))
    os.replace(tmp_wt, out_dir / "adapter_model.safetensors")

    prov = {
        "mode": "compose",
        "out_dir": str(out_dir),
        "canonical_base_model": out_cfg["base_model_name_or_path"],
        "s1_rank": r1,
        "s1_alpha": alpha1,
        "s2_rank": r2,
        "s2_alpha": alpha2,
        "concatenated_rank": r_out,
        "final_rank": r_final,
        "final_alpha": alpha_final,
        "tau_sft": round(float(tau_sft), 6),
        "tau_grpo": round(float(tau_grpo), 6),
        "late_out_scale": round(float(late_out_scale), 6),
        "late_damped_b_tensors": late_damped_count,
        "dropped_vision_tower_keys": dropped_vision,
        "alpha_pattern_empty": out_cfg["alpha_pattern"] == {},
        "rank_pattern_empty": out_cfg["rank_pattern"] == {},
        "qr_svd_compression": qr_svd_stats,
        "elapsed_seconds": round(time.monotonic() - t0, 4),
    }
    (out_dir / "lora_soup_provenance.json").write_text(json.dumps(prov, indent=2) + "\n", encoding="utf-8")
    return prov


def reweight_composed_lora(
    input_dir: Path,
    output_dir: Path,
    *,
    s1_rank: int = 32,
    tau_sft: float = 0.85,
    tau_grpo: float = 0.65,
    late_out_scale: float = 1.0,
    canonical_base_model: str | None = None,
    target_rank: int | None = None,
    allow_config_only: bool = False,
) -> dict[str, Any]:
    """Losslessly re-weight Stage-1 (`[:s1_rank]`) and Stage-2 (`[s1_rank:]`) blocks of a composed adapter at $0."""
    import torch  # noqa: PLC0415
    from safetensors.torch import load_file, save_file  # noqa: PLC0415

    t0 = time.monotonic()
    src_ckpt = resolve_latest_checkpoint(input_dir)
    cfg_p = src_ckpt / "adapter_config.json"
    if not cfg_p.is_file():
        raise FileNotFoundError(f"Missing adapter_config.json in {src_ckpt}")

    cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    r_in = int(cfg["r"])
    alpha_in = float(cfg.get("lora_alpha", r_in))
    if not (0 < s1_rank < r_in):
        raise ValueError(f"s1_rank ({s1_rank}) must satisfy 0 < s1_rank < adapter r ({r_in})")
    s2_rank = r_in - s1_rank

    if output_dir.resolve() != src_ckpt.resolve():
        if output_dir.exists():
            shutil.rmtree(output_dir)
        output_dir.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(
            src_ckpt,
            output_dir,
            symlinks=False,
            ignore=shutil.ignore_patterns("scheduler.pt", "optimizer.pt", "rng_state*.pth"),
        )

    wt_p = output_dir / "adapter_model.safetensors"
    has_weights = wt_p.is_file()
    if not has_weights and not allow_config_only:
        raise FileNotFoundError(
            f"Missing {wt_p}; pass --allow-config-only to sanitize metadata-only cached snapshots"
        )

    dropped_vision = 0
    reweighted_b_count = 0
    late_damped_count = 0
    qr_svd_stats: dict[str, Any] | None = None
    r_final = r_in
    alpha_final: int | float = r_in

    if has_weights:
        raw_tensors = load_file(str(wt_p))
        tensors: dict[str, torch.Tensor] = {}
        for k, v in raw_tensors.items():
            if is_vision_tower_key(k):
                dropped_vision += 1
                continue
            tensors[k] = v

        layer_indices = [idx for k in tensors if (idx := extract_layer_index(k)) is not None]
        num_layers = (max(layer_indices) + 1) if layer_indices else 0
        late_start = num_layers // 2

        # Output scale before optional QR-SVD is alpha_out / r_out == 1.0 (`alpha_out = r_in`)
        in_scale = alpha_in / float(r_in)
        w1 = float(tau_sft) * in_scale
        w2 = float(tau_grpo) * in_scale

        out_tensors: dict[str, torch.Tensor] = {}
        for k, v in tensors.items():
            orig_dtype = v.dtype
            l_idx = extract_layer_index(k)
            is_late_out = (
                (l_idx is not None)
                and (l_idx >= late_start)
                and is_output_projection_key(k)
                and abs(float(late_out_scale) - 1.0) > 1e-12
            )
            gamma = float(late_out_scale) if is_late_out else 1.0

            if v.ndim == 2 and "lora_B" in k:
                if v.shape[1] != r_in:
                    raise ValueError(f"Expected rank {r_in} on {k}, got {tuple(v.shape)}")
                if is_late_out:
                    late_damped_count += 1
                vf = v.to(torch.float32)
                b_new = torch.cat([vf[:, :s1_rank] * (w1 * gamma), vf[:, s1_rank:] * (w2 * gamma)], dim=1)
                out_tensors[k] = b_new.to(orig_dtype).contiguous()
                reweighted_b_count += 1
            elif v.ndim == 3 and is_lora_b_key(k):
                if v.shape[1] != r_in:
                    raise ValueError(f"Expected rank {r_in} on 3D {k}, got {tuple(v.shape)}")
                if is_late_out:
                    late_damped_count += 1
                vf = v.to(torch.float32)
                b_new = torch.cat([vf[:, :s1_rank, :] * (w1 * gamma), vf[:, s1_rank:, :] * (w2 * gamma)], dim=1)
                out_tensors[k] = b_new.to(orig_dtype).contiguous()
                reweighted_b_count += 1
            elif is_lora_a_key(k):
                out_tensors[k] = v.contiguous()
            else:
                raise ValueError(f"Unexpected LoRA key {k!r} with shape {tuple(v.shape)}")

        if target_rank is not None:
            out_tensors, qr_svd_stats = _compress_tensor_dict_qr_svd(
                out_tensors,
                r_in=r_in,
                alpha_in=float(r_in),
                target_rank=target_rank,
            )
            r_final = int(target_rank)
            alpha_final = int(target_rank)

        tmp_wt = output_dir / "adapter_model.safetensors.reweight_tmp"
        save_file(out_tensors, str(tmp_wt))
        os.replace(tmp_wt, wt_p)
    else:
        r_final = int(target_rank) if target_rank is not None else r_in
        alpha_final = r_final

    raw_base = cfg.get("base_model_name_or_path")
    cured_base = normalize_canonical_base_model(raw_base, override=canonical_base_model)
    cfg["base_model_name_or_path"] = cured_base
    cfg["r"] = r_final
    cfg["lora_alpha"] = alpha_final
    cfg["alpha_pattern"] = {}
    cfg["rank_pattern"] = {}
    cfg["inference_mode"] = True
    for ep_cfg_key in ("ep_expert_lora", "expert_lora"):
        if isinstance(cfg.get(ep_cfg_key), dict):
            cfg[ep_cfg_key]["r"] = r_final
            cfg[ep_cfg_key]["lora_alpha"] = alpha_final

    (output_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    prov = {
        "mode": "reweight-composed",
        "input_dir": str(src_ckpt),
        "output_dir": str(output_dir),
        "weights_present": has_weights,
        "canonical_base_model": cured_base,
        "raw_base_model_was_cured": raw_base != cured_base,
        "input_rank": r_in,
        "input_alpha": alpha_in,
        "s1_rank": s1_rank,
        "s2_rank": s2_rank,
        "final_rank": r_final,
        "final_alpha": alpha_final,
        "tau_sft": round(float(tau_sft), 6),
        "tau_grpo": round(float(tau_grpo), 6),
        "late_out_scale": round(float(late_out_scale), 6),
        "reweighted_b_tensors": reweighted_b_count,
        "late_damped_b_tensors": late_damped_count,
        "dropped_vision_tower_keys": dropped_vision,
        "alpha_pattern_empty": cfg["alpha_pattern"] == {},
        "rank_pattern_empty": cfg["rank_pattern"] == {},
        "qr_svd_compression": qr_svd_stats,
        "elapsed_seconds": round(time.monotonic() - t0, 4),
    }
    (output_dir / "lora_soup_provenance.json").write_text(json.dumps(prov, indent=2) + "\n", encoding="utf-8")
    return prov


def _selftest() -> None:
    import torch  # noqa: PLC0415
    from safetensors.torch import load_file, save_file  # noqa: PLC0415

    torch.manual_seed(20261209)
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        w_base = torch.randn(48, 64, dtype=torch.float32)

        # 1. Heterogeneous rank & alpha composition: r1=32 (alpha1=64) + r2=16 (alpha2=32) -> r_out=48
        s1 = td_p / "s1_r32"
        s2 = td_p / "s2_r16"
        out_het = td_p / "out_het_r48"
        s1.mkdir()
        s2.mkdir()
        (s1 / "adapter_config.json").write_text(
            json.dumps(
                {
                    "base_model_name_or_path": "/__modal/volumes/vo-abc/hf/hub/models--google--gemma-4-26B-A4B-it/snapshots/4d7ae4",
                    "r": 32,
                    "lora_alpha": 64,
                }
            ),
            encoding="utf-8",
        )
        (s2 / "adapter_config.json").write_text(
            json.dumps({"base_model_name_or_path": "google/gemma-4-26B-A4B-it", "r": 16, "lora_alpha": 32}),
            encoding="utf-8",
        )
        a1_l0 = 0.05 * torch.randn(32, 64, dtype=torch.float32)
        b1_l0 = 0.05 * torch.randn(48, 32, dtype=torch.float32)
        a2_l0 = 0.05 * torch.randn(16, 64, dtype=torch.float32)
        b2_l0 = 0.05 * torch.randn(48, 16, dtype=torch.float32)

        a1_l3 = 0.05 * torch.randn(32, 64, dtype=torch.float32)
        b1_l3 = 0.05 * torch.randn(48, 32, dtype=torch.float32)
        a2_l3 = 0.05 * torch.randn(16, 64, dtype=torch.float32)
        b2_l3 = 0.05 * torch.randn(48, 16, dtype=torch.float32)

        k_l0_a = "base_model.model.layers.0.self_attn.q_proj.lora_A.weight"
        k_l0_b = "base_model.model.layers.0.self_attn.q_proj.lora_B.weight"
        k_l3_a = "base_model.model.layers.3.self_attn.o_proj.lora_A.weight"
        k_l3_b = "base_model.model.layers.3.self_attn.o_proj.lora_B.weight"
        save_file({k_l0_a: a1_l0, k_l0_b: b1_l0, k_l3_a: a1_l3, k_l3_b: b1_l3}, str(s1 / "adapter_model.safetensors"))
        save_file({k_l0_a: a2_l0, k_l0_b: b2_l0, k_l3_a: a2_l3, k_l3_b: b2_l3}, str(s2 / "adapter_model.safetensors"))

        compose_two_stage_lora(s1, s2, out_het, tau_sft=0.85, tau_grpo=0.65, late_out_scale=0.55)
        het_cfg = json.loads((out_het / "adapter_config.json").read_text(encoding="utf-8"))
        assert het_cfg["r"] == 48 and het_cfg["lora_alpha"] == 48
        assert het_cfg["base_model_name_or_path"] == "google/gemma-4-26B-A4B-it"
        assert het_cfg["alpha_pattern"] == {} and het_cfg["rank_pattern"] == {}

        het_t = load_file(str(out_het / "adapter_model.safetensors"))
        # Early layer 0 q_proj: no late_out_scale
        gold_l0 = w_base + 0.85 * (64.0 / 32.0) * (b1_l0 @ a1_l0) + 0.65 * (32.0 / 16.0) * (b2_l0 @ a2_l0)
        got_l0 = w_base + (48.0 / 48.0) * (het_t[k_l0_b] @ het_t[k_l0_a])
        err_l0 = float(torch.max(torch.abs(gold_l0 - got_l0)).item())
        assert err_l0 < 1e-6, f"Heterogeneous compose layer 0 max error {err_l0} >= 1e-6"

        # Late layer 3 o_proj (3 >= 4 // 2): damped by late_out_scale = 0.55
        gold_l3 = w_base + 0.55 * (0.85 * (64.0 / 32.0) * (b1_l3 @ a1_l3) + 0.65 * (32.0 / 16.0) * (b2_l3 @ a2_l3))
        got_l3 = w_base + (48.0 / 48.0) * (het_t[k_l3_b] @ het_t[k_l3_a])
        err_l3 = float(torch.max(torch.abs(gold_l3 - got_l3)).item())
        assert err_l3 < 1e-6, f"Heterogeneous compose layer 3 max error {err_l3} >= 1e-6"

        # 1b. Weapon #29 & Pitfall #54: Stage-1 JSD r1=48 (alpha1=96) + Stage-2 VCV-GRPO r2=16 (alpha2=32) -> Exact Power-of-2 r_out=64!
        s1_48 = td_p / "s1_r48"
        s2_16 = td_p / "s2_r16_vcv"
        out_p2_64 = td_p / "out_pow2_r64"
        s1_48.mkdir()
        s2_16.mkdir()
        (s1_48 / "adapter_config.json").write_text(
            json.dumps({"base_model_name_or_path": "Qwen/Qwen3-4B-Instruct-2507", "r": 48, "lora_alpha": 96}),
            encoding="utf-8",
        )
        (s2_16 / "adapter_config.json").write_text(
            json.dumps({"base_model_name_or_path": "Qwen/Qwen3-4B-Instruct-2507", "r": 16, "lora_alpha": 32}),
            encoding="utf-8",
        )
        a48 = 0.05 * torch.randn(48, 64, dtype=torch.float32)
        b48 = 0.05 * torch.randn(48, 48, dtype=torch.float32)
        save_file({k_l0_a: a48, k_l0_b: b48}, str(s1_48 / "adapter_model.safetensors"))
        save_file({k_l0_a: a2_l0, k_l0_b: b2_l0}, str(s2_16 / "adapter_model.safetensors"))
        prov_48_16 = compose_two_stage_lora(s1_48, s2_16, out_p2_64, tau_sft=0.85, tau_grpo=0.65)
        assert prov_48_16["final_rank"] == 64 and prov_48_16["qr_svd_compression"] is None
        t_48_16 = load_file(str(out_p2_64 / "adapter_model.safetensors"))
        gold_48_16 = w_base + 0.85 * (96.0 / 48.0) * (b48 @ a48) + 0.65 * (32.0 / 16.0) * (b2_l0 @ a2_l0)
        got_48_16 = w_base + (t_48_16[k_l0_b] @ t_48_16[k_l0_a])
        assert float(torch.max(torch.abs(gold_48_16 - got_48_16)).item()) < 1e-6

        # 2. Lossless 2-stage reweight-composed on an already-concatenated rank-64 (32+32, alpha=128) adapter
        raw64 = td_p / "raw_r64"
        rew64 = td_p / "rew_r64"
        raw64.mkdir()
        (raw64 / "adapter_config.json").write_text(
            json.dumps({"base_model_name_or_path": "thinkingmachines/Inkling-2-Mini", "r": 64, "lora_alpha": 128}),
            encoding="utf-8",
        )
        a_s1 = 0.05 * torch.randn(32, 64, dtype=torch.float32)
        a_s2 = 0.05 * torch.randn(32, 64, dtype=torch.float32)
        b_s1 = 0.05 * torch.randn(48, 32, dtype=torch.float32)
        b_s2 = 0.05 * torch.randn(48, 32, dtype=torch.float32)
        save_file(
            {
                k_l3_a: torch.cat([a_s1, a_s2], dim=0),
                k_l3_b: torch.cat([b_s1, b_s2], dim=1),
            },
            str(raw64 / "adapter_model.safetensors"),
        )
        reweight_composed_lora(raw64, rew64, s1_rank=32, tau_sft=0.85, tau_grpo=0.65, late_out_scale=0.55)
        rew_t = load_file(str(rew64 / "adapter_model.safetensors"))
        rew_cfg = json.loads((rew64 / "adapter_config.json").read_text(encoding="utf-8"))
        gold_rew = w_base + 0.55 * (0.85 * (128.0 / 64.0) * (b_s1 @ a_s1) + 0.65 * (128.0 / 64.0) * (b_s2 @ a_s2))
        got_rew = w_base + (float(rew_cfg["lora_alpha"]) / float(rew_cfg["r"])) * (rew_t[k_l3_b] @ rew_t[k_l3_a])
        err_rew = float(torch.max(torch.abs(gold_rew - got_rew)).item())
        assert err_rew < 1e-6, f"reweight-composed max error {err_rew} >= 1e-6"

        # 3. Exact FP64 Thin QR-SVD compression r_cat=80 (64+16) -> target_rank=64 Eckart-Young verification
        a80 = torch.randn(80, 256, dtype=torch.float32)
        b80 = torch.randn(192, 80, dtype=torch.float32)
        t_qr = time.monotonic()
        a64, b64, energy_ret = qr_svd_compress_ab_pair(a80, b80, target_rank=64, input_scale=1.0)
        qr_sec = time.monotonic() - t_qr
        full_m = b80.to(torch.float64) @ a80.to(torch.float64)
        u_f, s_f, vh_f = torch.linalg.svd(full_m, full_matrices=False)
        ey_m = (u_f[:, :64] * s_f[:64].unsqueeze(0)) @ vh_f[:64, :]
        err_got = float(torch.linalg.norm(full_m - (b64.to(torch.float64) @ a64.to(torch.float64))).item())
        err_opt = float(torch.linalg.norm(full_m - ey_m).item())
        assert abs(err_got - err_opt) <= 1e-4 * max(1.0, err_opt)

    sys.stdout.write(
        json.dumps(
            {
                "selftest": "PASS",
                "heterogeneous_compose_max_fp32_err": round(max(err_l0, err_l3), 8),
                "reweight_composed_max_fp32_err": round(err_rew, 8),
                "qr_svd_r80_to_r64_seconds": round(qr_sec, 5),
                "qr_svd_retained_energy": round(energy_ret, 6),
                "eckart_young_gap": round(abs(err_got - err_opt), 9),
            }
        )
        + "\n"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selftest", action="store_true", help="Run algebraic soup, reweight, and QR-SVD self-tests")
    sub = ap.add_subparsers(dest="cmd")

    p_prep = sub.add_parser("prepare-stage2", help="Merge Stage-1 adapter and emit Stage-2 recipe YAML")
    p_prep.add_argument("--base-model", required=True)
    p_prep.add_argument("--stage1-dir", type=Path, required=True)
    p_prep.add_argument("--stage2-recipe", type=Path, required=True)
    p_prep.add_argument("--merged-model-dir", type=Path, required=True)
    p_prep.add_argument("--out-recipe", type=Path, required=True)

    p_comp = sub.add_parser("compose", help="Compose heterogeneous Stage-1 and Stage-2 LoRA adapters")
    p_comp.add_argument("--stage1-dir", type=Path, required=True)
    p_comp.add_argument("--stage2-dir", type=Path, required=True)
    p_comp.add_argument("--out-dir", type=Path, required=True)
    p_comp.add_argument("--tau-sft", type=float, default=0.85, help="Stage-1 SFT block weight (default 0.85)")
    p_comp.add_argument("--tau-grpo", type=float, default=0.65, help="Stage-2 GRPO/RLVR block weight (default 0.65)")
    p_comp.add_argument(
        "--late-out-scale",
        type=float,
        default=1.0,
        help="Top-50%% decoder layer o_proj/down_proj/out_proj damping scale (default 1.0)",
    )
    p_comp.add_argument("--canonical-base-model", default=None, help="Canonical `<org>/<repo>` Hub ID override")
    p_comp.add_argument(
        "--target-rank",
        type=int,
        default=None,
        help="Optional Punica power-of-two target rank (e.g. 64) via Exact FP64 Thin QR-SVD",
    )
    p_comp.add_argument(
        "--no-auto-compress",
        action="store_true",
        help="Disable automatic QR-SVD compression to rank 64 when r_1 + r_2 > 64",
    )

    p_rew = sub.add_parser(
        "reweight-composed",
        help="Losslessly re-weight Stage-1 and Stage-2 blocks of an already-composed PEFT adapter at $0",
    )
    p_rew.add_argument("--input-dir", type=Path, required=True)
    p_rew.add_argument("--output-dir", type=Path, required=True)
    p_rew.add_argument("--s1-rank", type=int, default=32, help="Stage-1 rank prefix width (default 32)")
    p_rew.add_argument("--tau-sft", type=float, default=0.85, help="Stage-1 SFT block weight (default 0.85)")
    p_rew.add_argument("--tau-grpo", type=float, default=0.65, help="Stage-2 GRPO block weight (default 0.65)")
    p_rew.add_argument(
        "--late-out-scale",
        type=float,
        default=1.0,
        help="Top-50%% decoder layer o_proj/down_proj/out_proj damping scale (default 1.0)",
    )
    p_rew.add_argument("--canonical-base-model", default=None, help="Canonical `<org>/<repo>` Hub ID override")
    p_rew.add_argument(
        "--target-rank",
        type=int,
        default=None,
        help="Optional Punica power-of-two target rank (e.g. 64) via Exact FP64 Thin QR-SVD",
    )
    p_rew.add_argument(
        "--allow-config-only",
        action="store_true",
        help="Allow metadata-only hygiene normalization when adapter_model.safetensors is not locally cached",
    )

    args = ap.parse_args()
    if args.selftest:
        _selftest()
        return
    if args.cmd == "prepare-stage2":
        prepare_stage2(args.base_model, args.stage1_dir, args.stage2_recipe, args.merged_model_dir, args.out_recipe)
    elif args.cmd == "compose":
        prov = compose_two_stage_lora(
            args.stage1_dir,
            args.stage2_dir,
            args.out_dir,
            tau_sft=args.tau_sft,
            tau_grpo=args.tau_grpo,
            late_out_scale=args.late_out_scale,
            canonical_base_model=args.canonical_base_model,
            target_rank=args.target_rank,
            auto_compress_above_64=not args.no_auto_compress,
        )
        sys.stdout.write(json.dumps(prov, indent=2) + "\n")
    elif args.cmd == "reweight-composed":
        prov = reweight_composed_lora(
            args.input_dir,
            args.output_dir,
            s1_rank=args.s1_rank,
            tau_sft=args.tau_sft,
            tau_grpo=args.tau_grpo,
            late_out_scale=args.late_out_scale,
            canonical_base_model=args.canonical_base_model,
            target_rank=args.target_rank,
            allow_config_only=args.allow_config_only,
        )
        sys.stdout.write(json.dumps(prov, indent=2) + "\n")
    else:
        ap.error("Specify --selftest, prepare-stage2, compose, or reweight-composed")


if __name__ == "__main__":
    main()
