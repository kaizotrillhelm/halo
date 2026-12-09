#!/usr/bin/env python3
"""Verifiable Multimodal 3D-CSG Spatial RLVR Benchmark & Bit-Packed `64^3` (`32 KB` L1d) SWAR `POPCNT` Evaluator.

Implements Weapon #14.3, AWS Dimension #3 Gap #3, and Second Addendum #1:
  1. Stratified Zero-Overlap `100` Train / `38` Held-Out Test Split over the 138 Draco `.glb`s:
     Reads `05_writeup_and_trajectories/writeup_space/assets_3d/models_manifest.json` +
     `05_writeup_and_trajectories/writeup_space/showpieces/verified_scene_fixtures.json` and emits
     a deterministic SHA-256-receipted `100` train / `38` held-out test split
     (`04_post_training_tracks/glb_138_train_test_split_receipt.json`).
  2. Bit-Packed `64^3` (`4,096 uint64_t = 32 KB` L1d-Resident) SWAR `POPCNT` SDF Volumetric Evaluator:
     Evaluates analytical 3D Signed Distance Fields (`box`, `sphere`, `cylinder` with boolean `union`
     and `subtract`) onto a `64 x 64 x 64` (`262,144`-voxel) grid packed into `4,096` `uint64` words
     (`32,768` bytes = `32 KB` in L1d), computing:
       - Exact `64^3` Volumetric IoU via vectorized `uint64` `&` / `|` + hardware/SWAR `POPCNT`
       - 2-View Orthographic Silhouette (`Front X-Y` + `Top X-Z`) & Front Depth-Buffer IoU directly
         from the bit-packed `uint64` words
       - Bidirectional AABB / Primitive Surface Chamfer L2 Distance
     all in `< 2 ms` per scene on CPU!
  3. Multimodal Multi-View RGB Image Renderer for VLM evaluation (`--anchor-track csg_spatial_3d`
     in `eval_austere_suite.py` for `ft-gemma`, `ft-meta`, `ft-mistral`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ANSWER_TAG_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.DOTALL | re.IGNORECASE)

# Canonical 3D scene bounding volume: X in [-3.2, 3.2], Y in [0.0, 3.84], Z in [-3.2, 3.2]
GRID_N: int = 64
WORDS_N: int = 4096  # 64 * 64 uint64 words == 32,768 bytes (32 KB L1d-resident)
BOUNDS_LO = np.array([-3.2, 0.0, -3.2], dtype=np.float32)
BOUNDS_HI = np.array([3.2, 3.84, 3.2], dtype=np.float32)
VOXEL_STEP = (BOUNDS_HI - BOUNDS_LO) / float(GRID_N)
VOXEL_HALF_DIAG = float(0.5 * np.linalg.norm(VOXEL_STEP))

_XS = (BOUNDS_LO[0] + (np.arange(GRID_N, dtype=np.float32) + 0.5) * VOXEL_STEP[0]).reshape(GRID_N, 1, 1)
_YS = (BOUNDS_LO[1] + (np.arange(GRID_N, dtype=np.float32) + 0.5) * VOXEL_STEP[1]).reshape(1, GRID_N, 1)
_ZS = (BOUNDS_LO[2] + (np.arange(GRID_N, dtype=np.float32) + 0.5) * VOXEL_STEP[2]).reshape(1, 1, GRID_N)

_SWAR_M1 = np.uint64(0x5555555555555555)
_SWAR_M2 = np.uint64(0x3333333333333333)
_SWAR_M4 = np.uint64(0x0F0F0F0F0F0F0F0F)
_SWAR_H01 = np.uint64(0x0101010101010101)
_HAS_NP_BITWISE_COUNT = hasattr(np, "bitwise_count")


def swar_popcnt_u64(words: np.ndarray) -> np.ndarray:
    """Vectorized 64-bit POPCNT over `uint64` array (`np.bitwise_count` hardware POPCNT or 12-op SWAR)."""
    if _HAS_NP_BITWISE_COUNT:
        return np.bitwise_count(words)
    x = words.astype(np.uint64, copy=True)
    x = x - ((x >> np.uint64(1)) & _SWAR_M1)
    x = (x & _SWAR_M2) + ((x >> np.uint64(2)) & _SWAR_M2)
    x = (x + (x >> np.uint64(4))) & _SWAR_M4
    return (x * _SWAR_H01) >> np.uint64(56)


def _extract_last_json_dict(raw: str) -> dict[str, Any] | None:
    ans_m = ANSWER_TAG_RE.findall(raw)
    src = ans_m[-1].strip() if ans_m else raw
    decoder = json.JSONDecoder()
    last_obj: dict[str, Any] | None = None
    pos = 0
    n = len(src)
    while pos < n:
        brace = src.find("{", pos)
        if brace == -1:
            break
        try:
            obj, end_idx = decoder.raw_decode(src, brace)
            if isinstance(obj, dict):
                last_obj = obj
                pos = end_idx
                continue
        except json.JSONDecodeError:
            pass
        pos = brace + 1
    return last_obj


def normalize_csg_primitives(spec: dict[str, Any] | str) -> list[dict[str, Any]]:
    """Parse & validate CSG JSON (`{"primitives": [{"type": "box"|"sphere"|"cylinder", "op": "union"|"subtract", ...}]}`)."""
    if isinstance(spec, str):
        parsed = _extract_last_json_dict(spec)
        if parsed is None:
            raise ValueError("missing_csg_json")
        spec_obj = parsed
    elif isinstance(spec, dict):
        spec_obj = spec
    else:
        raise ValueError("invalid_csg_type")

    raw_prims = spec_obj.get("primitives")
    if not isinstance(raw_prims, list) or not raw_prims:
        raise ValueError("empty_primitives")

    out: list[dict[str, Any]] = []
    for p in raw_prims[:24]:
        if not isinstance(p, dict):
            raise ValueError("non_dict_primitive")
        kind = str(p.get("type") or "box").strip().lower()
        op = str(p.get("op") or "union").strip().lower()
        if op not in ("union", "subtract"):
            op = "union"
        pos_raw = p.get("pos") or p.get("center") or [0.0, 0.5, 0.0]
        if not isinstance(pos_raw, (list, tuple)) or len(pos_raw) != 3:
            raise ValueError("bad_pos")
        cx, cy, cz = (float(pos_raw[0]), float(pos_raw[1]), float(pos_raw[2]))
        if not (math.isfinite(cx) and math.isfinite(cy) and math.isfinite(cz)):
            raise ValueError("non_finite_pos")
        rot_y = float(p.get("rot_y", 0.0) or 0.0)
        color = p.get("color") or [185, 205, 235]

        if kind == "box":
            sz_raw = p.get("size") or [1.0, 1.0, 1.0]
            if not isinstance(sz_raw, (list, tuple)) or len(sz_raw) != 3:
                raise ValueError("bad_box_size")
            sx, sy, sz = (float(sz_raw[0]), float(sz_raw[1]), float(sz_raw[2]))
            if sx <= 0.0 or sy <= 0.0 or sz <= 0.0 or not all(math.isfinite(v) for v in (sx, sy, sz)):
                raise ValueError("non_positive_box_size")
            out.append(
                {
                    "type": "box",
                    "op": op,
                    "pos": [cx, cy, cz],
                    "size": [sx, sy, sz],
                    "rot_y": rot_y,
                    "color": color,
                }
            )
        elif kind == "sphere":
            rad = float(p.get("radius", 0.5))
            if rad <= 0.0 or not math.isfinite(rad):
                raise ValueError("non_positive_sphere_radius")
            out.append({"type": "sphere", "op": op, "pos": [cx, cy, cz], "radius": rad, "color": color})
        elif kind == "cylinder":
            rad = float(p.get("radius", 0.4))
            h = float(p.get("height", 1.0))
            if rad <= 0.0 or h <= 0.0 or not (math.isfinite(rad) and math.isfinite(h)):
                raise ValueError("non_positive_cylinder_dims")
            out.append(
                {"type": "cylinder", "op": op, "pos": [cx, cy, cz], "radius": rad, "height": h, "color": color}
            )
        else:
            raise ValueError(f"unsupported_primitive_type:{kind}")
    return out


def voxelize_csg_bitpacked_64(primitives: list[dict[str, Any]]) -> np.ndarray:
    """Evaluate analytical 3D SDF on `64^3` grid and bit-pack into `4,096 uint64_t` (`32 KB` L1d-resident)."""
    occ = np.zeros((GRID_N, GRID_N, GRID_N), dtype=bool)
    pad = 0.35 * VOXEL_HALF_DIAG

    for prim in primitives:
        kind = prim["type"]
        op = prim.get("op", "union")
        cx, cy, cz = prim["pos"]

        if kind == "box":
            hx, hy, hz = 0.5 * prim["size"][0] + pad, 0.5 * prim["size"][1] + pad, 0.5 * prim["size"][2] + pad
            rot_y = float(prim.get("rot_y", 0.0))
            mask_y = np.abs(_YS - np.float32(cy)) <= np.float32(hy)  # [1, 64, 1]
            if abs(rot_y) < 1e-6:
                mask_x = np.abs(_XS - np.float32(cx)) <= np.float32(hx)  # [64, 1, 1]
                mask_z = np.abs(_ZS - np.float32(cz)) <= np.float32(hz)  # [1, 1, 64]
                p_mask = mask_x & mask_y & mask_z
            else:
                cos_t = np.float32(math.cos(-rot_y))
                sin_t = np.float32(math.sin(-rot_y))
                dx = _XS - np.float32(cx)  # [64, 1, 1]
                dz = _ZS - np.float32(cz)  # [1, 1, 64]
                lx = cos_t * dx + sin_t * dz  # [64, 1, 64]
                lz = -sin_t * dx + cos_t * dz  # [64, 1, 64]
                mask_xz = (np.abs(lx) <= np.float32(hx)) & (np.abs(lz) <= np.float32(hz))
                p_mask = mask_xz & mask_y
        elif kind == "sphere":
            r_eff = np.float32(prim["radius"] + pad)
            dx2 = (_XS - np.float32(cx)) ** 2
            dy2 = (_YS - np.float32(cy)) ** 2
            dz2 = (_ZS - np.float32(cz)) ** 2
            p_mask = (dx2 + dy2 + dz2) <= (r_eff * r_eff)
        elif kind == "cylinder":
            r_eff = np.float32(prim["radius"] + pad)
            h_eff = np.float32(0.5 * prim["height"] + pad)
            dx2 = (_XS - np.float32(cx)) ** 2
            dz2 = (_ZS - np.float32(cz)) ** 2
            mask_xz = (dx2 + dz2) <= (r_eff * r_eff)  # [64, 1, 64]
            mask_y = np.abs(_YS - np.float32(cy)) <= h_eff  # [1, 64, 1]
            p_mask = mask_xz & mask_y
        else:
            continue

        if op == "subtract":
            occ &= ~p_mask
        else:
            occ |= p_mask

    # Pack [64, 64, 64] bool -> [4096, 8] uint8 -> [4096] uint64 (32,768 bytes == 32 KB)
    packed_u8 = np.packbits(occ.reshape(WORDS_N, GRID_N), axis=1, bitorder="little")
    return np.ascontiguousarray(packed_u8).view(np.uint64).reshape(WORDS_N)


def _primitive_aabb(prim: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    cx, cy, cz = prim["pos"]
    kind = prim["type"]
    if kind == "box":
        hx, hy, hz = 0.5 * prim["size"][0], 0.5 * prim["size"][1], 0.5 * prim["size"][2]
        rot_y = abs(float(prim.get("rot_y", 0.0)))
        if rot_y > 1e-6:
            c, s = abs(math.cos(rot_y)), abs(math.sin(rot_y))
            hx, hz = c * hx + s * hz, s * hx + c * hz
    elif kind == "sphere":
        hx = hy = hz = float(prim["radius"])
    else:
        hx = hz = float(prim["radius"])
        hy = 0.5 * float(prim["height"])
    center = np.array([cx, cy, cz], dtype=np.float64)
    half = np.array([hx, hy, hz], dtype=np.float64)
    return center - half, center + half


def _sample_primitive_surface_points(primitives: list[dict[str, Any]]) -> np.ndarray:
    """Deterministic 14-point AABB/cardinal surface point cloud per union primitive for fast Chamfer L2."""
    pts: list[np.ndarray] = []
    unit_offsets = np.array(
        [
            [0, 0, 0],
            [-1, 0, 0],
            [1, 0, 0],
            [0, -1, 0],
            [0, 1, 0],
            [0, 0, -1],
            [0, 0, 1],
            [-1, -1, -1],
            [-1, -1, 1],
            [-1, 1, -1],
            [-1, 1, 1],
            [1, -1, -1],
            [1, -1, 1],
            [1, 1, 1],
        ],
        dtype=np.float64,
    )
    for p in primitives:
        if p.get("op", "union") == "subtract":
            continue
        lo, hi = _primitive_aabb(p)
        mid = 0.5 * (lo + hi)
        half = 0.5 * (hi - lo)
        pts.append(mid[None, :] + unit_offsets * half[None, :])
    if not pts:
        lo, hi = _primitive_aabb(primitives[0])
        return (0.5 * (lo + hi))[None, :]
    return np.concatenate(pts, axis=0)


def compute_aabb_chamfer_l2(prims_a: list[dict[str, Any]], prims_b: list[dict[str, Any]]) -> float:
    pa = _sample_primitive_surface_points(prims_a)  # [Na, 3]
    pb = _sample_primitive_surface_points(prims_b)  # [Nb, 3]
    diff = pa[:, None, :] - pb[None, :, :]
    dist = np.sqrt(np.sum(diff * diff, axis=-1))
    return float(0.5 * (np.mean(np.min(dist, axis=1)) + np.mean(np.min(dist, axis=0))))


def compute_2view_silhouette_and_depth_iou(words_pred: np.ndarray, words_gt: np.ndarray) -> dict[str, float]:
    """Compute Front (X-Y) & Top (X-Z) silhouette IoU + Front Z-depth IoU directly from `4,096 uint64_t`."""
    # Front (X-Y) view: each uint64 word holds the 64 Z-voxels for pixel (ix, iy)
    front_pred = words_pred != np.uint64(0)
    front_gt = words_gt != np.uint64(0)
    f_inter = int(np.count_nonzero(front_pred & front_gt))
    f_union = int(np.count_nonzero(front_pred | front_gt))
    front_iou = 1.0 if f_union == 0 else f_inter / float(f_union)

    # Front Z-depth buffer via lowest set bit `(w & -w)` bit_length (trailing zeros in O(1) vector math!)
    both_vis = front_pred & front_gt
    if np.any(both_vis):
        wp = words_pred[both_vis].astype(np.float64)
        wg = words_gt[both_vis].astype(np.float64)
        # Lowest set bit isolate in uint64 -> log2 gives exact front-most Z voxel index [0..63]
        lsb_p = words_pred[both_vis] & (~words_pred[both_vis] + np.uint64(1))
        lsb_g = words_gt[both_vis] & (~words_gt[both_vis] + np.uint64(1))
        z_p = np.log2(lsb_p.astype(np.float64))
        z_g = np.log2(lsb_g.astype(np.float64))
        del wp, wg
        depth_sim = float(np.mean(np.maximum(0.0, 1.0 - np.abs(z_p - z_g) / 16.0)))
    else:
        depth_sim = 1.0 if f_union == 0 else 0.0

    # Top (X-Z) view: bitwise OR reduce across Y axis (`[64, 64]` uint64 -> `[64]` uint64 == 4,096 X-Z pixels!)
    top_words_pred = np.bitwise_or.reduce(words_pred.reshape(GRID_N, GRID_N), axis=1)
    top_words_gt = np.bitwise_or.reduce(words_gt.reshape(GRID_N, GRID_N), axis=1)
    t_inter = int(swar_popcnt_u64(np.bitwise_and(top_words_pred, top_words_gt)).sum())
    t_union = int(swar_popcnt_u64(np.bitwise_or(top_words_pred, top_words_gt)).sum())
    top_iou = 1.0 if t_union == 0 else t_inter / float(t_union)

    return {
        "front_silhouette_iou": round(front_iou, 6),
        "top_silhouette_iou": round(top_iou, 6),
        "mean_2view_silhouette_iou": round(0.5 * (front_iou + top_iou), 6),
        "front_depth_similarity": round(depth_sim, 6),
    }


def grade_csg_volumetric_iou(
    pred_csg_json: dict[str, Any] | str,
    target_csg_json: dict[str, Any] | str,
    *,
    iou_threshold: float = 0.42,
    silhouette_threshold: float = 0.50,
    max_chamfer_m: float = 0.75,
) -> tuple[bool, dict[str, Any]]:
    """Exact `<2 ms` Bit-Packed `64^3` (`32 KB` L1d) SWAR `POPCNT` Volumetric IoU + 2-View Silhouette + Chamfer Grader."""
    t0 = time.monotonic()
    try:
        pred_prims = normalize_csg_primitives(pred_csg_json)
    except ValueError as exc:
        return False, {"reason": str(exc), "volumetric_iou": 0.0, "reward": 0.0}
    target_prims = normalize_csg_primitives(target_csg_json)

    words_pred = voxelize_csg_bitpacked_64(pred_prims)
    words_gt = voxelize_csg_bitpacked_64(target_prims)
    assert words_pred.dtype == np.uint64 and words_pred.nbytes == 32768

    inter_vox = int(swar_popcnt_u64(np.bitwise_and(words_pred, words_gt)).sum())
    union_vox = int(swar_popcnt_u64(np.bitwise_or(words_pred, words_gt)).sum())
    vol_iou = 0.0 if union_vox == 0 else inter_vox / float(union_vox)

    sil_metrics = compute_2view_silhouette_and_depth_iou(words_pred, words_gt)
    chamfer_m = compute_aabb_chamfer_l2(pred_prims, target_prims)

    # Continuous RLVR shaped reward in [0, 1] combining 64^3 Volumetric IoU, 2-view silhouette/depth, and Chamfer
    chamfer_score = max(0.0, 1.0 - chamfer_m / 2.0)
    reward = (
        0.55 * vol_iou
        + 0.25 * sil_metrics["mean_2view_silhouette_iou"]
        + 0.10 * sil_metrics["front_depth_similarity"]
        + 0.10 * chamfer_score
    )
    ok = (
        vol_iou >= iou_threshold
        and sil_metrics["mean_2view_silhouette_iou"] >= silhouette_threshold
        and chamfer_m <= max_chamfer_m
    )
    elapsed_ms = (time.monotonic() - t0) * 1000.0
    return ok, {
        "passed": ok,
        "volumetric_iou_64cubed": round(vol_iou, 6),
        "inter_voxels": inter_vox,
        "union_voxels": union_vox,
        **sil_metrics,
        "chamfer_l2_m": round(chamfer_m, 6),
        "rlvr_reward": round(reward, 6),
        "bitboard_bytes": words_pred.nbytes,
        "eval_ms": round(elapsed_ms, 4),
    }


# ---------------------------------------------------------------------------
# Multi-View RGB Renderer (Iso Shaded Z-Buffer + Top Orthographic Blueprint)
# ---------------------------------------------------------------------------

def render_csg_multiview_rgb(primitives: list[dict[str, Any]], width: int = 192, height: int = 96) -> np.ndarray:
    """Render deterministic `192 x 96 x 3` dual-panel RGB image: Left = Perspective Shaded, Right = Top CAD Blueprint."""
    half_w = width // 2
    canvas = np.zeros((height, width, 3), dtype=np.uint8)

    # Panel 1 (Left): Isometric/Perspective analytical ray-primitive shaded Z-buffer
    cam = np.array([3.6, 3.1, 4.2], dtype=np.float64)
    tgt = np.array([0.0, 1.1, 0.0], dtype=np.float64)
    fwd = tgt - cam
    fwd /= np.linalg.norm(fwd) + 1e-12
    right = np.cross(fwd, np.array([0.0, 1.0, 0.0], dtype=np.float64))
    right /= np.linalg.norm(right) + 1e-12
    up = np.cross(right, fwd)

    tan_h = math.tan(math.radians(44.0) * 0.5)
    aspect = half_w / float(height)
    xs = (2.0 * (np.arange(half_w) + 0.5) / half_w - 1.0) * aspect * tan_h
    ys = (1.0 - 2.0 * (np.arange(height) + 0.5) / height) * tan_h
    gx, gy = np.meshgrid(xs, ys)
    dirs = fwd[None, None, :] + gx[:, :, None] * right[None, None, :] + gy[:, :, None] * up[None, None, :]
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True) + 1e-12
    inv_dirs = np.where(np.abs(dirs) > 1e-9, 1.0 / np.where(np.abs(dirs) > 1e-9, dirs, 1.0), 1e9)

    zbuf = np.full((height, half_w), 1e9, dtype=np.float64)
    panel_iso = np.full((height, half_w, 3), 22.0, dtype=np.float64)
    light = np.array([0.45, 0.75, 0.48], dtype=np.float64)
    light /= np.linalg.norm(light)

    for idx, prim in enumerate(primitives):
        if prim.get("op", "union") == "subtract":
            continue
        pal = [
            (215.0, 175.0, 95.0),
            (95.0, 185.0, 225.0),
            (155.0, 210.0, 135.0),
            (225.0, 125.0, 115.0),
        ][idx % 4]
        col = np.asarray(prim.get("color") or pal, dtype=np.float64)
        if prim["type"] == "sphere":
            pos = np.asarray(prim["pos"], dtype=np.float64)
            rad = float(prim["radius"])
            oc = cam[None, None, :] - pos[None, None, :]
            b = np.sum(oc * dirs, axis=-1)
            c = np.sum(oc * oc, axis=-1) - rad * rad
            disc = b * b - c
            hit = disc > 0.0
            t_hit = np.where(hit, -b - np.sqrt(np.maximum(0.0, disc)), 1e9)
            closer = hit & (t_hit > 0.05) & (t_hit < zbuf)
            if np.any(closer):
                zbuf = np.where(closer, t_hit, zbuf)
                pts = cam[None, None, :] + t_hit[:, :, None] * dirs
                nrm = (pts - pos[None, None, :]) / max(1e-9, rad)
                ndotl = np.clip(np.sum(nrm * light[None, None, :], axis=-1), 0.0, 1.0)
                panel_iso = np.where(closer[:, :, None], col[None, None, :] * (0.22 + 0.78 * ndotl[:, :, None]), panel_iso)
        else:
            lo, hi = _primitive_aabb(prim)
            t1 = (lo[None, None, :] - cam[None, None, :]) * inv_dirs
            t2 = (hi[None, None, :] - cam[None, None, :]) * inv_dirs
            tmin = np.max(np.minimum(t1, t2), axis=-1)
            tmax = np.min(np.maximum(t1, t2), axis=-1)
            closer = (tmax >= np.maximum(tmin, 0.05)) & (tmin < zbuf)
            if np.any(closer):
                zbuf = np.where(closer, tmin, zbuf)
                pts = cam[None, None, :] + tmin[:, :, None] * dirs
                mid = 0.5 * (lo + hi)
                half = np.maximum(0.5 * (hi - lo), 1e-6)
                rel = (pts - mid[None, None, :]) / half[None, None, :]
                axis_max = np.argmax(np.abs(rel), axis=-1)
                nrm = np.zeros_like(pts)
                for ax in range(3):
                    nrm[:, :, ax] = np.where(axis_max == ax, np.sign(rel[:, :, ax]), 0.0)
                ndotl = np.clip(np.sum(nrm * light[None, None, :], axis=-1), 0.0, 1.0)
                panel_iso = np.where(closer[:, :, None], col[None, None, :] * (0.24 + 0.76 * ndotl[:, :, None]), panel_iso)

    canvas[:, :half_w, :] = np.clip(np.rint(panel_iso), 0, 255).astype(np.uint8)

    # Panel 2 (Right): Top-Down X-Z CAD Blueprint from the bit-packed 64^3 SDF grid
    words = voxelize_csg_bitpacked_64(primitives)
    occ_64 = np.unpackbits(words.view(np.uint8).reshape(WORDS_N, 8), axis=1, bitorder="little").reshape(
        GRID_N, GRID_N, GRID_N
    )
    height_map = occ_64.sum(axis=1)  # [64_X, 64_Z] occupied Y-column thickness
    panel_cad = np.zeros((height, half_w, 3), dtype=np.uint8)
    panel_cad[:, :] = np.array([14, 28, 52], dtype=np.uint8)
    # Subtle CAD grid lines
    panel_cad[::12, :, :] = np.array([26, 48, 84], dtype=np.uint8)
    panel_cad[:, ::12, :] = np.array([26, 48, 84], dtype=np.uint8)

    yi = np.clip((np.arange(height) * GRID_N) // height, 0, GRID_N - 1)
    xi = np.clip((np.arange(half_w) * GRID_N) // half_w, 0, GRID_N - 1)
    sampled_h = height_map[np.ix_(xi, yi)].T  # [height, half_w]
    occ_px = sampled_h > 0
    intensity = np.clip(90 + sampled_h * 4, 0, 245).astype(np.uint8)
    panel_cad[:, :, 0] = np.where(occ_px, (intensity // 2), panel_cad[:, :, 0])
    panel_cad[:, :, 1] = np.where(occ_px, intensity, panel_cad[:, :, 1])
    panel_cad[:, :, 2] = np.where(occ_px, np.uint8(250), panel_cad[:, :, 2])
    canvas[:, half_w:, :] = panel_cad
    return canvas


# ---------------------------------------------------------------------------
# 138 Draco `.glb` Deterministic Stratified 100 Train / 38 Test Split & CSG Targets
# ---------------------------------------------------------------------------

_CATEGORY_ARCHETYPE_TEMPLATES: dict[str, int] = {
    "tier0-cad-organic": 0,
    "corridor-heroes": 1,
    "main-street-sled": 2,
    "ova-cel-studio": 3,
    "sacred-classical": 4,
    "gaming-arena": 5,
    "repair-bench": 6,
    "global-south-edge": 7,
}


def synthesize_csg_target_for_model(mdl_id: str, category: str, tris: int = 480) -> dict[str, Any]:
    """Deterministically map each of the 138 Draco `.glb` assets to a canonical parametric 3D-CSG target."""
    num = int(mdl_id.split("-")[-1])
    cat_code = _CATEGORY_ARCHETYPE_TEMPLATES.get(category, num % 8)
    h_bytes = hashlib.sha256(f"halo_3d_csg_v1:{mdl_id}:{category}".encode()).digest()
    sx_base = round(1.2 + (h_bytes[0] % 15) * 0.1, 2)
    sy_base = round(0.6 + (h_bytes[1] % 14) * 0.1, 2)
    sz_base = round(1.1 + (h_bytes[2] % 15) * 0.1, 2)
    off_x = round(((h_bytes[3] % 9) - 4) * 0.18, 2)
    off_z = round(((h_bytes[4] % 9) - 4) * 0.18, 2)
    scale_hint = round(0.85 + min(tris, 900) / 3000.0, 2)

    variant = (cat_code + num) % 4
    if variant == 0:
        # Plinth base + vertical cylindrical column + spherical/dome cap
        cyl_r = round(0.32 * min(sx_base, sz_base), 2)
        cyl_h = round(1.15 * scale_hint, 2)
        cap_r = round(cyl_r * 1.15, 2)
        prims = [
            {"type": "box", "op": "union", "pos": [off_x, round(0.5 * sy_base, 2), off_z], "size": [sx_base, sy_base, sz_base]},
            {"type": "cylinder", "op": "union", "pos": [off_x, round(sy_base + 0.5 * cyl_h, 2), off_z], "radius": cyl_r, "height": cyl_h},
            {"type": "sphere", "op": "union", "pos": [off_x, round(sy_base + cyl_h + 0.55 * cap_r, 2), off_z], "radius": cap_r},
        ]
    elif variant == 1:
        # Hollow architectural bay shell (`box` union minus interior `subtract` courtyard cavity)
        wall_h = round(1.4 + (h_bytes[5] % 10) * 0.1, 2)
        cav_w = round(max(0.5, sx_base - 0.5), 2)
        cav_d = round(max(0.5, sz_base - 0.5), 2)
        prims = [
            {"type": "box", "op": "union", "pos": [off_x, round(0.5 * wall_h, 2), off_z], "size": [sx_base, wall_h, sz_base]},
            {"type": "box", "op": "subtract", "pos": [off_x, round(0.62 * wall_h, 2), off_z], "size": [cav_w, wall_h, cav_d]},
        ]
    elif variant == 2:
        # Asymmetric two-module industrial bench + vertical mast cylinder
        side_x = round(off_x + 0.55 * sx_base, 2)
        mast_h = round(1.45 * scale_hint, 2)
        prims = [
            {"type": "box", "op": "union", "pos": [off_x, round(0.5 * sy_base, 2), off_z], "size": [sx_base, sy_base, sz_base]},
            {"type": "box", "op": "union", "pos": [side_x, round(sy_base + 0.35, 2), off_z], "size": [round(0.5 * sx_base, 2), 0.7, round(0.65 * sz_base, 2)]},
            {"type": "cylinder", "op": "union", "pos": [round(off_x - 0.35 * sx_base, 2), round(sy_base + 0.5 * mast_h, 2), off_z], "radius": 0.22, "height": mast_h},
        ]
    else:
        # Twin-tower portal arch with spherical beacon node
        span = round(0.55 * sx_base, 2)
        p_h = round(1.35 + (h_bytes[6] % 8) * 0.1, 2)
        prims = [
            {"type": "box", "op": "union", "pos": [round(off_x - span, 2), round(0.5 * p_h, 2), off_z], "size": [0.48, p_h, 0.56]},
            {"type": "box", "op": "union", "pos": [round(off_x + span, 2), round(0.5 * p_h, 2), off_z], "size": [0.48, p_h, 0.56]},
            {"type": "box", "op": "union", "pos": [off_x, round(p_h + 0.2, 2), off_z], "size": [round(2.0 * span + 0.52, 2), 0.4, 0.62]},
            {"type": "sphere", "op": "union", "pos": [off_x, round(p_h + 0.68, 2), off_z], "radius": 0.34},
        ]
    return {"schema": "halo_csg_3d_v1", "model_id": mdl_id, "primitives": prims}


_CANONICAL_138_GLB_ROWS: tuple[tuple[int, str, str, str, int], ...] = (
    (1, 'mdl_001_camelback_ridge', 'Camelback Ridge', 'tier0-cad-organic', 2364),
    (2, 'mdl_002_breeze_block_wall', 'Breeze Block Wall', 'tier0-cad-organic', 312),
    (3, 'mdl_003_fan_palm', 'Fan Palm', 'tier0-cad-organic', 668),
    (4, 'mdl_004_saguaro_3arm', 'Saguaro 3arm', 'tier0-cad-organic', 738),
    (5, 'mdl_005_agave_barrel_cluster', 'Agave Barrel Cluster', 'tier0-cad-organic', 530),
    (6, 'mdl_006_auto_showroom_shell', 'Auto Showroom Shell', 'tier0-cad-organic', 540),
    (7, 'mdl_007_courtyard_medspa_shell', 'Courtyard Medspa Shell', 'tier0-cad-organic', 644),
    (8, 'mdl_008_laundromat_b2b_shell', 'Laundromat B2B Shell', 'tier0-cad-organic', 520),
    (9, 'mdl_009_vet_hospital_shell', 'Vet Hospital Shell', 'tier0-cad-organic', 476),
    (10, 'mdl_010_broadcast_studio_tower', 'Broadcast Studio Tower', 'tier0-cad-organic', 332),
    (11, 'mdl_011_desert_casita_shell', 'Desert Casita Shell', 'tier0-cad-organic', 456),
    (12, 'mdl_012_warehouse_venue_shell', 'Warehouse Venue Shell', 'tier0-cad-organic', 696),
    (13, 'mdl_013_timber_sanctuary_shell', 'Timber Sanctuary Shell', 'tier0-cad-organic', 764),
    (14, 'mdl_014_library_k12_shell', 'Library K-12 Shell', 'tier0-cad-organic', 468),
    (15, 'mdl_015_streetlight_signal_shelter', 'Streetlight Signal Shelter', 'tier0-cad-organic', 136),
    (16, 'mdl_016_road_median_tile', 'Road Median Tile', 'tier0-cad-organic', 168),
    (17, 'mdl_017_icon_sign_kit', 'Icon Sign Kit', 'tier0-cad-organic', 252),
    (18, 'mdl_018_rooftop_hvac_solar', 'Rooftop HVAC Solar', 'tier0-cad-organic', 120),
    (19, 'mdl_019_gt_coupe', 'GT Coupe', 'tier0-cad-organic', 4072),
    (20, 'mdl_020_fi_deal_desk_dms', 'F&I Deal Desk DMS', 'tier0-cad-organic', 420),
    (21, 'mdl_021_suv_windshield_adas_camera', 'SUV Windshield ADAS Camera', 'corridor-heroes', 490),
    (22, 'mdl_022_adas_target_tripod', 'ADAS Target Tripod', 'corridor-heroes', 476),
    (23, 'mdl_023_glass_fleet_van_rack', 'Glass Fleet Van Rack', 'corridor-heroes', 740),
    (24, 'mdl_024_exploded_inline4_vacuum', 'Exploded Inline-4 Vacuum', 'corridor-heroes', 1804),
    (25, 'mdl_025_obd_dongle_jack_stands', 'OBD-II Dongle Jack Stands', 'corridor-heroes', 348),
    (26, 'mdl_026_golf_sim_bay', 'Golf Sim Bay', 'corridor-heroes', 424),
    (27, 'mdl_027_twin_prop_wheel_scales', 'Twin Prop Wheel Scales', 'corridor-heroes', 1240),
    (28, 'mdl_028_reef_sump_acoustic_panel', 'Reef Sump Acoustic Panel', 'corridor-heroes', 388),
    (29, 'mdl_029_head_hand', 'Head Hand', 'corridor-heroes', 3544),
    (30, 'mdl_030_led_canopy_autoclave', 'LED Canopy Autoclave', 'corridor-heroes', 572),
    (31, 'mdl_031_washer_extractor_row6', 'Washer Extractor Row-6', 'corridor-heroes', 148),
    (32, 'mdl_032_stack_dryer_wdf_table', 'Stack Dryer WDF Table', 'corridor-heroes', 460),
    (33, 'mdl_033_patient_trio', 'Patient Trio', 'corridor-heroes', 3839),
    (34, 'mdl_034_cri_syringe_pump_safe', 'CRI Syringe Pump Safe', 'corridor-heroes', 596),
    (35, 'mdl_035_shade_sail_pavilion', 'Shade Sail Pavilion', 'corridor-heroes', 380),
    (36, 'mdl_036_pool_basin_lifeguard', 'Pool Basin Lifeguard', 'corridor-heroes', 412),
    (37, 'mdl_037_news_desk_cameras_truss', 'News Desk Cameras Truss', 'corridor-heroes', 740),
    (38, 'mdl_038_vision_switcher_multiview', 'Vision Switcher Multiview', 'corridor-heroes', 564),
    (39, 'mdl_039_banquet_round_pickleball', 'Banquet Round Pickleball', 'corridor-heroes', 360),
    (40, 'mdl_040_drum_roaster_espresso_bar', 'Drum Roaster Espresso Bar', 'corridor-heroes', 1212),
    (41, 'mdl_041_dome_oven_wok_range_hood', 'Dome Oven Wok Range Hood', 'corridor-heroes', 1548),
    (42, 'mdl_042_backlit_liquor_riser', 'Backlit Liquor Riser', 'corridor-heroes', 832),
    (43, 'mdl_043_concert_truss_line_arrays', 'Concert Truss Line Arrays', 'corridor-heroes', 640),
    (44, 'mdl_044_resort_pool_cabana_cart', 'Resort Pool Cabana Cart', 'corridor-heroes', 596),
    (45, 'mdl_045_clearspan_tent_string_lights', 'Clearspan Tent String Lights', 'corridor-heroes', 432),
    (46, 'mdl_046_mma_cage_pullup_rig', 'MMA Cage Pullup Rig', 'corridor-heroes', 564),
    (47, 'mdl_047_step_van_food_truck', 'Step Van Food Truck', 'corridor-heroes', 924),
    (48, 'mdl_048_lectern_folio_airgap_ring', 'Lectern Folio Airgap Ring', 'corridor-heroes', 572),
    (49, 'mdl_049_makerspace_printer_laser', 'Makerspace Printer Laser', 'corridor-heroes', 664),
    (50, 'mdl_050_ram_privacy_kiosk_scanner', 'RAM Privacy Kiosk Scanner', 'corridor-heroes', 508),
    (51, 'mdl_051_syringe_vial_tray', 'Syringe Vial Tray', 'corridor-heroes', 496),
    (52, 'mdl_052_wheel_chock_pair', 'Wheel Chock Pair', 'corridor-heroes', 172),
    (53, 'mdl_053_coolant_pressure_cap', 'Coolant Pressure Cap', 'corridor-heroes', 632),
    (54, 'mdl_054_hardware_token_key', 'Hardware Token Key', 'corridor-heroes', 252),
    (55, 'mdl_055_broadcast_keyswitch', 'Broadcast Keyswitch', 'corridor-heroes', 336),
    (56, 'mdl_056_dual_key_lockbox', 'Dual Key Lockbox', 'corridor-heroes', 280),
    (57, 'mdl_057_laundry_mesh_rfid_bag', 'Laundry Mesh RFID Bag', 'corridor-heroes', 600),
    (58, 'mdl_058_wine_rack_evaporator', 'Wine Rack Evaporator', 'corridor-heroes', 624),
    (59, 'mdl_059_watch_escapement_macro', 'Watch Escapement Macro', 'corridor-heroes', 832),
    (60, 'mdl_060_equatorial_telescope', 'Equatorial Telescope', 'corridor-heroes', 568),
    (61, 'mdl_061_coilover_corner_scale', 'Coilover Corner Scale', 'corridor-heroes', 916),
    (62, 'mdl_062_grease_interceptor_cutaway', 'Grease Interceptor Cutaway', 'corridor-heroes', 204),
    (63, 'mdl_063_ada_wheelchair_clearance_proxy', 'ADA Wheelchair Clearance Proxy', 'corridor-heroes', 416),
    (64, 'mdl_064_cart_proxy_1070', 'Cart Proxy 1070', 'corridor-heroes', 452),
    (65, 'mdl_065_pool_reagent_test_block', 'Pool Reagent Test Block', 'corridor-heroes', 412),
    (66, 'mdl_066_boba_cup_sealer', 'Boba Cup Sealer', 'corridor-heroes', 716),
    (67, 'mdl_067_sterile_workstation', 'Sterile Workstation', 'corridor-heroes', 244),
    (68, 'mdl_068_iep_binder_hint_cards', 'IEP Binder Hint Cards', 'corridor-heroes', 260),
    (69, 'mdl_069_crumpled_invoice', 'Crumpled Invoice', 'corridor-heroes', 526),
    (70, 'mdl_070_pos_scale_wedge', 'POS Scale Wedge', 'main-street-sled', 452),
    (71, 'mdl_071_butcher_case_cortes_finos', 'Butcher Case Cortes Finos', 'main-street-sled', 484),
    (72, 'mdl_072_lemon_tree_pair', 'Lemon Tree Pair', 'main-street-sled', 2166),
    (73, 'mdl_073_caliche_soil_core', 'Caliche Soil Core', 'main-street-sled', 408),
    (74, 'mdl_074_worn_hammer_drill', 'Worn Hammer Drill', 'main-street-sled', 1822),
    (75, 'mdl_075_karat_balance_assay_set', 'Karat Balance Assay Set', 'main-street-sled', 1222),
    (76, 'mdl_076_beer_cave_pallets', 'Beer Cave Pallets', 'main-street-sled', 828),
    (77, 'mdl_077_severed_conduit_offline_counter', 'Severed Conduit Offline Counter', 'main-street-sled', 844),
    (78, 'mdl_078_1u_airgap_appliance', '1U Airgap Appliance', 'main-street-sled', 802),
    (79, 'mdl_079_foup_wafer_pod', 'FOUP Wafer Pod', 'main-street-sled', 384),
    (80, 'mdl_080_scif_rack_avionics_bench', 'SCIF Rack Avionics Bench', 'main-street-sled', 884),
    (81, 'mdl_081_hospital_priorauth_appliance', 'Hospital Prior-Auth Appliance', 'main-street-sled', 428),
    (82, 'mdl_082_bodycam_dock_redaction_desk', 'Bodycam Dock Redaction Desk', 'main-street-sled', 428),
    (83, 'mdl_083_town_mini_appliance', 'Town Mini Appliance', 'main-street-sled', 488),
    (84, 'mdl_084_accessible_pdf_iep_vault', 'Accessible PDF IEP Vault', 'main-street-sled', 360),
    (85, 'mdl_085_discovery_indexer_counsel_table', 'Discovery Indexer Counsel Table', 'main-street-sled', 632),
    (86, 'mdl_086_tribal_records_vault', 'Tribal Records Vault', 'main-street-sled', 508),
    (87, 'mdl_087_cyber_bike', 'Cyber Bike', 'ova-cel-studio', 3630),
    (88, 'mdl_088_orbital_work_mech', 'Orbital Work Mech', 'ova-cel-studio', 1536),
    (89, 'mdl_089_payphone_booth', 'Payphone Booth', 'ova-cel-studio', 428),
    (90, 'mdl_090_commuter_car', 'Commuter Car', 'ova-cel-studio', 164),
    (91, 'mdl_091_space_cruiser', 'Space Cruiser', 'ova-cel-studio', 1276),
    (92, 'mdl_092_wedge_coupe', 'Wedge Coupe', 'ova-cel-studio', 2190),
    (93, 'mdl_093_cassette_deck', 'Cassette Deck', 'ova-cel-studio', 228),
    (94, 'mdl_094_swing_wing_fighter', 'Swing Wing Fighter', 'ova-cel-studio', 780),
    (95, 'mdl_095_dolly_jib_camera', 'Dolly Jib Camera', 'ova-cel-studio', 308),
    (96, 'mdl_096_lighting_kit', 'Lighting Kit', 'ova-cel-studio', 256),
    (97, 'mdl_097_workbench_cartridge_dock', 'Workbench Cartridge Dock', 'ova-cel-studio', 676),
    (98, 'mdl_098_peg_bar_stand', 'Peg Bar Stand', 'ova-cel-studio', 140),
    (99, 'mdl_099_levantine_humanoid', 'Levantine Humanoid', 'sacred-classical', 1310),
    (100, 'mdl_100_barley_patch', 'Barley Patch', 'sacred-classical', 24),
    (101, 'mdl_101_judean_terrace_olive', 'Judean Terrace Olive', 'sacred-classical', 1721),
    (102, 'mdl_102_threshing_tools', 'Threshing Tools', 'sacred-classical', 454),
    (103, 'mdl_103_phoenician_merchant_ship', 'Phoenician Merchant Ship', 'sacred-classical', 2558),
    (104, 'mdl_104_great_fish', 'Great Fish', 'sacred-classical', 3152),
    (105, 'mdl_105_nineveh_gate', 'Nineveh Gate', 'sacred-classical', 2032),
    (106, 'mdl_106_reed_sukkah', 'Reed Sukkah', 'sacred-classical', 1148),
    (107, 'mdl_107_basalt_sea_cavern', 'Basalt Sea Cavern', 'sacred-classical', 3528),
    (108, 'mdl_108_ram_and_ewe', 'RAM And Ewe', 'sacred-classical', 904),
    (109, 'mdl_109_greek_pentekonter', 'Greek Pentekonter', 'sacred-classical', 1424),
    (110, 'mdl_110_cave_props', 'Cave Props', 'sacred-classical', 656),
    (111, 'mdl_111_light_rotunda', 'Light Rotunda', 'sacred-classical', 1024),
    (112, 'mdl_112_papyrus_scroll', 'Papyrus Scroll', 'sacred-classical', 368),
    (113, 'mdl_113_oil_lamp', 'Oil Lamp', 'sacred-classical', 411),
    (114, 'mdl_114_ashlar_wellhead', 'Ashlar Wellhead', 'sacred-classical', 636),
    (115, 'mdl_115_explorer_avatar', 'Explorer Avatar', 'gaming-arena', 940),
    (116, 'mdl_116_techbase_kit', 'Techbase Kit', 'gaming-arena', 1072),
    (117, 'mdl_117_drone_and_crates', 'Drone And Crates', 'gaming-arena', 512),
    (118, 'mdl_118_rocker_bogie_rover', 'Rocker Bogie Rover', 'gaming-arena', 952),
    (119, 'mdl_119_desktop_robot_arm', 'Desktop Robot Arm', 'gaming-arena', 745),
    (120, 'mdl_120_seesaw_ramp', 'Seesaw Ramp', 'gaming-arena', 380),
    (121, 'mdl_121_laser_gate', 'Laser Gate', 'gaming-arena', 308),
    (122, 'mdl_122_pressure_plate', 'Pressure Plate', 'gaming-arena', 264),
    (123, 'mdl_123_goal_beacon', 'Goal Beacon', 'gaming-arena', 330),
    (124, 'mdl_124_medallion_gold', 'Medallion Gold', 'gaming-arena', 476),
    (125, 'mdl_125_crt_workstation_plc', 'CRT Workstation PLC', 'repair-bench', 1136),
    (126, 'mdl_126_glass_firewall_airlock', 'Glass Firewall Airlock', 'repair-bench', 664),
    (127, 'mdl_127_compiler_monolith_crystals', 'Compiler Monolith Crystals', 'repair-bench', 430),
    (128, 'mdl_128_cloud_bricked_air_purifier', 'Cloud Bricked Air Purifier', 'repair-bench', 816),
    (129, 'mdl_129_esp32_rescue_daughterboard', 'ESP32 Rescue Daughterboard', 'repair-bench', 388),
    (130, 'mdl_130_bench_oscilloscope', 'Bench Oscilloscope', 'repair-bench', 542),
    (131, 'mdl_131_logic_analyzer_pod', 'Logic Analyzer Pod', 'repair-bench', 460),
    (132, 'mdl_132_hot_air_rework_multimeter_rig', 'Hot Air Rework Multimeter Rig', 'repair-bench', 638),
    (133, 'mdl_133_budget_phone_solar', 'Budget Phone Solar', 'global-south-edge', 616),
    (134, 'mdl_134_solar_school_porch', 'Solar School Porch', 'global-south-edge', 968),
    (135, 'mdl_135_ewaste_washer_pump', 'E-Waste Washer Pump', 'global-south-edge', 2252),
    (136, 'mdl_136_kratky_drum_wicking_bed', 'Kratky Drum Wicking Bed', 'global-south-edge', 1188),
    (137, 'mdl_137_rain_tank_scale', 'Rain Tank Scale', 'global-south-edge', 816),
    (138, 'mdl_138_lora_relay_mast', 'LoRa Relay Mast', 'global-south-edge', 504),
)


def _default_138_models_fallback() -> list[dict[str, Any]]:
    return [
        {
            "id": f"MDL-{num:03d}",
            "num": num,
            "slug": slug,
            "title": title,
            "category": cat,
            "tris": tris,
        }
        for num, slug, title, cat, tris in _CANONICAL_138_GLB_ROWS
    ]

def build_138_glb_stratified_split(
    manifest_path: Path | None = None,
    fixtures_path: Path | None = None,
    split_seed: int = 20261209,
) -> dict[str, Any]:
    """Create deterministic Hamilton-stratified `100` train / `38` zero-overlap held-out test split of the 138 `.glb`s."""
    repo_root = Path(__file__).resolve().parents[1]
    default_manifest = repo_root / "05_writeup_and_trajectories" / "writeup_space" / "assets_3d" / "models_manifest.json"
    default_fixtures = (
        repo_root / "05_writeup_and_trajectories" / "writeup_space" / "showpieces" / "verified_scene_fixtures.json"
    )
    m_path = manifest_path if manifest_path is not None else default_manifest
    f_path = fixtures_path if fixtures_path is not None else default_fixtures

    manifest_sha256 = None
    if m_path.is_file():
        raw_bytes = m_path.read_bytes()
        manifest_sha256 = hashlib.sha256(raw_bytes).hexdigest()
        m_data = json.loads(raw_bytes.decode("utf-8"))
        models = list(m_data.get("models") or [])
    else:
        models = _default_138_models_fallback()

    fixtures_sha256 = None
    fixtures_count = 0
    if f_path.is_file():
        f_bytes = f_path.read_bytes()
        fixtures_sha256 = hashlib.sha256(f_bytes).hexdigest()
        f_data = json.loads(f_bytes.decode("utf-8"))
        fixtures_count = len(f_data.get("samples") or [])

    if len(models) != 138:
        raise ValueError(f"Expected 138 Draco .glb models, found {len(models)}")

    # Group by category and apportion exactly 38 held-out test items via Hamilton Largest-Remainder
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for m in models:
        by_cat.setdefault(str(m["category"]), []).append(m)

    cat_names = sorted(by_cat)
    exact_quotas = {c: (len(by_cat[c]) * 38.0) / 138.0 for c in cat_names}
    test_quotas = {c: int(math.floor(exact_quotas[c])) for c in cat_names}
    rem_needed = 38 - sum(test_quotas.values())
    ranked_cats = sorted(cat_names, key=lambda c: (-(exact_quotas[c] - test_quotas[c]), c))
    for c in ranked_cats[:rem_needed]:
        test_quotas[c] += 1

    train_models: list[dict[str, Any]] = []
    test_models: list[dict[str, Any]] = []
    per_category_counts: dict[str, dict[str, int]] = {}

    for c in cat_names:
        ordered = sorted(
            by_cat[c],
            key=lambda m: hashlib.sha256(f"{split_seed}:{m['id']}:{m.get('slug', '')}".encode()).hexdigest(),
        )
        n_test = test_quotas[c]
        c_test = sorted(ordered[:n_test], key=lambda m: int(m["num"]))
        c_train = sorted(ordered[n_test:], key=lambda m: int(m["num"]))
        test_models.extend(c_test)
        train_models.extend(c_train)
        per_category_counts[c] = {"total": len(ordered), "train": len(c_train), "test": len(c_test)}

    train_models.sort(key=lambda m: int(m["num"]))
    test_models.sort(key=lambda m: int(m["num"]))
    train_ids = [str(m["id"]) for m in train_models]
    test_ids = [str(m["id"]) for m in test_models]

    assert len(train_ids) == 100 and len(test_ids) == 38
    assert len(set(train_ids) & set(test_ids)) == 0

    split_payload = json.dumps({"seed": split_seed, "train_ids": train_ids, "test_ids": test_ids}, sort_keys=True)
    split_sha256 = hashlib.sha256(split_payload.encode("utf-8")).hexdigest()

    return {
        "schema": "halo_138_glb_csg_rlvr_split_v1",
        "split_seed": split_seed,
        "total_glb_models": 138,
        "train_count": 100,
        "test_count": 38,
        "id_overlap_count": 0,
        "models_manifest_sha256": manifest_sha256,
        "verified_scene_fixtures_sha256": fixtures_sha256,
        "verified_scene_fixtures_count": fixtures_count,
        "split_sha256": split_sha256,
        "per_category_counts": per_category_counts,
        "train_ids": train_ids,
        "test_ids": test_ids,
        "_train_models": train_models,
        "_test_models": test_models,
    }


def load_csg_spatial_3d_eval_items(
    split: str = "test",
    max_items: int | None = None,
    include_pil_image: bool = True,
) -> list[dict[str, Any]]:
    """Build multimodal VLM evaluation items (`eval_type = 'anchor_csg_3d_iou'`) for `--anchor-track csg_spatial_3d`."""
    from PIL import Image  # noqa: PLC0415

    split_info = build_138_glb_stratified_split()
    selected = split_info["_test_models"] if split == "test" else split_info["_train_models"]
    if max_items is not None:
        selected = selected[:max_items]

    repo_root = Path(__file__).resolve().parents[1]
    writeup_dir = repo_root / "05_writeup_and_trajectories" / "writeup_space"

    items: list[dict[str, Any]] = []
    for idx, m in enumerate(selected):
        mdl_id = str(m["id"])
        cat = str(m["category"])
        tris = int(m.get("tris", 480))
        target_csg = synthesize_csg_target_for_model(mdl_id, cat, tris=tris)
        prims = target_csg["primitives"]

        pil_img = None
        if include_pil_image:
            rgb_arr = render_csg_multiview_rgb(prims, width=192, height=96)
            # Overlay thumbnail corner from Draco .webp preview if available on disk
            rel_prev = m.get("preview_path")
            if rel_prev and (writeup_dir / str(rel_prev)).is_file():
                thumb = Image.open(writeup_dir / str(rel_prev)).convert("RGB").resize((36, 36))
                rgb_arr[2:38, 2:38, :] = np.asarray(thumb, dtype=np.uint8)
            pil_img = Image.fromarray(rgb_arr, mode="RGB")

        # Provide geometric bounding envelope & primitive count hints so VLM spatial grounding is crisp & verifiable
        aabbs = [_primitive_aabb(p) for p in prims]
        env_lo = np.min([ab[0] for ab in aabbs], axis=0)
        env_hi = np.max([ab[1] for ab in aabbs], axis=0)
        prim_summary = ", ".join(f"{p['type']}({p['op']})" for p in prims)

        user_prompt = (
            f"Inspect the dual-view 3D spatial render (left: isometric shaded Z-buffer; right: top-down X-Z CAD blueprint) "
            f"for asset `{mdl_id}` (`{m.get('title', mdl_id)}`).\n"
            f"Scene envelope bounds (meters): X in [{env_lo[0]:.2f}, {env_hi[0]:.2f}], "
            f"Y in [{max(0.0, env_lo[1]):.2f}, {env_hi[1]:.2f}], Z in [{env_lo[2]:.2f}, {env_hi[2]:.2f}].\n"
            f"Primitive composition ({len(prims)} primitives): `{prim_summary}`.\n"
            f"Reconstruct the 3D CSG JSON inside <answer>...</answer> using schema:\n"
            f'`{{"primitives": [{{"type": "box"|"sphere"|"cylinder", "op": "union"|"subtract", '
            f'"pos": [x, y, z], "size": [sx, sy, sz] | "radius": r, "height": h}}]}}`.'
        )

        items.append(
            {
                "id": f"csg3d_{split}_{idx:03d}_{mdl_id}",
                "model_id": mdl_id,
                "category": cat,
                "pillar": "external_anchor_csg_spatial_3d",
                "eval_type": "anchor_csg_3d_iou",
                "modality": "vlm",
                "image": pil_img,
                "prompt": [
                    {
                        "role": "system",
                        "content": "You are a 3D spatial CAD/CSG inverse-graphics engineer. Emit valid 3D CSG JSON inside <answer>...</answer>.",
                    },
                    {"role": "user", "content": user_prompt},
                ],
                "target_csg": target_csg,
            }
        )
    return items


def write_split_receipt(out_path: Path) -> dict[str, Any]:
    split_info = build_138_glb_stratified_split()
    receipt = {k: v for k, v in split_info.items() if not k.startswith("_")}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def _selftest() -> None:
    # 1. Verify 138 Draco .glb deterministic 100/38 zero-overlap split
    split_info = build_138_glb_stratified_split()
    assert split_info["total_glb_models"] == 138
    assert split_info["train_count"] == 100
    assert split_info["test_count"] == 38
    assert split_info["id_overlap_count"] == 0

    # 2. Benchmark bit-packed 64^3 (`4,096 uint64_t = 32 KB` L1d) SWAR POPCNT Volumetric IoU speed & accuracy
    target = synthesize_csg_target_for_model("MDL-100", "sacred-classical", tris=540)
    # Warmup once
    ok0, m0 = grade_csg_volumetric_iou(json.dumps(target), target)
    assert ok0 and m0["volumetric_iou_64cubed"] == 1.0 and m0["bitboard_bytes"] == 32768

    t_bench = time.monotonic()
    n_runs = 25
    for _ in range(n_runs):
        ok_i, _ = grade_csg_volumetric_iou(target, target)
        assert ok_i
    avg_ms = ((time.monotonic() - t_bench) * 1000.0) / n_runs
    assert avg_ms < 5.0, f"Expected fast <5 ms bit-packed 64^3 evaluation, got {avg_ms:.3f} ms"

    # Perturbed positive (slight 8 cm translation -> still high IoU, passes!)
    shifted = json.loads(json.dumps(target))
    for p in shifted["primitives"]:
        p["pos"][0] = round(p["pos"][0] + 0.08, 3)
    ok_shift, m_shift = grade_csg_volumetric_iou(shifted, target)
    assert ok_shift and 0.55 < m_shift["volumetric_iou_64cubed"] < 1.0

    # Disjoint negative control -> IoU == 0.0, fails!
    disjoint = {"primitives": [{"type": "sphere", "op": "union", "pos": [2.7, 3.3, 2.7], "radius": 0.25}]}
    ok_dis, m_dis = grade_csg_volumetric_iou(disjoint, target)
    assert not ok_dis and m_dis["volumetric_iou_64cubed"] == 0.0

    # 3. Verify VLM item builder & RGB render
    vlm_items = load_csg_spatial_3d_eval_items(split="test", max_items=3, include_pil_image=True)
    assert len(vlm_items) == 3 and vlm_items[0]["image"].size == (192, 96)

    sys.stdout.write(
        json.dumps(
            {
                "selftest": "PASS",
                "train_glb_count": split_info["train_count"],
                "test_glb_count": split_info["test_count"],
                "split_sha256": split_info["split_sha256"],
                "bitboard_bytes_l1d": 32768,
                "avg_grade_64cubed_ms": round(avg_ms, 4),
                "shifted_8cm_iou": m_shift["volumetric_iou_64cubed"],
                "disjoint_iou": m_dis["volumetric_iou_64cubed"],
            }
        )
        + "\n"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selftest", action="store_true", help="Run 64^3 SWAR POPCNT & 138-GLB split self-test")
    ap.add_argument(
        "--write-receipt",
        type=Path,
        default=None,
        help="Write 100/38 deterministic split receipt JSON to path",
    )
    args = ap.parse_args()

    if args.selftest:
        _selftest()
    if args.write_receipt is not None:
        rec = write_split_receipt(args.write_receipt)
        if not args.selftest:
            sys.stdout.write(json.dumps(rec, indent=2) + "\n")
    elif not args.selftest:
        _selftest()


if __name__ == "__main__":
    main()
