#!/usr/bin/env python3
"""Zero-install numpy analytical Z-buffer, multi-frame motion, flat-pack & Step-6 verifier."""

from __future__ import annotations

import argparse
import json
import math
import sys
from typing import Any

import numpy as np


def _euler_xyz_matrix(rx: float, ry: float, rz: float) -> np.ndarray:
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    mx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    my = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    mz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return mz @ my @ mx


def render_analytical_zbuffer(
    primitives: list[dict[str, Any]],
    camera_pos: tuple[float, float, float],
    look_at: tuple[float, float, float],
    *,
    width: int = 64,
    height: int = 36,
    fov_deg: float = 46.0,
    t_sec: float = 0.0,
) -> np.ndarray:
    """Vectorized ray-sphere/proxy Z-buffer renderer supporting full (rx, ry, rz) & scale motion."""
    cam = np.asarray(camera_pos, dtype=np.float64)
    tgt = np.asarray(look_at, dtype=np.float64)
    fwd = tgt - cam
    fwd /= np.linalg.norm(fwd) + 1e-12
    up_ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    right = np.cross(fwd, up_ref)
    right /= np.linalg.norm(right) + 1e-12
    up = np.cross(right, fwd)

    aspect = width / float(height)
    tan_half = math.tan(math.radians(fov_deg) * 0.5)
    xs = (2.0 * (np.arange(width) + 0.5) / width - 1.0) * aspect * tan_half
    ys = (1.0 - 2.0 * (np.arange(height) + 0.5) / height) * tan_half
    gx, gy = np.meshgrid(xs, ys)
    dirs = fwd[None, None, :] + gx[:, :, None] * right[None, None, :] + gy[:, :, None] * up[None, None, :]
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True) + 1e-12

    zbuf = np.full((height, width), 1e9, dtype=np.float64)
    img = np.full((height, width, 3), 18.0, dtype=np.float64)
    light_dir = np.array([0.48, 0.72, 0.50], dtype=np.float64)
    light_dir /= np.linalg.norm(light_dir)

    phase = (t_sec / 6.0) * 2.0 * math.pi
    for prim in primitives:
        pos = np.asarray(prim.get("pos", [0.0, 0.5, 0.0]), dtype=np.float64).copy()
        pivot = np.asarray(prim.get("pivot", [0.0, 0.0, 0.0]), dtype=np.float64)
        anim = prim.get("anim", "none")
        rx = ry = rz = 0.0
        scale = 1.0
        if anim == "orbit":
            ry = phase
        elif anim == "pendulum":
            rz = math.sin(phase) * 0.45
        elif anim == "hinge":
            rx = (1.0 - math.cos(phase)) * 0.55
        elif anim == "breathe":
            scale = 1.0 + 0.18 * math.sin(phase)

        if anim in ("orbit", "pendulum", "hinge"):
            rot = _euler_xyz_matrix(rx, ry, rz)
            pos = pivot + rot @ (pos - pivot)

        radius = float(prim.get("radius", 0.5)) * scale
        color = np.asarray(prim.get("color", [180.0, 200.0, 240.0]), dtype=np.float64)

        oc = cam[None, None, :] - pos[None, None, :]
        b = np.sum(oc * dirs, axis=-1)
        c = np.sum(oc * oc, axis=-1) - radius * radius
        disc = b * b - c
        hit = disc > 0.0
        if not np.any(hit):
            continue
        t_hit = np.where(hit, -b - np.sqrt(np.maximum(0.0, disc)), 1e9)
        closer = hit & (t_hit > 0.05) & (t_hit < zbuf)
        if not np.any(closer):
            continue
        zbuf = np.where(closer, t_hit, zbuf)
        hit_pts = cam[None, None, :] + t_hit[:, :, None] * dirs
        normals = (hit_pts - pos[None, None, :]) / max(1e-9, radius)
        ndotl = np.clip(np.sum(normals * light_dir[None, None, :], axis=-1), 0.0, 1.0)
        shaded = color[None, None, :] * (0.18 + 0.82 * ndotl[:, :, None])
        img = np.where(closer[:, :, None], shaded, img)

    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def verify_scene_zbuffer_and_motion(scene_spec: dict[str, Any]) -> dict[str, Any]:
    """Audit room bounds, floor clearance, dual 16:9/9:16 visibility, and t=0->1.5 motion delta."""
    prims = scene_spec.get("primitives") or []
    floor_y = float(scene_spec.get("floor_y", 0.0))
    room_bounds = scene_spec.get("room_bounds")  # ((xmin,ymin,zmin), (xmax,ymax,zmax))
    cam_16_9 = tuple(scene_spec.get("camera_16_9", (0.0, 1.8, 4.2)))
    cam_9_16 = tuple(scene_spec.get("camera_9_16", (0.0, 2.2, 6.2)))
    look_at = tuple(scene_spec.get("look_at", (0.0, 0.9, 0.0)))

    issues: list[str] = []
    if room_bounds is not None:
        lo, hi = room_bounds
        for cname, cpos in (("16:9", cam_16_9), ("9:16", cam_9_16)):
            if not (lo[0] < cpos[0] < hi[0] and lo[1] < cpos[1] < hi[1] and lo[2] < cpos[2] < hi[2]):
                issues.append(f"camera_{cname}_outside_room_bounds")

    for idx, p in enumerate(prims):
        py = float(p.get("pos", [0.0, 0.5, 0.0])[1])
        pr = float(p.get("radius", 0.5))
        if py - pr < floor_y - 1e-3:
            issues.append(f"primitive_{idx}_clips_floor")

    f0_h = render_analytical_zbuffer(prims, cam_16_9, look_at, width=64, height=36, t_sec=0.0)
    f1_h = render_analytical_zbuffer(prims, cam_16_9, look_at, width=64, height=36, t_sec=1.5)
    f0_v = render_analytical_zbuffer(prims, cam_9_16, look_at, width=36, height=64, t_sec=0.0)

    lum_std_h = float(np.std(f0_h.astype(np.float64)))
    lum_std_v = float(np.std(f0_v.astype(np.float64)))
    motion_delta = float(np.mean(np.abs(f1_h.astype(np.float64) - f0_h.astype(np.float64))))

    if lum_std_h < 3.0:
        issues.append("blank_or_occluded_16_9_frame")
    if lum_std_v < 3.0:
        issues.append("blank_or_occluded_9_16_frame")
    if scene_spec.get("require_animation", True) and motion_delta < 0.25:
        issues.append("zero_frame_to_frame_motion_delta")

    return {
        "ok": len(issues) == 0,
        "lum_std_16_9": round(lum_std_h, 3),
        "lum_std_9_16": round(lum_std_v, 3),
        "motion_delta": round(motion_delta, 3),
        "issues": issues,
    }


def _point_in_convex_polygon_margin(pt: tuple[float, float], poly: list[tuple[float, float]]) -> float:
    """Signed inward edge distance (> 0 means strictly inside CCW convex support polygon)."""
    px, pz = pt
    min_dist = float("inf")
    n = len(poly)
    for i in range(n):
        x1, z1 = poly[i]
        x2, z2 = poly[(i + 1) % n]
        ex, ez = x2 - x1, z2 - z1
        elen = math.hypot(ex, ez)
        if elen < 1e-9:
            continue
        signed = (ex * (pz - z1) - ez * (px - x1)) / elen
        min_dist = min(min_dist, signed)
    return min_dist


def verify_flatpack_unfold_and_com(spec: dict[str, Any]) -> dict[str, Any]:
    """Verify 2D unfolded sheet boxes do not overlap and 3D CoM projects inside base polygon."""
    sheet_w, sheet_h = spec["sheet_mm"]
    panels = spec["panels_2d_mm"]  # list of (x0, y0, x1, y1)
    masses_3d = spec["masses_3d_mm"]  # list of {"pos": [x,y,z], "mass": m}
    base_poly = [tuple(p) for p in spec["base_polygon_xz_mm"]]

    issues: list[str] = []
    for i, (ax0, ay0, ax1, ay1) in enumerate(panels):
        if ax0 < 0 or ay0 < 0 or ax1 > sheet_w or ay1 > sheet_h or ax1 <= ax0 or ay1 <= ay0:
            issues.append(f"panel_{i}_out_of_sheet_bounds")
        for j in range(i + 1, len(panels)):
            bx0, by0, bx1, by1 = panels[j]
            ox = min(ax1, bx1) - max(ax0, bx0)
            oy = min(ay1, by1) - max(ay0, by0)
            if ox > 1e-3 and oy > 1e-3:
                issues.append(f"panel_{i}_{j}_2d_overlap")

    tot_m = sum(float(m["mass"]) for m in masses_3d)
    com_x = sum(float(m["pos"][0]) * float(m["mass"]) for m in masses_3d) / max(1e-9, tot_m)
    com_z = sum(float(m["pos"][2]) * float(m["mass"]) for m in masses_3d) / max(1e-9, tot_m)
    margin_mm = _point_in_convex_polygon_margin((com_x, com_z), base_poly)
    if margin_mm < float(spec.get("min_com_margin_mm", 10.0)):
        issues.append(f"com_unstable_margin_mm:{margin_mm:.2f}")

    return {"ok": len(issues) == 0, "com_margin_mm": round(margin_mm, 2), "issues": issues}


def compute_step6_efficiency_delta(
    base_runs: list[dict[str, Any]], tuned_runs: list[dict[str, Any]]
) -> dict[str, Any]:
    """Compute official Judge Step-6 output-token & wall-clock efficiency gains at >= accuracy."""
    b_acc = sum(1 for r in base_runs if r["passed"]) / max(1, len(base_runs))
    t_acc = sum(1 for r in tuned_runs if r["passed"]) / max(1, len(tuned_runs))
    b_tok = sum(int(r["output_tokens"]) for r in base_runs) / max(1, len(base_runs))
    t_tok = sum(int(r["output_tokens"]) for r in tuned_runs) / max(1, len(tuned_runs))
    b_ms = sum(float(r["latency_ms"]) for r in base_runs) / max(1, len(base_runs))
    t_ms = sum(float(r["latency_ms"]) for r in tuned_runs) / max(1, len(tuned_runs))
    return {
        "step6_valid": t_acc >= b_acc and t_tok < b_tok,
        "accuracy_delta_pp": round((t_acc - b_acc) * 100.0, 2),
        "token_compression_x": round(b_tok / max(1.0, t_tok), 2),
        "latency_speedup_x": round(b_ms / max(1e-3, t_ms), 2),
    }


def _selftest() -> int:
    good_scene = {
        "floor_y": 0.0,
        "room_bounds": ((-4.0, 0.0, -4.0), (4.0, 4.0, 8.0)),
        "camera_16_9": (0.0, 1.8, 4.2),
        "camera_9_16": (0.0, 2.2, 6.2),
        "look_at": (0.0, 1.0, 0.0),
        "primitives": [
            {
                "pos": [-0.6, 1.2, 0.0],
                "pivot": [0.0, 1.2, 0.0],
                "radius": 0.45,
                "color": [80, 180, 250],
                "anim": "pendulum",
            },
            {
                "pos": [0.6, 0.6, 0.0],
                "pivot": [0.0, 0.6, 0.0],
                "radius": 0.40,
                "color": [240, 160, 90],
                "anim": "orbit",
            },
        ],
    }
    res_good = verify_scene_zbuffer_and_motion(good_scene)
    assert res_good["ok"] is True and res_good["motion_delta"] > 0.25

    frozen_outside = dict(
        good_scene, camera_16_9=(0.0, 1.8, 12.0), primitives=[{"pos": [0.0, 1.0, 0.0], "radius": 0.45, "anim": "none"}]
    )
    res_bad = verify_scene_zbuffer_and_motion(frozen_outside)
    assert res_bad["ok"] is False and "camera_16:9_outside_room_bounds" in res_bad["issues"]

    fp_ok = verify_flatpack_unfold_and_com(
        {
            "sheet_mm": (215.9, 279.4),
            "panels_2d_mm": [(10, 10, 100, 120), (105, 10, 200, 120)],
            "masses_3d_mm": [{"pos": [50, 40, 50], "mass": 1.0}, {"pos": [60, 80, 55], "mass": 1.5}],
            "base_polygon_xz_mm": [(0, 0), (120, 0), (120, 120), (0, 120)],
        }
    )
    assert fp_ok["ok"] is True

    eff = compute_step6_efficiency_delta(
        [{"passed": False, "output_tokens": 1480, "latency_ms": 9200.0}],
        [{"passed": True, "output_tokens": 210, "latency_ms": 1350.0}],
    )
    assert eff["step6_valid"] is True and eff["token_compression_x"] > 6.0
    sys.stdout.write(json.dumps({"selftest": "PASS", "zbuffer": res_good, "step6": eff}) + "\n")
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
