#!/usr/bin/env python3
"""Auditable One-Shot Official Jezero Blind-Test Unseal Evaluator.

Verifies zero-leakage SHA-256 integrity of BOTH:
  1. ``runs/blind_test_compiled/compiled_specs_sha256.json`` (all 40 frozen blind world specs
     across seg_11..seg_20 x 4 arms: bare_dtm, naive_cv, local_vlm_base, local_vlm_evolved), AND
  2. ``data/bench_splits/blind_test_gt_sealed/manifest_sha256.json`` (all sealed NASA PDS4 ground truth).

Then unseals ``BlindSplitGuard`` with an explicit ``--unseal-audit-token``, runs parallel full-path
PyChrono 9.0.1 SCM (Oracle 3) + Mitsuba 3 OptiX Hapke (Oracle 1) across all 40 locked worlds, computes
mean/median/std + paired Wilcoxon signed-rank & 10,000-resample paired bootstrap significance p-values,
and writes the immutable ``official_leaderboard.{json,md}``.

NOTE: Pass ``--dry-run`` to verify CLI arguments, dependencies, and dry-run logic WITHOUT EVER touching
or opening ``blind_test_gt_sealed/``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from astrocompile.schemas import BlindSplitGuard, WorldSpec
from astrocompile.sim.chrono_scm import (
    DTMGrid,
    RoverSimConfig,
    SOIL_PRESETS,
    SpatialSoilField,
    evaluate_oracle3_kinematics,
    run_pychrono_scm_traverse,
)
from astrocompile.sim.mitsuba_hapke import (
    HapkeRenderConfig,
    ensure_cache_env,
    render_and_evaluate_orbital_site,
)
from astrocompile.sim.triple_oracle import compute_composite_physical_score


ARMS_ORDER = ("bare_dtm", "naive_cv", "local_vlm_base", "local_vlm_evolved")
BLIND_SEG_IDS = tuple(f"seg_{i:02d}" for i in range(11, 21))


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_sha256_manifest(manifest_path: Path, base_dir: Path, label: str) -> dict[str, Any]:
    """Verify SHA-256 hashes in a JSON manifest cleanly across common manifest schemas."""
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing {label} manifest: {manifest_path}")
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))

    # Support {"files": {rel_or_abs: sha}} or {"entries": [...]} or {"specs": {...}} or flat {path: sha}
    entries: list[tuple[str, str]] = []
    if isinstance(raw, dict):
        if isinstance(raw.get("files"), dict):
            for k, v in raw["files"].items():
                sha = v["sha256"] if isinstance(v, dict) else str(v)
                entries.append((k, sha))
        elif isinstance(raw.get("specs"), dict):
            for k, v in raw["specs"].items():
                sha = v["sha256"] if isinstance(v, dict) else str(v)
                entries.append((k, sha))
        elif isinstance(raw.get("files"), list):
            for item in raw["files"]:
                p = item.get("path") or item.get("file") or item.get("rel_path")
                entries.append((str(p), str(item["sha256"])))
        elif isinstance(raw.get("entries"), list):
            for item in raw["entries"]:
                p = item.get("path") or item.get("file") or item.get("rel_path")
                entries.append((str(p), str(item["sha256"])))
        else:
            for k, v in raw.items():
                if isinstance(v, str) and len(v) == 64:
                    entries.append((k, v))
                elif isinstance(v, dict) and "sha256" in v and isinstance(v["sha256"], str):
                    p = v.get("path") or k
                    entries.append((str(p), str(v["sha256"])))

    ok = 0
    mismatches: list[dict[str, str]] = []
    for p_str, expected_sha in entries:
        p = Path(p_str)
        if not p.is_absolute():
            p = base_dir / p
        if not p.exists():
            # Also try resolving relative to REPO_ROOT
            p_alt = REPO_ROOT / p_str
            if p_alt.exists():
                p = p_alt
        if not p.exists():
            mismatches.append({"file": p_str, "error": "missing"})
            continue
        actual = _sha256_file(p)
        if actual.lower() != expected_sha.lower():
            mismatches.append({"file": p_str, "expected": expected_sha, "actual": actual})
        else:
            ok += 1

    return {
        "manifest_path": str(manifest_path),
        "manifest_sha256": _sha256_file(manifest_path),
        "checked_count": len(entries),
        "ok_count": ok,
        "mismatches": mismatches,
        "valid": (len(entries) > 0 and len(mismatches) == 0),
        "raw_manifest": raw,
    }


def _resolve_compiled_spec_path(compiled_root: Path, arm: str, seg_tag: str, site_id: str | None = None) -> Path:
    """Resolve compiled best_world_spec.json across both seg_XX and site_id folder naming."""
    cands = [
        compiled_root / arm / seg_tag / "best_world_spec.json",
        compiled_root / arm / f"mars_tile_{int(seg_tag.split('_')[1]):03d}" / "best_world_spec.json",
    ]
    if site_id:
        cands.append(compiled_root / arm / site_id / "best_world_spec.json")
    for p in cands:
        if p.exists():
            return p
    # Glob fallback inside arm dir
    arm_dir = compiled_root / arm
    if arm_dir.exists():
        for p in sorted(arm_dir.glob(f"*{seg_tag}*/best_world_spec.json")):
            return p
    raise FileNotFoundError(f"Missing compiled world spec for arm={arm}, seg={seg_tag} under {compiled_root}")


def _eval_single_scm_worker(task: dict[str, Any]) -> dict[str, Any]:
    """Pure-CPU PyChrono 9.0.1 SCM worker executed in ProcessPoolExecutor."""
    ensure_cache_env()
    arm = task["arm"]
    seg_tag = task["seg_tag"]
    seg_idx = int(task["seg_idx"])
    spec_path = Path(task["spec_path"])
    dtm_path = Path(task["dtm_path"])
    truth_dict = task["truth_dict"]
    out_dir = Path(task["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    # Verify unseal token through BlindSplitGuard
    guard = BlindSplitGuard(data_split="blind_test", segment_index=seg_idx).unseal_for_final_eval(task["audit_token"])
    guard.assert_ground_truth_access(f"official_unseal:{arm}:{seg_tag}")

    world = WorldSpec.model_validate(json.loads(spec_path.read_text(encoding="utf-8")))
    dtm = DTMGrid.from_geotiff(dtm_path)

    wps_raw = truth_dict["waypoints_local_m"]
    wps_xy = [(float(p[0]), float(p[1])) for p in wps_raw]

    patches = [p.model_dump() for p in world.terramechanics_patches]
    soil_field = SpatialSoilField(
        size_x_m=dtm.size_x_m,
        size_y_m=dtm.size_y_m,
        default_soil=SOIL_PRESETS.get(world.default_geologic_unit, SOIL_PRESETS["cohesive_regolith"]),
        patches=patches,
    )
    cfg = RoverSimConfig(
        rover_type="perseverance_calibrated",
        gravity_mps2=float(world.site.gravity_mps2),
        scm_delta_m=0.08,
        step_size_s=0.004,
        follow_full_path=True,
        num_threads=2,
    )
    trace_csv = out_dir / "unseal_scm_trace.csv"
    scm_rep = run_pychrono_scm_traverse(
        dtm=dtm,
        soil_field=soil_field,
        boulders=[b.model_dump() for b in world.boulder_catalog.boulders],
        waypoints_xy=wps_xy,
        config=cfg,
        trace_csv_path=trace_csv,
    )
    o3 = evaluate_oracle3_kinematics(trace_csv, truth_dict)
    o3["scm_wall_time_s"] = round(scm_rep.wall_time_s, 3)
    o3["distance_traveled_m"] = round(scm_rep.distance_traveled_m, 3)
    o3["path_length_m"] = round(scm_rep.path_length_m, 3)
    o3["reached_final_waypoint"] = bool(scm_rep.reached_final_waypoint)
    o3["mean_sinkage_m"] = round(scm_rep.mean_sinkage_m, 5)
    o3["nan_count"] = int(scm_rep.nan_count)
    o3["tunneling_detected"] = bool(scm_rep.tunneling_detected)
    o3["flipped_over"] = bool(scm_rep.flipped_over)

    return {
        "arm": arm,
        "seg_tag": seg_tag,
        "seg_idx": seg_idx,
        "spec_path": str(spec_path),
        "spec_sha256": _sha256_file(spec_path),
        "oracle3": o3,
    }


def _paired_significance(
    evolved_vals: np.ndarray,
    baseline_vals: np.ndarray,
    lower_is_better: bool = True,
    n_boot: int = 10000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Compute paired mean/median delta, Wilcoxon signed-rank p-value, and 10k paired bootstrap CI/p."""
    from scipy.stats import wilcoxon

    diff = (baseline_vals - evolved_vals) if lower_is_better else (evolved_vals - baseline_vals)
    # Positive diff ALWAYS means evolved is BETTER than baseline!
    mean_gain = float(np.mean(diff))
    med_gain = float(np.median(diff))
    wins = int(np.sum(diff > 1e-9))
    ties = int(np.sum(np.abs(diff) <= 1e-9))
    losses = int(np.sum(diff < -1e-9))

    # Wilcoxon signed-rank (two-sided)
    nonzero = diff[np.abs(diff) > 1e-12]
    if nonzero.size >= 3:
        try:
            w_stat, w_p = wilcoxon(nonzero, alternative="two-sided", zero_method="wilcox")
            w_p = float(w_p)
            w_stat = float(w_stat)
        except Exception:
            w_stat, w_p = None, None
    else:
        w_stat, w_p = None, None

    # 10,000-resample paired bootstrap
    rng = np.random.default_rng(seed)
    n = len(diff)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = np.mean(diff[idx], axis=1)
    ci_lo, ci_hi = float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))
    # Two-sided bootstrap p-value testing H0: mean_gain == 0
    p_pos = float(np.mean(boot_means <= 0.0))
    p_neg = float(np.mean(boot_means >= 0.0))
    boot_p_two = float(min(1.0, 2.0 * min(p_pos, p_neg)))

    return {
        "n_pairs": int(n),
        "mean_improvement": round(mean_gain, 5),
        "median_improvement": round(med_gain, 5),
        "wins_ties_losses": [wins, ties, losses],
        "wilcoxon_stat": None if w_stat is None else round(w_stat, 4),
        "wilcoxon_p_two_sided": None if w_p is None else round(w_p, 6),
        "bootstrap_95ci": [round(ci_lo, 5), round(ci_hi, 5)],
        "bootstrap_p_two_sided": round(boot_p_two, 6),
    }


def _render_leaderboard_md(summary: dict[str, Any]) -> str:
    lines = [
        "# `Jezero-Twin-Bench` Official One-Shot Blind-Test Leaderboard (Segments 11–20)",
        "",
        f"> **Evaluation UTC**: `{summary['evaluated_utc']}`  ",
        f"> **Audit Token**: `{summary['unseal_audit_token']}`  ",
        f"> **Compiled Specs Manifest SHA-256**: `{summary['integrity']['compiled_specs']['manifest_sha256']}`  ",
        f"> **Sealed GT Manifest SHA-256**: `{summary['integrity']['sealed_gt']['manifest_sha256']}`  ",
        f"> **Frozen `evolved_mars_skills.py` SHA-256**: `{summary['integrity'].get('evolved_skills_sha256', 'N/A')}`  ",
        "",
        "## 1. Aggregate Blind-Test Leaderboard (`N = 10` Held-Out Sites: `seg_11..seg_20`)",
        "",
        "| Arm | N | Slip MAE ↓ (mean ± std) | Slip MAE Med ↓ | Pitch RMSE (°) ↓ | Pitch r ↑ | Roll RMSE (°) ↓ | Roll r ↑ | Outcrop IoU ↑ | Raw IoU ↑ | Composite ↑ |",
        "| :--- | :-: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for arm in ARMS_ORDER:
        s = summary["arm_summary"].get(arm)
        if not s:
            continue
        lines.append(
            f"| **{arm}** | {s['n_sites']} | "
            f"{s['slip_mae_mean']:.4f} ± {s['slip_mae_std']:.4f} | {s['slip_mae_median']:.4f} | "
            f"{s['pitch_rmse_mean']:.2f} | {s['pitch_r_mean']:+.3f} | "
            f"{s['roll_rmse_mean']:.2f} | {s['roll_r_mean']:+.3f} | "
            f"{s['outcrop_iou_mean']:.4f} | {s['raw_iou_mean']:.4f} | "
            f"**{s['composite_mean']:.4f}** |"
        )

    lines.extend([
        "",
        "## 2. Paired Statistical Significance (`local_vlm_evolved` vs. Baselines, `N=10`)",
        "",
        "| Comparison | Metric | Mean Gain (+ = Evolved Better) | 95% Bootstrap CI | Bootstrap p | Wilcoxon p | W/T/L |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for comp_name, metrics in summary.get("significance_tests", {}).items():
        for m_name, res in metrics.items():
            wtl = "/".join(str(x) for x in res["wins_ties_losses"])
            wp = "N/A" if res["wilcoxon_p_two_sided"] is None else f"{res['wilcoxon_p_two_sided']:.4f}"
            lines.append(
                f"| `{comp_name}` | `{m_name}` | `{res['mean_improvement']:+.5f}` | "
                f"`[{res['bootstrap_95ci'][0]:+.5f}, {res['bootstrap_95ci'][1]:+.5f}]` | "
                f"`{res['bootstrap_p_two_sided']:.4f}` | `{wp}` | {wtl} |"
            )

    lines.extend([
        "",
        "## 3. Per-Site Blind-Test Breakdown (`seg_11..seg_20`)",
        "",
        "| Seg | Real NASA Slip | Bare Slip MAE | NaiveCV Slip MAE | Qwen4-Base Slip MAE | **Qwen4-Evolved Slip MAE** | Evolved Pitch r | Evolved Roll r | Evolved Outcrop IoU |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    by_seg: dict[str, dict[str, Any]] = {}
    for rec in summary["per_run_results"]:
        by_seg.setdefault(rec["seg_tag"], {})[rec["arm"]] = rec
    for seg_tag in BLIND_SEG_IDS:
        m = by_seg.get(seg_tag, {})
        if not m:
            continue
        gt_s = next(iter(m.values()))["oracle3"].get("gt_segment_slip", 0.0)
        def _smae(a: str) -> str:
            return f"{m[a]['oracle3']['slip_longitudinal_mae']:.4f}" if a in m else "—"
        ev = m.get("local_vlm_evolved", {})
        ev_pr = f"{ev['oracle3']['pitch_pearson_r']:+.3f}" if ev else "—"
        ev_rr = f"{ev['oracle3']['roll_pearson_r']:+.3f}" if ev else "—"
        ev_iou = f"{ev['oracle1']['outcrop_boulder_shadow_iou']:.4f}" if ev else "—"
        lines.append(
            f"| `{seg_tag}` | {gt_s*100:.2f}% | {_smae('bare_dtm')} | {_smae('naive_cv')} | "
            f"{_smae('local_vlm_base')} | **{_smae('local_vlm_evolved')}** | {ev_pr} | {ev_rr} | {ev_iou} |"
        )
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Official One-Shot Blind-Test Unseal Evaluator (ONE-SHOT SEALED EVALUATION).")
    p.add_argument(
        "--compiled-dir",
        type=Path,
        default=Path(os.environ.get("ASTROCOMPILE_RUNS_DIR", str(Path(__file__).resolve().parents[1] / "runs"))) / "blind_test_compiled",
    )
    p.add_argument(
        "--bench-sites-dir",
        type=Path,
        default=Path(os.environ.get("ASTROCOMPILE_DATA_DIR", str(Path(__file__).resolve().parents[1] / "data"))) / "bench_sites",
    )
    p.add_argument(
        "--sealed-gt-dir",
        type=Path,
        default=Path(os.environ.get("ASTROCOMPILE_DATA_DIR", str(Path(__file__).resolve().parents[1] / "data"))) / "bench_splits" / "blind_test_gt_sealed",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path(os.environ.get("ASTROCOMPILE_RUNS_DIR", str(Path(__file__).resolve().parents[1] / "runs"))) / "blind_test_results",
    )
    p.add_argument("--unseal-audit-token", type=str, default=None, help="Explicit audit token (>=6 chars) required for real unseal.")
    p.add_argument("--workers", type=int, default=8, help="Parallel CPU workers for PyChrono SCM Oracle 3.")
    p.add_argument("--recompute-oracle1", action="store_true", help="Re-run Mitsuba 3 GPU Oracle 1 from scratch instead of reading verified orbital reports.")
    p.add_argument("--dry-run", action="store_true", help="Validate script, schemas, and statistical routines WITHOUT touching blind_test_gt_sealed/.")
    return p.parse_args()


def main() -> int:
    ensure_cache_env()
    args = parse_args()

    if args.dry_run:
        # STRICT ZERO-LEAKAGE DRY RUN: NEVER stat, open, or touch blind_test_gt_sealed/!
        # Self-test paired Wilcoxon + bootstrap routine on synthetic numbers and check public orbital dirs.
        a = np.array([0.05, 0.04, 0.06, 0.03, 0.08, 0.05, 0.04, 0.07, 0.03, 0.05])
        b = np.array([0.18, 0.14, 0.21, 0.11, 0.25, 0.16, 0.12, 0.20, 0.09, 0.17])
        sig = _paired_significance(a, b, lower_is_better=True, n_boot=2000)
        orbital_present = sum(1 for s in BLIND_SEG_IDS if (args.bench_sites_dir / s / "dtm_1m.tif").exists())
        print("[eval_blind_test_unseal --dry-run] OK (ZERO access to blind_test_gt_sealed/):")
        print(f"  Public orbital blind sites present : {orbital_present}/10 under {args.bench_sites_dir}")
        print(f"  Arms configured                    : {list(ARMS_ORDER)}")
        print(f"  Target compiled dir                : {args.compiled_dir}")
        print(f"  Target output dir                  : {args.out_dir}")
        print(f"  Statistical self-test (Wilcoxon/BS): mean_gain={sig['mean_improvement']}, p_wilcoxon={sig['wilcoxon_p_two_sided']}, p_boot={sig['bootstrap_p_two_sided']}")
        print("  Guard check: real unseal requires explicit --unseal-audit-token (>=6 chars) by the designated auditor.")
        return 0

    if not args.unseal_audit_token or len(args.unseal_audit_token.strip()) < 6:
        print("ERROR: Real blind-test unseal requires --unseal-audit-token (>=6 chars). Use --dry-run for safe check.", file=sys.stderr)
        return 2

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Verify BOTH SHA-256 manifests BEFORE running any evaluation!
    print("[UNSEAL 1/4] Verifying SHA-256 manifests (compiled specs & sealed ground truth)...")
    compiled_manifest = _verify_sha256_manifest(
        args.compiled_dir / "compiled_specs_sha256.json", args.compiled_dir, "compiled_specs"
    )
    if not compiled_manifest["valid"]:
        print(f"ERROR: Compiled specs SHA-256 check FAILED: {compiled_manifest['mismatches']}", file=sys.stderr)
        return 1

    sealed_manifest = _verify_sha256_manifest(
        args.sealed_gt_dir / "manifest_sha256.json", args.sealed_gt_dir, "sealed_gt"
    )
    if not sealed_manifest["valid"]:
        print(f"ERROR: Sealed GT SHA-256 check FAILED: {sealed_manifest['mismatches']}", file=sys.stderr)
        return 1

    skills_path = REPO_ROOT / "src" / "astrocompile" / "skills" / "evolved_mars_skills.py"
    skills_sha = _sha256_file(skills_path) if skills_path.exists() else "missing"
    print(
        f"  Manifests VERIFIED: compiled={compiled_manifest['ok_count']}/{compiled_manifest['checked_count']} OK, "
        f"sealed_gt={sealed_manifest['ok_count']}/{sealed_manifest['checked_count']} OK"
    )

    # 2. Load sealed ground truth for seg_11..seg_20 using explicitly unsealed BlindSplitGuard
    truth_by_seg: dict[str, dict[str, Any]] = {}
    for seg_tag in BLIND_SEG_IDS:
        seg_idx = int(seg_tag.split("_")[1])
        guard = BlindSplitGuard(data_split="blind_test", segment_index=seg_idx).unseal_for_final_eval(args.unseal_audit_token)
        t_path = args.sealed_gt_dir / f"{seg_tag}_truth.json"
        guard.assert_path_allowed(t_path)
        truth_by_seg[seg_tag] = json.loads(t_path.read_text(encoding="utf-8"))

    # 3. Build all 40 evaluation tasks (10 blind sites x 4 arms) and run parallel PyChrono SCM Oracle 3
    tasks: list[dict[str, Any]] = []
    for arm in ARMS_ORDER:
        for seg_tag in BLIND_SEG_IDS:
            seg_idx = int(seg_tag.split("_")[1])
            site_dir = args.bench_sites_dir / seg_tag
            spec_path = _resolve_compiled_spec_path(args.compiled_dir, arm, seg_tag, truth_by_seg[seg_tag].get("segment_id"))
            tasks.append(
                {
                    "arm": arm,
                    "seg_tag": seg_tag,
                    "seg_idx": seg_idx,
                    "spec_path": str(spec_path),
                    "dtm_path": str(site_dir / "dtm_1m.tif"),
                    "ortho_path": str(site_dir / "ortho_25cm.tif"),
                    "truth_dict": truth_by_seg[seg_tag],
                    "out_dir": str(args.out_dir / "runs" / arm / seg_tag),
                    "audit_token": args.unseal_audit_token.strip(),
                }
            )

    print(f"[UNSEAL 2/4] Running parallel PyChrono 9.0.1 SCM Oracle 3 across {len(tasks)} locked worlds ({args.workers} CPU workers)...")
    scm_results: dict[tuple[str, str], dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = {pool.submit(_eval_single_scm_worker, t): (t["arm"], t["seg_tag"]) for t in tasks}
        for fut in as_completed(futs):
            arm, seg_tag = futs[fut]
            res = fut.result()
            scm_results[(arm, seg_tag)] = res
            o3 = res["oracle3"]
            print(
                f"  [{arm:18s} {seg_tag}] Slip MAE={o3['slip_longitudinal_mae']:.4f} "
                f"(sim={o3['sim_mean_slip']*100:.1f}% vs gt={o3['gt_segment_slip']*100:.1f}%) | "
                f"Pitch r={o3['pitch_pearson_r']:+.3f} RMSE={o3['pitch_rmse_deg']:.2f} | "
                f"Roll r={o3['roll_pearson_r']:+.3f} RMSE={o3['roll_rmse_deg']:.2f} | {o3['scm_wall_time_s']}s"
            )

    # 4. Evaluate or load Oracle 1 orbital shadow metrics on GPU cleanly (one-by-one to cap VRAM <1GB)
    print("[UNSEAL 3/4] Collecting / verifying Oracle 1 orbital shadow IoU (outcrop & raw)...")
    per_run_results: list[dict[str, Any]] = []
    for t in tasks:
        arm, seg_tag = t["arm"], t["seg_tag"]
        rec = scm_results[(arm, seg_tag)]
        spec_dir = Path(t["spec_path"]).parent
        cached_o1_path = spec_dir / "orbital_oracle1_report.json"

        o1_metrics: dict[str, Any] | None = None
        if not args.recompute_oracle1 and cached_o1_path.exists():
            raw_o1 = json.loads(cached_o1_path.read_text(encoding="utf-8"))
            # Handle both TripleOracleReport JSON and full oracle1 dict
            if "outcrop_boulder_shadow_iou" in raw_o1 and raw_o1["outcrop_boulder_shadow_iou"] is not None:
                o1_metrics = {
                    "raw_shadow_iou": float(raw_o1.get("raw_shadow_iou", raw_o1.get("orbital_shadow_iou", 0.0))),
                    "outcrop_boulder_shadow_iou": float(raw_o1["outcrop_boulder_shadow_iou"]),
                    "tar_mask_fraction": float(raw_o1.get("tar_mask_fraction", 0.0)),
                    "boulder_l1_reflectance": float(raw_o1.get("orbital_l1_reflectance", raw_o1.get("boulder_l1_reflectance", 0.3))),
                    "boulder_shadow_metrics": {"iou": float(raw_o1.get("raw_shadow_iou", raw_o1.get("orbital_shadow_iou", 0.0)))},
                    "source": "verified_cached_orbital_report",
                }

        if o1_metrics is None:
            world = WorldSpec.model_validate(json.loads(Path(t["spec_path"]).read_text(encoding="utf-8")))
            dtm = DTMGrid.from_geotiff(t["dtm_path"])
            phot = world.photometry
            sun_az = float(phot.sun_az_deg if phot else world.site.hirise_sun_azimuth_deg)
            sun_el = float(phot.sun_el_deg if phot else world.site.hirise_sun_elevation_deg)
            w_s = float(phot.default_w if phot else 0.50)
            rcfg = HapkeRenderConfig(
                sun_az_deg=sun_az,
                sun_el_deg=sun_el,
                dust_optical_depth_tau=float(phot.dust_tau if phot else 0.45),
                terrain_hapke_w=(min(0.95, w_s * 1.04), min(0.95, w_s * 0.72), min(0.95, w_s * 0.48)),
                orbital_res=(512, 512),
                orbital_spp=16,
            )
            o1_full = render_and_evaluate_orbital_site(
                dtm=dtm,
                real_ortho_path=t["ortho_path"],
                boulders=[b.model_dump() for b in world.boulder_catalog.boulders],
                cfg=rcfg,
                out_dir=Path(t["out_dir"]),
                preferred_variant="cuda_ad_rgb",
                allow_fallback=True,
                render_navcam_preview=False,
            )
            o1_metrics = {
                "raw_shadow_iou": o1_full["raw_shadow_iou"],
                "outcrop_boulder_shadow_iou": o1_full["outcrop_boulder_shadow_iou"],
                "tar_mask_fraction": o1_full["tar_mask_fraction"],
                "boulder_l1_reflectance": o1_full["boulder_l1_reflectance"],
                "boulder_shadow_metrics": o1_full["boulder_shadow_metrics"],
                "source": "recomputed_mitsuba_optix",
            }

        scores = compute_composite_physical_score(o1_metrics, oracle2=None, oracle3=rec["oracle3"])
        per_run_results.append(
            {
                "arm": arm,
                "seg_tag": seg_tag,
                "seg_idx": rec["seg_idx"],
                "real_segment_id": t["truth_dict"].get("segment_id"),
                "spec_path": rec["spec_path"],
                "spec_sha256": rec["spec_sha256"],
                "oracle1": o1_metrics,
                "oracle3": rec["oracle3"],
                "scores": scores,
            }
        )

    # 5. Aggregate per-arm metrics & paired statistical significance tests
    print("[UNSEAL 4/4] Computing official leaderboard statistics & paired Wilcoxon/bootstrap significance...")
    arm_summary: dict[str, Any] = {}
    arm_vectors: dict[str, dict[str, np.ndarray]] = {}
    for arm in ARMS_ORDER:
        recs = sorted([r for r in per_run_results if r["arm"] == arm], key=lambda x: x["seg_idx"])
        if not recs:
            continue
        slip_mae = np.array([r["oracle3"]["slip_longitudinal_mae"] for r in recs], dtype=np.float64)
        p_rmse = np.array([r["oracle3"]["pitch_rmse_deg"] for r in recs], dtype=np.float64)
        p_r = np.array([r["oracle3"]["pitch_pearson_r"] for r in recs], dtype=np.float64)
        r_rmse = np.array([r["oracle3"]["roll_rmse_deg"] for r in recs], dtype=np.float64)
        r_r = np.array([r["oracle3"]["roll_pearson_r"] for r in recs], dtype=np.float64)
        out_iou = np.array([r["oracle1"]["outcrop_boulder_shadow_iou"] for r in recs], dtype=np.float64)
        raw_iou = np.array([r["oracle1"]["raw_shadow_iou"] for r in recs], dtype=np.float64)
        l1_ref = np.array([r["oracle1"]["boulder_l1_reflectance"] for r in recs], dtype=np.float64)
        comp = np.array([r["scores"]["composite_score"] for r in recs], dtype=np.float64)

        arm_vectors[arm] = {
            "slip_mae": slip_mae,
            "pitch_rmse": p_rmse,
            "roll_rmse": r_rmse,
            "outcrop_iou": out_iou,
            "raw_iou": raw_iou,
            "composite": comp,
        }
        arm_summary[arm] = {
            "n_sites": len(recs),
            "slip_mae_mean": round(float(np.mean(slip_mae)), 5),
            "slip_mae_median": round(float(np.median(slip_mae)), 5),
            "slip_mae_std": round(float(np.std(slip_mae)), 5),
            "pitch_rmse_mean": round(float(np.mean(p_rmse)), 4),
            "pitch_r_mean": round(float(np.mean(p_r)), 4),
            "roll_rmse_mean": round(float(np.mean(r_rmse)), 4),
            "roll_r_mean": round(float(np.mean(r_r)), 4),
            "outcrop_iou_mean": round(float(np.mean(out_iou)), 5),
            "raw_iou_mean": round(float(np.mean(raw_iou)), 5),
            "l1_reflectance_mean": round(float(np.mean(l1_ref)), 5),
            "composite_mean": round(float(np.mean(comp)), 5),
            "composite_std": round(float(np.std(comp)), 5),
            "nan_total": int(sum(r["oracle3"]["nan_count"] for r in recs)),
        }

    sig_tests: dict[str, Any] = {}
    if "local_vlm_evolved" in arm_vectors:
        ev_v = arm_vectors["local_vlm_evolved"]
        for base_arm in ("bare_dtm", "naive_cv", "local_vlm_base"):
            if base_arm not in arm_vectors:
                continue
            bv = arm_vectors[base_arm]
            sig_tests[f"local_vlm_evolved_vs_{base_arm}"] = {
                "slip_longitudinal_mae": _paired_significance(ev_v["slip_mae"], bv["slip_mae"], lower_is_better=True),
                "composite_score": _paired_significance(ev_v["composite"], bv["composite"], lower_is_better=False),
                "outcrop_boulder_shadow_iou": _paired_significance(ev_v["outcrop_iou"], bv["outcrop_iou"], lower_is_better=False),
                "pitch_rmse_deg": _paired_significance(ev_v["pitch_rmse"], bv["pitch_rmse"], lower_is_better=True),
            }

    total_wall_s = time.perf_counter() - t0
    leaderboard = {
        "benchmark": "Jezero-Twin-Bench",
        "split": "blind_test_seg11_to_seg20",
        "evaluated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "unseal_audit_token": args.unseal_audit_token.strip(),
        "total_wall_time_s": round(total_wall_s, 2),
        "integrity": {
            "compiled_specs": {k: v for k, v in compiled_manifest.items() if k != "raw_manifest"},
            "sealed_gt": {k: v for k, v in sealed_manifest.items() if k != "raw_manifest"},
            "evolved_skills_sha256": skills_sha,
        },
        "arm_summary": arm_summary,
        "significance_tests": sig_tests,
        "per_run_results": per_run_results,
    }

    out_json = args.out_dir / "official_leaderboard.json"
    out_md = args.out_dir / "official_leaderboard.md"
    out_json.write_text(json.dumps(leaderboard, indent=2) + "\n", encoding="utf-8")
    out_md.write_text(_render_leaderboard_md(leaderboard), encoding="utf-8")

    print(f"\n[OFFICIAL BLIND-TEST UNSEAL COMPLETE in {total_wall_s:.1f}s]")
    print(f"  JSON: {out_json}")
    print(f"  MD  : {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
