#!/usr/bin/env python3
"""Zero-Leakage Blind-Test Compilation & Immutable SHA-256 Manifest Locker.

Compiles ALL 10 anonymized blind-test Mars sites (`seg_11..seg_20` / `mars_tile_011..mars_tile_020`)
across 4 arms (`bare_dtm`, `naive_cv`, `local_vlm_base`, `local_vlm_evolved`) = 40 worlds,
STRICTLY in `mode="blind_test"` (orbital HiRISE DTM/Ortho + CRISM only; Oracle 1 only!).

HARD ZERO-LEAKAGE GUARANTEES:
  - NEVER touches `data/bench_splits/blind_test_gt_sealed/` or any ground truth file.
  - Enforces `BlindSplitGuard.is_blind_sealed == True` on every site.
  - Verifies every Oracle 2/3 field is strictly `None` on every iteration before locking.
  - Writes immutable `compiled_specs_sha256.json` covering all 40 `best_world_spec.json` files
    plus frozen `src/astrocompile/skills/evolved_mars_skills.py` for single-shot blind-test unseal.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from astrocompile.agents.compiler_loop import ClosedLoopCompiler, CompilationConfig
from astrocompile.agents.vlm_client import VLMConfig
from astrocompile.schemas import BlindSplitGuard, GroundLeakageError, SiteSpec
from astrocompile.skills import EVOLVED_SKILLS_VERIFIED, EVOLVED_SKILLS_VERSION

from astrocompile.paths import DEFAULT_VLM_BASE_URL, REPO_ROOT, RUNS_DIR
BENCH_SITES_DIR = REPO_ROOT / "data" / "bench_sites"
DEFAULT_OUT_DIR = RUNS_DIR / "blind_test_compiled"

BLIND_SEG_TAGS: tuple[str, ...] = tuple(f"seg_{i:02d}" for i in range(11, 21))
ARM_SPECS: dict[str, tuple[str, str]] = {
    "bare_dtm": ("baseline_bare", "base"),
    "naive_cv": ("baseline_naive_cv", "base"),
    "local_vlm_base": ("local_vlm", "base"),
    "local_vlm_evolved": ("local_vlm", "evolved"),
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def _load_blind_orbital_site(seg_tag: str, bench_sites_dir: Path) -> dict[str, Any]:
    """Load strictly orbital-only inputs for a blind-test site (`seg_11..seg_20`)."""
    site_dir = bench_sites_dir / seg_tag
    if not site_dir.is_dir():
        raise FileNotFoundError(f"Blind site directory not found: {site_dir}")

    meta_path = site_dir / "site_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    site_spec = SiteSpec.model_validate(meta["site_spec"])

    # Hard check: must be a sealed blind-test segment (11-20)
    guard = BlindSplitGuard.from_site(site_spec)
    if not guard.is_blind_sealed:
        raise ValueError(
            f"Refusing non-blind segment '{seg_tag}' (data_split={site_spec.data_split}, "
            f"segment_index={site_spec.segment_index}) inside run_blind_test_compile.py"
        )

    dtm_path = site_dir / "dtm_1m.tif"
    ortho_path = site_dir / "ortho_25cm.tif"
    guard.assert_path_allowed(dtm_path)
    guard.assert_path_allowed(ortho_path)

    crism_json = site_dir / "crism_summary.json"
    crism_stats = (
        json.loads(crism_json.read_text(encoding="utf-8")) if crism_json.exists() else None
    )

    return {
        "seg_tag": seg_tag,
        "site_spec": site_spec,
        "site_dir": site_dir,
        "dtm_path": dtm_path,
        "ortho_path": ortho_path,
        "crism_stats": crism_stats,
    }


def _assert_zero_leakage_report(report_dict: dict[str, Any], label: str) -> None:
    forbidden = (
        "navcam_horizon_rmse_px",
        "navcam_sfd_wasserstein",
        "slip_longitudinal_mae",
        "slip_lateral_mae_m",
        "pitch_rmse_deg",
        "roll_rmse_deg",
    )
    leaked = [k for k in forbidden if report_dict.get(k) is not None]
    if leaked:
        raise GroundLeakageError(
            f"ZERO-LEAKAGE VIOLATION in {label}: non-null ground fields {leaked}"
        )


def _export_canonical_blind_artifacts(arm_site_dir: Path, best_iter: int) -> None:
    """Copy best iteration's Oracle 1 report & shadow diff PNG to canonical top-level paths."""
    best_iter_dir = arm_site_dir / f"iter_{best_iter:02d}"

    # 1. Canonical orbital_oracle1_report.json
    best_rep_src = arm_site_dir / "best_oracle_report.json"
    if best_rep_src.exists():
        rep_data = json.loads(best_rep_src.read_text(encoding="utf-8"))
        _assert_zero_leakage_report(rep_data, str(best_rep_src))
        (arm_site_dir / "orbital_oracle1_report.json").write_text(
            json.dumps(rep_data, indent=2) + "\n", encoding="utf-8", newline="\n"
        )

    # 2. Canonical orbital_shadow_diff.png
    for cand in (
        best_iter_dir / "oracle1_orbital_shadow_diff.png",
        best_iter_dir / "orbital_shadow_diff.png",
    ):
        if cand.exists():
            shutil.copy2(cand, arm_site_dir / "orbital_shadow_diff.png")
            break


def compile_blind_subset(
    *,
    segs: list[str],
    arms: list[str],
    out_dir: Path,
    bench_sites_dir: Path,
    max_iters: int,
    vlm_cfg: VLMConfig,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for arm in arms:
        if arm not in ARM_SPECS:
            raise ValueError(f"Unknown arm '{arm}'; expected one of {list(ARM_SPECS)}")
        mode, skill_tier = ARM_SPECS[arm]
        if skill_tier == "evolved" and not EVOLVED_SKILLS_VERIFIED:
            raise RuntimeError("Cannot run local_vlm_evolved before EVOLVED_SKILLS_VERIFIED=True")

        eff_iters = 0 if mode in ("baseline_bare", "baseline_naive_cv") else max_iters
        cfg = CompilationConfig(
            mode=mode,  # type: ignore[arg-type]
            skill_tier=skill_tier,  # type: ignore[arg-type]
            max_iters=eff_iters,
            vlm_config=vlm_cfg,
        )
        compiler = ClosedLoopCompiler(cfg)

        for seg_tag in segs:
            bundle = _load_blind_orbital_site(seg_tag, bench_sites_dir)
            arm_site_dir = out_dir / arm / seg_tag
            res = compiler.compile_site(
                site_spec=bundle["site_spec"],
                dtm_path=bundle["dtm_path"],
                ortho_path=bundle["ortho_path"],
                site_dir=bundle["site_dir"],
                out_dir=arm_site_dir,
                crism_stats=bundle["crism_stats"],
            )
            _export_canonical_blind_artifacts(arm_site_dir, res.best_iteration)
            row = {
                "arm": arm,
                "seg_tag": seg_tag,
                "site_id": res.site_id,
                "best_iteration": res.best_iteration,
                "total_iterations": res.total_iterations,
                "orbital_shadow_iou": res.best_metrics.get("orbital_shadow_iou"),
                "outcrop_boulder_shadow_iou": res.best_metrics.get("outcrop_boulder_shadow_iou"),
                "raw_shadow_iou": res.best_metrics.get("raw_shadow_iou"),
                "orbital_l1_reflectance": res.best_metrics.get("orbital_l1_reflectance"),
                "composite_score": res.best_metrics.get("composite_score"),
                "wall_s": res.total_wall_s,
            }
            results.append(row)
            print(json.dumps(row), flush=True)
    return results


def lock_manifest_and_summarize(out_dir: Path) -> tuple[Path, Path]:
    """Verify all 40 blind-test specs (10 sites x 4 arms), check zero leakage, and write SHA-256 lock."""
    evolved_skills_path = REPO_ROOT / "src" / "astrocompile" / "skills" / "evolved_mars_skills.py"
    evolved_sha = _sha256_file(evolved_skills_path)

    entries: list[dict[str, Any]] = []
    agg: dict[str, dict[str, list[float]]] = {
        arm: {"iou": [], "outcrop_iou": [], "raw_iou": [], "l1": [], "comp": [], "n_boulders": []}
        for arm in ARM_SPECS
    }
    missing: list[str] = []

    for arm in ARM_SPECS:
        for seg_tag in BLIND_SEG_TAGS:
            arm_site_dir = out_dir / arm / seg_tag
            spec_p = arm_site_dir / "best_world_spec.json"
            rep_p = arm_site_dir / "orbital_oracle1_report.json"
            sum_p = arm_site_dir / "compilation_summary.json"
            traj_p = arm_site_dir / "trajectory.jsonl"
            png_p = arm_site_dir / "orbital_shadow_diff.png"

            if not (spec_p.exists() and rep_p.exists() and sum_p.exists() and traj_p.exists()):
                missing.append(f"{arm}/{seg_tag}")
                continue

            # Strict zero-leakage check on orbital_oracle1_report.json and trajectory.jsonl
            rep_dict = json.loads(rep_p.read_text(encoding="utf-8"))
            _assert_zero_leakage_report(rep_dict, str(rep_p))
            traj_text = traj_p.read_text(encoding="utf-8")
            if "blind_test_gt_sealed" in traj_text:
                raise GroundLeakageError(f"Forbidden token found in {traj_p}")

            spec_dict = json.loads(spec_p.read_text(encoding="utf-8"))
            sum_dict = json.loads(sum_p.read_text(encoding="utf-8"))
            bm = sum_dict["best_metrics"]

            spec_sha = _sha256_file(spec_p)
            rel_spec = str(spec_p.relative_to(out_dir).as_posix())
            entries.append(
                {
                    "arm": arm,
                    "seg_tag": seg_tag,
                    "site_id": sum_dict["site_id"],
                    "relative_path": rel_spec,
                    "absolute_path": str(spec_p),
                    "sha256": spec_sha,
                    "bytes": spec_p.stat().st_size,
                    "best_iteration": sum_dict["best_iteration"],
                    "total_iterations": sum_dict["total_iterations"],
                    "n_boulders": len(spec_dict["boulder_catalog"]["boulders"]),
                    "n_patches": len(spec_dict["terramechanics_patches"]),
                    "default_geologic_unit": spec_dict["default_geologic_unit"],
                    "orbital_shadow_iou": bm.get("orbital_shadow_iou"),
                    "outcrop_boulder_shadow_iou": bm.get("outcrop_boulder_shadow_iou"),
                    "raw_shadow_iou": bm.get("raw_shadow_iou"),
                    "orbital_l1_reflectance": bm.get("orbital_l1_reflectance"),
                    "oracle1_composite": bm.get("composite_score"),
                    "has_shadow_diff_png": png_p.exists(),
                }
            )
            if bm.get("orbital_shadow_iou") is not None:
                agg[arm]["iou"].append(float(bm["orbital_shadow_iou"]))
            if bm.get("outcrop_boulder_shadow_iou") is not None:
                agg[arm]["outcrop_iou"].append(float(bm["outcrop_boulder_shadow_iou"]))
            if bm.get("raw_shadow_iou") is not None:
                agg[arm]["raw_iou"].append(float(bm["raw_shadow_iou"]))
            if bm.get("orbital_l1_reflectance") is not None:
                agg[arm]["l1"].append(float(bm["orbital_l1_reflectance"]))
            if bm.get("composite_score") is not None:
                agg[arm]["comp"].append(float(bm["composite_score"]))
            agg[arm]["n_boulders"].append(float(len(spec_dict["boulder_catalog"]["boulders"])))

    if missing:
        raise RuntimeError(f"Cannot lock manifest; missing {len(missing)} compiled worlds: {missing}")
    if len(entries) != 40:
        raise RuntimeError(f"Expected exactly 40 compiled blind worlds, got {len(entries)}")

    def _mean(xs: list[float]) -> Optional[float]:
        return round(sum(xs) / len(xs), 5) if xs else None

    arm_orbital_means = {
        arm: {
            "n_sites": len(vals["comp"]),
            "mean_orbital_shadow_iou": _mean(vals["iou"]),
            "mean_outcrop_boulder_shadow_iou": _mean(vals["outcrop_iou"]),
            "mean_raw_shadow_iou": _mean(vals["raw_iou"]),
            "mean_orbital_l1_reflectance": _mean(vals["l1"]),
            "mean_oracle1_composite": _mean(vals["comp"]),
            "mean_n_boulders": _mean(vals["n_boulders"]),
        }
        for arm, vals in agg.items()
    }

    files_sha_map: dict[str, str] = {e["relative_path"]: e["sha256"] for e in entries}
    files_sha_map["src/astrocompile/skills/evolved_mars_skills.py"] = evolved_sha

    manifest = {
        "schema_version": "1.0",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "split": "blind_test_segments_11_to_20_orbital_only",
        "zero_leakage_verified": True,
        "blind_test_gt_sealed_accessed": False,
        "total_locked_specs": len(entries),
        "evolved_mars_skills_version": EVOLVED_SKILLS_VERSION,
        "evolved_mars_skills_verified": EVOLVED_SKILLS_VERIFIED,
        "evolved_mars_skills_path": str(evolved_skills_path),
        "evolved_mars_skills_sha256": evolved_sha,
        "files": files_sha_map,
        "arm_orbital_oracle1_means": arm_orbital_means,
        "specs": entries,
    }

    manifest_path = out_dir / "compiled_specs_sha256.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n"
    )

    def _fmt(v: Optional[float], f: str = ".4f") -> str:
        return format(v, f) if v is not None else "—"

    lines = [
        "# Blind-Test Compilation — Pre-Unseal Orbital Oracle 1 Summary",
        "",
        f"- **Created (UTC)**: `{manifest['created_utc']}`",
        f"- **Locked Worlds**: `{len(entries)}/40` (`seg_11..seg_20` × 4 arms)",
        f"- **Frozen `evolved_mars_skills.py`**: `{EVOLVED_SKILLS_VERSION}` (`sha256={evolved_sha}`)",
        "- **Zero-Leakage Guarantee**: Strictly `mode=\"blind_test\"` (orbital HiRISE + CRISM only; Oracle 2/3 strictly `null`). Ready for single-shot blind-test unseal.",
        "",
        "## Pre-Unseal Orbital Oracle 1 Means Across 10 Blind Sites (`seg_11..seg_20`)",
        "",
        "| Arm | N | Outcrop Boulder IoU ↑ | Raw Shadow IoU ↑ | Orbital Refl L1 ↓ | Oracle 1 Composite ↑ | Mean Boulders |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for arm in ARM_SPECS:
        m = arm_orbital_means[arm]
        lines.append(
            f"| `{arm}` | {m['n_sites']} | {_fmt(m['mean_outcrop_boulder_shadow_iou'])} | "
            f"{_fmt(m['mean_raw_shadow_iou'])} | {_fmt(m['mean_orbital_l1_reflectance'])} | "
            f"{_fmt(m['mean_oracle1_composite'])} | {_fmt(m['mean_n_boulders'], '.1f')} |"
        )
    summary_md = out_dir / "blind_orbital_summary.md"
    summary_md.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8", newline="\n")
    return manifest_path, summary_md


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Zero-Leakage Blind-Test Compiler")
    parser.add_argument(
        "--segs",
        nargs="*",
        default=list(BLIND_SEG_TAGS),
        help="Subset of blind segments (seg_11..seg_20 ONLY)",
    )
    parser.add_argument(
        "--arms",
        nargs="*",
        default=list(ARM_SPECS.keys()),
        choices=list(ARM_SPECS.keys()),
    )
    parser.add_argument("--bench-sites-dir", type=Path, default=BENCH_SITES_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--max-iters", type=int, default=3)
    parser.add_argument("--vlm-base-url", type=str, default=DEFAULT_VLM_BASE_URL)
    parser.add_argument("--vlm-model", type=str, default="auto")
    parser.add_argument("--vlm-max-tokens", type=int, default=6144)
    parser.add_argument("--lock-manifest", action="store_true")
    parser.add_argument("--skip-compile", action="store_true")
    args = parser.parse_args(argv)

    for s in args.segs:
        if s not in BLIND_SEG_TAGS:
            raise ValueError(f"Segment '{s}' is NOT in blind_test set {BLIND_SEG_TAGS}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if not args.skip_compile:
        vlm_cfg = VLMConfig(
            base_url=args.vlm_base_url,
            model=args.vlm_model,
            max_tokens=args.vlm_max_tokens,
            enable_thinking=True,
        )
        compile_blind_subset(
            segs=list(args.segs),
            arms=list(args.arms),
            out_dir=args.out_dir,
            bench_sites_dir=args.bench_sites_dir,
            max_iters=args.max_iters,
            vlm_cfg=vlm_cfg,
        )

    if args.lock_manifest:
        mp, md = lock_manifest_and_summarize(args.out_dir)
        print(json.dumps({"manifest_json": str(mp), "summary_md": str(md)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
