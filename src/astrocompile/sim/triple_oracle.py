"""Unified Triple-Oracle Verification Engine (Oracle 1 + Oracle 2 + Oracle 3) for AstroCompile.

Orchestrates all three deterministic, anti-cheating external physical oracles under strict
``BlindSplitGuard`` zero-leakage isolation:
  - Oracle 1 (Always Available): Headless Mitsuba 3 (cuda_ad_rgb) + HapkeBSDF orbital HiRISE
    shadow-mask IoU, normalized reflectance L1, azimuth verification, and Top-K spatial residual
    hotspot crops (320x320/panel) for Geo-Critic VLM diagnosis.
  - Oracle 2 (train_evolve or explicitly unsealed final eval ONLY): NASA CAHVOR perspective
    Navcam rendering with Martian dusty atmosphere sky dome, horizon skyline RMSE [px & deg],
    and near-field rock SFD 1D Wasserstein distance + side-by-side ``navcam_overlay.png``.
  - Oracle 3 (train_evolve or explicitly unsealed final eval ONLY): Full-path PyChrono 9.0.1
    SCMTerrain + AddActiveDomain + spatially varying Bekker-Wong callback traverse against NASA
    PDS4 rover pose & VO slip telemetry (spatial-matched Pitch/Roll Pearson r & RMSE, forward vs.
    reverse yaw-frame alignment, segment & peak slip MAE, and per-waypoint slip residual hotspots).
"""

from __future__ import annotations

import os

import json
import math
import time
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import numpy as np

from ..schemas import (
    BlindSplitGuard,
    GroundLeakageError,
    TripleOracleReport,
    WorldSpec,
)
from .chrono_scm import (
    DTMGrid,
    RoverSimConfig,
    SOIL_PRESETS,
    SpatialSoilField,
    evaluate_oracle3_kinematics,
    run_pychrono_scm_traverse,
)
from .mitsuba_hapke import (
    HapkeRenderConfig,
    ensure_cache_env,
    evaluate_oracle2_navcam,
    export_residual_hotspot_crops,
    extract_direct_shadow_mask,
    extract_shadow_mask,
    load_ortho_gray,
    render_and_evaluate_orbital_site,
    render_navcam_cahvor,
)


# ---------------------------------------------------------------------------
# Helpers for resolving WorldSpec & site directory layouts cleanly
# ---------------------------------------------------------------------------

def _normalize_world_spec(world_spec: Any) -> dict[str, Any]:
    """Accept WorldSpec, PlanetaryWorldBuilder, dict, or JSON path and return canonical dict."""
    if isinstance(world_spec, (str, Path)):
        raw = json.loads(Path(world_spec).read_text(encoding="utf-8"))
        return WorldSpec.model_validate(raw).model_dump()
    if hasattr(world_spec, "build_world_spec"):
        return world_spec.build_world_spec().model_dump()
    if hasattr(world_spec, "model_dump"):
        return world_spec.model_dump()
    if isinstance(world_spec, Mapping):
        return dict(world_spec)
    raise TypeError(f"Unsupported world_spec type: {type(world_spec)}")


def _find_first_existing(candidates: Sequence[Path]) -> Path | None:
    for p in candidates:
        if p.exists():
            return p
    return None


def _discover_orbital_assets(site_dir: Path, world_dict: Mapping[str, Any]) -> tuple[Path, Path | None, Path | None]:
    """Locate DTM GeoTIFF, HiRISE/LROC Ortho GeoTIFF, and orbital metadata JSON inside site_dir."""
    dtm_candidates: list[Path] = []
    if world_dict.get("dtm_path"):
        dtm_candidates.append(Path(str(world_dict["dtm_path"])))
    dtm_candidates.extend(
        [
            site_dir / "dtm.tif",
            site_dir / "hirise_dtm.tif",
            site_dir / "lroc_dtm.tif",
            site_dir / "sample_100m_dtm.tif",
        ]
    )
    dtm_candidates.extend(sorted(site_dir.glob("*dtm*.tif")))
    dtm_path = _find_first_existing(dtm_candidates)
    if dtm_path is None:
        raise FileNotFoundError(f"Could not find DTM GeoTIFF in site_dir={site_dir} or world_spec.dtm_path")

    ortho_candidates: list[Path] = []
    if world_dict.get("ortho_path"):
        ortho_candidates.append(Path(str(world_dict["ortho_path"])))
    ortho_candidates.extend(
        [
            site_dir / "ortho.tif",
            site_dir / "hirise_ortho.tif",
            site_dir / "lroc_ortho.tif",
            site_dir / "sample_100m_ortho.tif",
        ]
    )
    ortho_candidates.extend(sorted(site_dir.glob("*ortho*.tif")))
    ortho_path = _find_first_existing(ortho_candidates)

    meta_candidates = [
        site_dir / "site_meta.json",
        site_dir / "meta.json",
        site_dir / "orbital_meta.json",
        site_dir / "sample_100m_meta.json",
    ]
    meta_candidates.extend(sorted(site_dir.glob("*meta*.json")))
    meta_path = _find_first_existing(meta_candidates)
    return dtm_path, ortho_path, meta_path


def _discover_farfield_skirt(site_dir: Path) -> Path | None:
    """Locate optional 1.5km outer far-field terrain skirt GeoTIFF for Navcam skylines."""
    cands = [
        site_dir / "farfield_dtm_1500m.tif",
        site_dir / "farfield_dtm.tif",
    ]
    cands.extend(sorted(site_dir.glob("*farfield*.tif")))
    return _find_first_existing(cands)


def _discover_ground_truth_for_train_site(
    site_dir: Path,
    site_id: str,
    segment_index: int | None,
    guard: BlindSplitGuard,
    gt_root: Path | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Locate rover telemetry truth & Navcam CAHVOR truth ONLY when guard permits ground access.

    NEVER inspects or opens ``blind_test_gt_sealed/`` unless guard is explicitly unsealed.
    """
    guard.assert_ground_truth_access(f"site_ground_truth:{site_id}")

    repo_root = Path(__file__).resolve().parents[3]
    search_dirs: list[Path] = []
    if gt_root is not None:
        search_dirs.append(Path(gt_root))
    search_dirs.extend(
        [
            repo_root / "data" / "bench_splits" / "train_evolve_gt",
            site_dir,
        ]
    )
    if segment_index is not None:
        seg_tag = f"seg_{segment_index:02d}"
        search_dirs.insert(0, repo_root / "data" / "bench_splits" / "train_evolve_gt" / "navcam" / seg_tag)
        search_dirs.insert(1, repo_root / "data" / "bench_splits" / "train_evolve_gt" / seg_tag)
        search_dirs.insert(2, repo_root / "data" / "bench_splits" / "train_evolve_gt" / site_id)
        if not guard.is_blind_sealed and 11 <= segment_index <= 20:
            # Only reachable if explicitly unsealed with a valid audit_token
            search_dirs.insert(0, repo_root / "data" / "bench_splits" / "blind_test_gt_sealed" / "navcam" / seg_tag)
            search_dirs.insert(1, repo_root / "data" / "bench_splits" / "blind_test_gt_sealed" / seg_tag)
            search_dirs.insert(2, repo_root / "data" / "bench_splits" / "blind_test_gt_sealed")

    telemetry_truth: dict[str, Any] | None = None
    navcam_truth: dict[str, Any] | None = None

    # 1. Look for JSON ground truth files (segment truth, pilot_drive_segment, navcam CAHVOR)
    for d in search_dirs:
        if not d.exists():
            continue
        guard.assert_path_allowed(d)

        if telemetry_truth is None:
            seg_truth_names = [
                f"{site_id}_truth.json",
                f"{site_id}_telemetry.json",
            ]
            if segment_index is not None:
                seg_truth_names.insert(0, f"seg_{segment_index:02d}_truth.json")
            seg_truth_names.extend(
                [
                    "drive_truth.json",
                    "telemetry_truth.json",
                    "ground_truth.json",
                    "segment_truth.json",
                    "sample_100m_meta.json",
                ]
            )
            for name in seg_truth_names:
                cand = d / name
                if cand.exists():
                    guard.assert_path_allowed(cand)
                    raw = json.loads(cand.read_text(encoding="utf-8"))
                    if "pilot_drive_segment" in raw and isinstance(raw["pilot_drive_segment"], dict):
                        pseg = raw["pilot_drive_segment"]
                        if not site_id or pseg.get("segment_id") == site_id or name == "sample_100m_meta.json":
                            telemetry_truth = pseg
                            break
                    elif "waypoints_local_m" in raw:
                        telemetry_truth = raw
                        break

        if navcam_truth is None:
            for name in (
                f"{site_id}_navcam.json",
                "navcam_cahvor.json",
                "navcam_meta.json",
                "navcam.json",
                "cahvor.json",
            ):
                cand = d / name
                if cand.exists():
                    guard.assert_path_allowed(cand)
                    raw = json.loads(cand.read_text(encoding="utf-8"))
                    # Accept single dict or list of frames (pick first with valid PNG + CAHVOR)
                    if isinstance(raw, list) and raw:
                        raw = raw[0]
                    elif isinstance(raw, dict) and "frames" in raw and raw["frames"]:
                        raw = raw["frames"][0]
                    if isinstance(raw, dict):
                        navcam_truth = _normalize_navcam_record(raw, cand.parent)
                        if navcam_truth is not None:
                            break
            # Also check navcam/ subdirectory
            nav_sub = d / "navcam"
            if navcam_truth is None and nav_sub.exists():
                guard.assert_path_allowed(nav_sub)
                for cand in sorted(nav_sub.glob("*.json")):
                    raw = json.loads(cand.read_text(encoding="utf-8"))
                    if isinstance(raw, list) and raw:
                        raw = raw[0]
                    if isinstance(raw, dict):
                        navcam_truth = _normalize_navcam_record(raw, cand.parent)
                        if navcam_truth is not None:
                            break

    # 2. Fallback to development split parquet (train_evolve rows only)
    if telemetry_truth is None:
        parquet_cands = [
            repo_root / "data" / "bench_splits" / "train_evolve_gt" / "train_evolve_segments.parquet",
            repo_root / "data" / "bench_splits" / "train_evolve_gt" / "segments.parquet",
            repo_root / "data" / "jezero_segments_20.parquet",
        ]
        for pq in parquet_cands:
            if pq.exists():
                guard.assert_path_allowed(pq)
                import pandas as pd
                df = pd.read_parquet(pq)
                # Filter by site_id or segment_index, strictly enforcing data_split unless unsealed
                match = df[df["segment_id"] == site_id] if "segment_id" in df.columns else df.iloc[0:0]
                if match.empty and segment_index is not None and "segment_index" in df.columns:
                    match = df[df["segment_index"] == segment_index]
                if not match.empty:
                    row = match.iloc[0].to_dict()
                    if row.get("data_split") == "blind_test" and guard.is_blind_sealed:
                        raise GroundLeakageError(
                            f"Refused to read blind_test segment '{site_id}' from {pq} under sealed guard."
                        )
                    telemetry_truth = row
                    break

    return telemetry_truth, navcam_truth


def _normalize_navcam_record(raw: Mapping[str, Any], base_dir: Path) -> dict[str, Any] | None:
    """Normalize heterogeneous Navcam metadata JSON layouts (including data/navcam_pds.py) into canonical CAHVOR + PNG dict."""
    png_path: Path | None = None
    for key in ("real_png_path", "image_path", "png_path", "rectified_png", "navcam_png", "local_image_path", "gray_png_path", "filename"):
        val = raw.get(key)
        if val:
            p = Path(str(val))
            if not p.is_absolute():
                p = base_dir / p
            if p.exists():
                png_path = p
                break
    if png_path is None:
        for fallback_name in ("navcam_real.png", "navcam_gray.png"):
            if (base_dir / fallback_name).exists():
                png_path = base_dir / fallback_name
                break
    if png_path is None:
        pngs = [p for p in sorted(base_dir.glob("*.png")) if "mask" not in p.name and "preview" not in p.name]
        if pngs:
            png_path = pngs[0]
    if png_path is None:
        return None

    cahvor = raw.get("cahvor") if isinstance(raw.get("cahvor"), Mapping) else raw
    has_precomputed_enu = (
        "camera_pos_local_m" in cahvor
        and "camera_forward_local_enu" in cahvor
        and "camera_up_local_enu" in cahvor
    )
    if not has_precomputed_enu and not all(k in cahvor for k in ("C", "A", "H", "V")):
        if all(k in cahvor for k in ("c", "a", "h", "v")):
            cahvor = {
                "C": cahvor["c"],
                "A": cahvor["a"],
                "H": cahvor["h"],
                "V": cahvor["v"],
                "O": cahvor.get("o"),
                "R": cahvor.get("r"),
                "frame": cahvor.get("frame", raw.get("frame", "local_enu")),
                "width": cahvor.get("width", raw.get("image_width_px", raw.get("width", 1280))),
                "height": cahvor.get("height", raw.get("image_height_px", raw.get("height", 960))),
            }
        else:
            return None

    out = dict(cahvor)
    out.setdefault("frame", raw.get("frame", raw.get("coord_frame", "local_enu")))
    out.setdefault("width", raw.get("image_width_px", raw.get("width", raw.get("image_width", 1280))))
    out.setdefault("height", raw.get("image_height_px", raw.get("height", raw.get("image_height", 960))))
    if "rover_pose" in raw and "rover_pose" not in out:
        out["rover_pose"] = raw["rover_pose"]
    if "origin_offset_local_m" in raw and "origin_offset_local_m" not in out:
        out["origin_offset_local_m"] = raw["origin_offset_local_m"]
    if "site_origin_ned" in raw and "site_origin_ned" not in out:
        out["site_origin_ned"] = raw["site_origin_ned"]
    out["real_navcam_png"] = str(png_path)
    if "horizon_y" in raw:
        out["real_horizon_y"] = raw["horizon_y"]
    elif "horizon_row_px" in raw:
        out["real_horizon_y"] = raw["horizon_row_px"]
    else:
        hp_path = raw.get("horizon_profile_path")
        hp_cand = Path(str(hp_path)) if hp_path else (base_dir / "horizon_profile.json")
        if hp_cand.exists():
            try:
                hp_data = json.loads(hp_cand.read_text(encoding="utf-8"))
                if "horizon_row_px" in hp_data:
                    out["real_horizon_y"] = hp_data["horizon_row_px"]
            except Exception:
                pass
    return out


# ---------------------------------------------------------------------------
# Composite score & actionable Geo-Critic patch instruction generator
# ---------------------------------------------------------------------------

def compute_composite_physical_score(
    oracle1: Mapping[str, Any],
    oracle2: Mapping[str, Any] | None = None,
    oracle3: Mapping[str, Any] | None = None,
) -> dict[str, float]:
    """Compute bounded [0, 1] composite physical fidelity score (higher = better).

    Uses ``outcrop_boulder_shadow_iou`` blended with ``raw_shadow_iou`` when TAR megaripples
    are present (tar_mask_fraction > 0.05) so suppressing false TAR mega-boulders is rewarded
    rather than penalized as missing boulder shadows.
    """
    raw_iou = float(np.clip(oracle1.get("raw_shadow_iou", oracle1.get("boulder_shadow_metrics", {}).get("iou", 0.0)), 0.0, 1.0))
    outcrop_iou = float(np.clip(oracle1.get("outcrop_boulder_shadow_iou", raw_iou), 0.0, 1.0))
    tar_frac = float(oracle1.get("tar_mask_fraction", 0.0))
    eff_iou = (0.75 * outcrop_iou + 0.25 * raw_iou) if tar_frac > 0.05 else raw_iou
    l1 = float(max(0.0, oracle1.get("boulder_l1_reflectance", 1.0)))
    o1_score = 0.72 * min(1.0, eff_iou / 0.50) + 0.28 * math.exp(-l1 / 0.35)

    o2_score: float | None = None
    if oracle2 is not None and oracle2.get("navcam_horizon_rmse_deg") is not None:
        h_deg = float(oracle2["navcam_horizon_rmse_deg"])
        sfd = float(oracle2.get("navcam_sfd_wasserstein", 0.05))
        o2_score = 0.65 * math.exp(-h_deg / 8.0) + 0.35 * math.exp(-sfd / 0.04)

    o3_score: float | None = None
    if oracle3 is not None and oracle3.get("slip_longitudinal_mae") is not None:
        s_mae = float(oracle3["slip_longitudinal_mae"])
        p_rmse = float(oracle3.get("pitch_rmse_deg", 10.0))
        r_rmse = float(oracle3.get("roll_rmse_deg", 10.0))
        p_r = max(0.0, float(oracle3.get("pitch_pearson_r", 0.0)))
        r_r = max(0.0, float(oracle3.get("roll_pearson_r", 0.0)))
        slip_term = math.exp(-s_mae / 0.12)
        att_term = 0.5 * math.exp(-0.5 * (p_rmse + r_rmse) / 5.0) + 0.5 * (0.5 * (p_r + r_r))
        o3_score = 0.55 * slip_term + 0.45 * att_term

    weights: list[tuple[float, float]] = [(0.40, o1_score)]
    if o2_score is not None:
        weights.append((0.20, o2_score))
    if o3_score is not None:
        weights.append((0.40, o3_score))
    w_sum = sum(w for w, _ in weights)
    composite = sum(w * s for w, s in weights) / max(w_sum, 1e-6)

    return {
        "composite_score": round(float(composite), 5),
        "oracle1_score": round(float(o1_score), 5),
        "oracle2_score": None if o2_score is None else round(float(o2_score), 5),
        "oracle3_score": None if o3_score is None else round(float(o3_score), 5),
    }


def _generate_critic_instructions(
    oracle1: Mapping[str, Any],
    oracle2: Mapping[str, Any] | None,
    oracle3: Mapping[str, Any] | None,
) -> list[str]:
    """Synthesize crisp, deterministic Geo-Critic diagnostic hints from physical residuals."""
    hints: list[str] = []
    b_met = oracle1.get("boulder_shadow_metrics", {})
    iou = float(b_met.get("iou", 0.0))
    prec = float(b_met.get("precision", 0.0))
    rec = float(b_met.get("recall", 0.0))

    if prec < 0.35 and b_met.get("pred_shadow_frac", 0.0) > b_met.get("gt_shadow_frac", 0.0) * 1.2:
        hints.append(
            f"Oracle1: shadow precision is low ({prec:.2f}) with excess simulated shadow area — "
            "check hotspot crops for false mega-boulders inside periodic TAR megaripples; "
            "consider enable_tar_fft_filter or delete_boulders_in_roi."
        )
    if rec < 0.45:
        hints.append(
            f"Oracle1: shadow recall is {rec:.2f} (IoU={iou:.3f}) — "
            "inspect red FN shadow hotspots and add_boulder for missed shadow-casting outcrops."
        )
    for cx, cy, tag in oracle1.get("orbital_hotspots_xy", [])[:3]:
        hints.append(f"Oracle1 hotspot ({cx:+.1f}m E, {cy:+.1f}m N): {tag}")

    if oracle2 is not None and oracle2.get("navcam_horizon_rmse_deg") is not None:
        if float(oracle2["navcam_horizon_rmse_deg"]) > 3.0:
            hints.append(
                f"Oracle2: Navcam horizon RMSE={oracle2['navcam_horizon_rmse_deg']:.2f} deg — "
                "verify DTM elevation alignment and near-horizon boulder heights."
            )
        if float(oracle2.get("navcam_sfd_wasserstein", 0.0)) > 0.025:
            hints.append(
                f"Oracle2: Near-field rock SFD Wasserstein={oracle2['navcam_sfd_wasserstein']:.4f} "
                f"(sim={oracle2.get('sim_rock_count')} vs real={oracle2.get('real_rock_count')}) — "
                "adjust sub-resolution Golombek CFA density."
            )

    if oracle3 is not None and oracle3.get("slip_longitudinal_mae") is not None:
        sim_s = float(oracle3.get("sim_mean_slip", 0.0))
        gt_s = oracle3.get("gt_segment_slip")
        if gt_s is not None:
            diff = sim_s - float(gt_s)
            if diff > 0.05:
                hints.append(
                    f"Oracle3: simulated mean slip ({sim_s*100:.1f}%) exceeds NASA truth ({gt_s*100:.1f}%) by "
                    f"+{diff*100:.1f} pp — stiffen traversed soil unit (increase k_phi/friction_deg via adjust_soil_manifold "
                    "or paint firmer cohesive_regolith/fractured_pavement patch within JPL bounds)."
                )
            elif diff < -0.05:
                hints.append(
                    f"Oracle3: simulated mean slip ({sim_s*100:.1f}%) underpredicts NASA truth ({gt_s*100:.1f}%) by "
                    f"{diff*100:.1f} pp — soften traversed sand/TAR unit (reduce k_phi/friction_deg via adjust_soil_manifold "
                    "or paint loose_aeolian_sand/tar_megaripple patch within JPL bounds)."
                )
        for hs in oracle3.get("slip_hotspots_xy", [])[:2]:
            hints.append(
                f"Oracle3 slip hotspot ({hs['x_m']:+.1f}m E, {hs['y_m']:+.1f}m N): "
                f"sim={hs['sim_slip']*100:.1f}% vs NASA={hs['gt_slip']*100:.1f}% ({hs['diagnosis']})"
            )

    return hints


# ---------------------------------------------------------------------------
# Main TripleOracleEvaluator class
# ---------------------------------------------------------------------------

class TripleOracleEvaluator:
    """Unified Oracle 1 (Mitsuba Hapke) + Oracle 2 (Navcam CAHVOR) + Oracle 3 (PyChrono SCM) engine."""

    def __init__(
        self,
        preferred_mitsuba_variant: str = "cuda_ad_rgb",
        allow_mitsuba_fallback: bool = True,
        orbital_res: tuple[int, int] = (512, 512),
        orbital_spp: int = 16,
        navcam_res: tuple[int, int] = (640, 480),
        navcam_spp: int = 24,
        scm_delta_m: float = 0.08,
        scm_threads: int = 4,
        rover_type: str = "perseverance_calibrated",
    ) -> None:
        ensure_cache_env()
        self.preferred_mitsuba_variant = preferred_mitsuba_variant
        self.allow_mitsuba_fallback = allow_mitsuba_fallback
        self.orbital_res = orbital_res
        self.orbital_spp = orbital_spp
        self.navcam_res = navcam_res
        self.navcam_spp = navcam_spp
        self.scm_delta_m = scm_delta_m
        self.scm_threads = scm_threads
        self.rover_type = rover_type
        self.last_result: dict[str, Any] = {}
        self.last_artifacts: dict[str, Any] = {}

    def evaluate_detailed(
        self,
        world_spec: WorldSpec | Mapping[str, Any] | str | Path,
        site_dir: str | Path,
        mode: Literal["train_evolve", "blind_test", "lunar_zeroshot"] = "train_evolve",
        iteration: int = 0,
        out_dir: str | Path | None = None,
        run_oracle2: bool = True,
        run_oracle3: bool = True,
        gt_root: str | Path | None = None,
        sealed_eval_token: str | None = None,
    ) -> dict[str, Any]:
        """Run all permitted physical oracles and return full dict + validated TripleOracleReport."""
        t0 = time.perf_counter()
        world_dict = _normalize_world_spec(world_spec)
        site_cfg = world_dict["site"]
        site_id = str(site_cfg["site_id"])
        seg_idx = site_cfg.get("segment_index")
        site_dir_p = Path(site_dir)

        # Build strict zero-leakage BlindSplitGuard
        guard = BlindSplitGuard(
            data_split=mode,
            segment_index=seg_idx,
            sealed_eval_token=sealed_eval_token,
        )
        # Also block if WorldSpec itself marks blind_test without unseal token
        if site_cfg.get("data_split") == "blind_test" and not sealed_eval_token:
            guard = BlindSplitGuard(data_split="blind_test", segment_index=seg_idx)

        out_p = Path(out_dir) if out_dir is not None else (
            (Path(os.environ.get("ASTROCOMPILE_RUNS_DIR", str(Path(__file__).resolve().parents[3] / "runs"))) / "triple_oracle" / site_id / f"iter_{iteration:02d}")
        )
        out_p.mkdir(parents=True, exist_ok=True)

        # 1. Discover & load orbital DTM + Ortho + optional far-field 1.5km skirt (ALWAYS permitted)
        dtm_path, ortho_path, meta_path = _discover_orbital_assets(site_dir_p, world_dict)
        farfield_path = _discover_farfield_skirt(site_dir_p)
        dtm = DTMGrid.from_geotiff(dtm_path)

        boulders = world_dict.get("boulder_catalog", {}).get("boulders", [])
        phot = world_dict.get("photometry") or {}
        sun_az = float(phot.get("sun_az_deg", site_cfg.get("hirise_sun_azimuth_deg", 248.0)))
        sun_el = float(phot.get("sun_el_deg", site_cfg.get("hirise_sun_elevation_deg", 38.5)))
        dust_tau = float(phot.get("dust_tau", site_cfg.get("dust_optical_depth_tau", 0.45)))

        w_scalar = float(phot.get("default_w", 0.50))
        w_rgb = (
            min(0.95, w_scalar * 1.04),
            min(0.95, w_scalar * 0.72),
            min(0.95, w_scalar * 0.48),
        )
        raw_b = float(phot.get("default_b", -0.30))
        hg_b = -abs(raw_b) if raw_b > 0 else raw_b

        render_cfg = HapkeRenderConfig(
            sun_az_deg=sun_az,
            sun_el_deg=sun_el,
            dust_optical_depth_tau=dust_tau,
            terrain_hapke_w=w_rgb,
            boulder_hapke_w=(min(0.95, w_rgb[0] * 1.08), min(0.95, w_rgb[1] * 1.10), min(0.95, w_rgb[2] * 1.15)),
            hapke_b=hg_b,
            hapke_B0=float(phot.get("opposition_B0", 1.0)),
            hapke_h=float(phot.get("opposition_h", 0.06)),
            hapke_theta_bar_deg=float(phot.get("roughness_theta_deg", 18.0)),
            orbital_res=self.orbital_res,
            orbital_spp=self.orbital_spp,
            navcam_res=self.navcam_res,
            navcam_spp=self.navcam_spp,
        )

        # -------------------------------------------------------------------
        # ORACLE 1: Orbital HiRISE Shadow & Reflectance Verification (ALWAYS)
        # -------------------------------------------------------------------
        oracle1 = render_and_evaluate_orbital_site(
            dtm=dtm,
            real_ortho_path=ortho_path,
            boulders=boulders,
            cfg=render_cfg,
            out_dir=out_p,
            preferred_variant=self.preferred_mitsuba_variant,
            allow_fallback=self.allow_mitsuba_fallback,
            render_navcam_preview=True,
        )

        # -------------------------------------------------------------------
        # ORACLE 2 & 3: Ground Truth Oracles (ONLY when NOT blind-sealed!)
        # -------------------------------------------------------------------
        oracle2: dict[str, Any] | None = None
        oracle3: dict[str, Any] | None = None
        scm_report_dict: dict[str, Any] | None = None

        if not guard.is_blind_sealed and mode != "lunar_zeroshot":
            telemetry_truth, navcam_truth = _discover_ground_truth_for_train_site(
                site_dir=site_dir_p,
                site_id=site_id,
                segment_index=seg_idx,
                guard=guard,
                gt_root=Path(gt_root) if gt_root is not None else None,
            )

            # ORACLE 2: Real NASA Navcam CAHVOR Horizon RMSE & Near-Field Rock SFD (with optional 1.5km skirt!)
            if run_oracle2 and navcam_truth is not None:
                nav_render_png = out_p / "oracle2_navcam_cahvor.png"
                nav_overlay_png = out_p / "navcam_overlay.png"
                nav_render = render_navcam_cahvor(
                    dtm=dtm,
                    boulders=boulders,
                    cahvor_dict=navcam_truth,
                    cfg=render_cfg,
                    out_png=nav_render_png,
                    preferred_variant=self.preferred_mitsuba_variant,
                    allow_fallback=self.allow_mitsuba_fallback,
                    res_override=self.navcam_res,
                    farfield_dtm_path=farfield_path,
                )
                nav_eval = evaluate_oracle2_navcam(
                    rendered_png=nav_render_png,
                    real_navcam_png=navcam_truth["real_navcam_png"],
                    sim_sky_mask=nav_render["sim_sky_mask"],
                    real_horizon_y=navcam_truth.get("real_horizon_y"),
                    vfov_deg=float(nav_render["camera_meta"].get("fov_y_deg", 72.0)),
                    out_overlay_png=nav_overlay_png,
                )
                oracle2 = {
                    **{k: v for k, v in nav_render.items() if k != "sim_sky_mask"},
                    **nav_eval,
                    "real_navcam_png": navcam_truth["real_navcam_png"],
                }

            # ORACLE 3: Full-Path PyChrono SCM Traverse vs. NASA PDS4 Telemetry
            if run_oracle3 and telemetry_truth is not None:
                raw_wps = telemetry_truth.get("waypoints_local_m")
                if raw_wps is None and "waypoints_local_m_json" in telemetry_truth:
                    raw_wps = json.loads(telemetry_truth["waypoints_local_m_json"])
                wps_xy = [(float(p[0]), float(p[1])) for p in (raw_wps or [])]

                default_unit = str(world_dict.get("default_geologic_unit", "cohesive_regolith"))
                patches = world_dict.get("terramechanics_patches", [])
                soil_field = SpatialSoilField(
                    size_x_m=dtm.size_x_m,
                    size_y_m=dtm.size_y_m,
                    default_soil=SOIL_PRESETS.get(default_unit, SOIL_PRESETS["cohesive_regolith"]),
                    patches=patches,
                )
                gravity = float(site_cfg.get("gravity_mps2", 3.72076))
                rover_name = "viper" if site_cfg.get("body") == "moon" else self.rover_type
                scm_cfg = RoverSimConfig(
                    rover_type=rover_name,
                    gravity_mps2=gravity,
                    scm_delta_m=self.scm_delta_m,
                    follow_full_path=True,
                    num_threads=self.scm_threads,
                )
                trace_csv = out_p / "oracle3_scm_trace.csv"
                scm_rep = run_pychrono_scm_traverse(
                    dtm=dtm,
                    soil_field=soil_field,
                    boulders=boulders,
                    waypoints_xy=wps_xy if len(wps_xy) >= 2 else None,
                    config=scm_cfg,
                    trace_csv_path=trace_csv,
                )
                scm_report_dict = scm_rep.to_dict()
                oracle3 = evaluate_oracle3_kinematics(trace_csv, telemetry_truth)
                oracle3["scm_wall_time_s"] = round(scm_rep.wall_time_s, 3)
                oracle3["distance_traveled_m"] = round(scm_rep.distance_traveled_m, 3)
                oracle3["path_length_m"] = round(scm_rep.path_length_m, 3)
                oracle3["reached_final_waypoint"] = bool(scm_rep.reached_final_waypoint)
                oracle3["final_waypoint_dist_m"] = round(scm_rep.final_waypoint_dist_m, 3)
                oracle3["mean_sinkage_m"] = round(scm_rep.mean_sinkage_m, 5)
                oracle3["nan_count"] = int(scm_rep.nan_count)
                oracle3["trace_csv_path"] = str(trace_csv)

                # Enrich hotspot crops with slip residual hotspots using exact clean direct shadow masks
                if oracle3.get("slip_hotspots_xy") and ortho_path is not None and ortho_path.exists():
                    import cv2
                    real_g = load_ortho_gray(ortho_path, target_shape=(self.orbital_res[1], self.orbital_res[0]))
                    bld_bgr = cv2.imread(oracle1["artifacts"]["hapke_check_png"])
                    r_mask_p = oracle1["artifacts"].get("real_shadow_mask_png", "")
                    b_mask_p = oracle1["artifacts"].get("boulder_shadow_mask_png", "")
                    if bld_bgr is not None and r_mask_p and b_mask_p:
                        bld_rgb = cv2.cvtColor(bld_bgr, cv2.COLOR_BGR2RGB)
                        r_sh = cv2.imread(r_mask_p, cv2.IMREAD_GRAYSCALE) > 127
                        b_sh = cv2.imread(b_mask_p, cv2.IMREAD_GRAYSCALE) > 127
                        hs_merged = export_residual_hotspot_crops(
                            real_g,
                            bld_rgb,
                            r_sh,
                            b_sh,
                            dtm.size_x_m,
                            dtm.size_y_m,
                            oracle1.get("orbital_hotspots_xy", []),
                            out_p / "hotspots",
                            slip_hotspots=oracle3["slip_hotspots_xy"],
                            max_crops=5,
                        )
                        oracle1["artifacts"]["hotspot_crops"] = hs_merged["crop_paths"]
                        oracle1["artifacts"]["hotspot_grid_png"] = hs_merged["grid_png"]

        # Build validated Pydantic TripleOracleReport
        scores = compute_composite_physical_score(oracle1, oracle2, oracle3)
        hints = _generate_critic_instructions(oracle1, oracle2, oracle3)

        o1_raw_iou = float(oracle1.get("raw_shadow_iou", oracle1["boulder_shadow_metrics"]["iou"]))
        o1_outcrop_iou = float(oracle1.get("outcrop_boulder_shadow_iou", o1_raw_iou))
        o1_tar_frac = float(oracle1.get("tar_mask_fraction", 0.0))
        o1_iou = o1_outcrop_iou if o1_tar_frac > 0.05 else o1_raw_iou
        o1_l1 = float(oracle1["boulder_l1_reflectance"])
        farfield_used = bool(oracle2.get("farfield_skirt_used", False)) if oracle2 is not None else False
        o2_hor = None if oracle2 is None else float(oracle2["navcam_horizon_rmse_px"])
        o2_sfd = None if oracle2 is None else float(oracle2["navcam_sfd_wasserstein"])
        o3_smae = None if oracle3 is None else float(oracle3["slip_longitudinal_mae"])
        o3_lmae = None if oracle3 is None else float(oracle3["slip_lateral_mae_m"])
        o3_prmse = None if oracle3 is None else float(oracle3["pitch_rmse_deg"])
        o3_rrmse = None if oracle3 is None else float(oracle3["roll_rmse_deg"])

        passed_gates = (
            max(o1_raw_iou, o1_outcrop_iou) >= 0.15
            and (o3_smae is None or o3_smae <= 0.12)
            and (o3_prmse is None or o3_prmse <= 6.0)
            and (o2_hor is None or float(oracle2["navcam_horizon_rmse_deg"]) <= 8.0)
        )

        report_kwargs: dict[str, Any] = {
            "site_id": site_id,
            "iteration": int(iteration),
            "orbital_shadow_iou": round(o1_raw_iou, 5),
            "orbital_l1_reflectance": round(o1_l1, 5),
            "orbital_hotspots_xy": [(float(x), float(y), str(t)) for x, y, t in oracle1.get("orbital_hotspots_xy", [])],
            "navcam_horizon_rmse_px": None if o2_hor is None else round(o2_hor, 3),
            "navcam_sfd_wasserstein": None if o2_sfd is None else round(o2_sfd, 5),
            "slip_longitudinal_mae": None if o3_smae is None else round(o3_smae, 5),
            "slip_lateral_mae_m": None if o3_lmae is None else round(o3_lmae, 4),
            "pitch_rmse_deg": None if o3_prmse is None else round(o3_prmse, 4),
            "roll_rmse_deg": None if o3_rrmse is None else round(o3_rrmse, 4),
            "passed_all_gates": bool(passed_gates),
            "critic_patch_instructions": hints,
        }
        # Populate optional TripleOracleReport diagnostic fields when present in schemas.py
        model_fields = getattr(TripleOracleReport, "model_fields", {})
        if "outcrop_boulder_shadow_iou" in model_fields:
            report_kwargs["outcrop_boulder_shadow_iou"] = round(o1_outcrop_iou, 5)
        if "raw_shadow_iou" in model_fields:
            report_kwargs["raw_shadow_iou"] = round(o1_raw_iou, 5)
        if "tar_mask_fraction" in model_fields:
            report_kwargs["tar_mask_fraction"] = round(o1_tar_frac, 5)
        if "farfield_skirt_used" in model_fields:
            report_kwargs["farfield_skirt_used"] = farfield_used

        report = TripleOracleReport(**report_kwargs)
        # Hard anti-leakage assertion on final report!
        guard.assert_oracle_report_allowed(report)

        total_s = time.perf_counter() - t0
        artifacts = {
            **oracle1.get("artifacts", {}),
            "out_dir": str(out_p),
            "navcam_overlay_png": oracle2.get("navcam_overlay_png", "") if oracle2 else "",
            "scm_trace_csv": oracle3.get("trace_csv_path", "") if oracle3 else "",
        }
        bundle = {
            "site_id": site_id,
            "mode": mode,
            "is_blind_sealed": bool(guard.is_blind_sealed),
            "iteration": int(iteration),
            "total_runtime_s": round(total_s, 3),
            "scores": scores,
            "composite_score": scores["composite_score"],
            "report": report.model_dump(),
            "oracle1": oracle1,
            "oracle2": oracle2,
            "oracle3": oracle3,
            "scm_drive_report": scm_report_dict,
            "artifacts": artifacts,
        }
        report_json = out_p / "triple_oracle_report.json"
        report_json.write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
        bundle["artifacts"]["report_json"] = str(report_json)

        self.last_result = {**bundle, "report_model": report}
        self.last_artifacts = dict(bundle["artifacts"])
        return self.last_result

    def evaluate(
        self,
        world_spec: WorldSpec | Mapping[str, Any] | str | Path,
        site_dir: str | Path,
        mode: Literal["train_evolve", "blind_test", "lunar_zeroshot"] = "train_evolve",
        iteration: int = 0,
        out_dir: str | Path | None = None,
        run_oracle2: bool = True,
        run_oracle3: bool = True,
        gt_root: str | Path | None = None,
        sealed_eval_token: str | None = None,
    ) -> TripleOracleReport:
        """Primary API returning a validated Pydantic ``TripleOracleReport``.

        Detailed metrics, composite score, and rendered artifact paths are stored on
        ``self.last_result`` and written to ``<out_dir>/triple_oracle_report.json``.
        """
        res = self.evaluate_detailed(
            world_spec=world_spec,
            site_dir=site_dir,
            mode=mode,
            iteration=iteration,
            out_dir=out_dir,
            run_oracle2=run_oracle2,
            run_oracle3=run_oracle3,
            gt_root=gt_root,
            sealed_eval_token=sealed_eval_token,
        )
        return res["report_model"]
