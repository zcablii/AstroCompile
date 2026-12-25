"""Iterative Architect -> Coder -> Triple-Oracle -> Geo-Critic closed-loop planetary compiler.

Supports:
  - `baseline_bare`: Bare DTM + uniform regolith (0 iterations)
  - `baseline_naive_cv`: Static shadow-CV boulders + uniform regolith (0 iterations)
  - `local_vlm`: Autonomous multimodal VLM loop (`base` vs. `evolved` skills) via `VLMClient`
  - `teacher_interactive`: Stepwise checkpoint mode (`teacher_init_site` + `teacher_apply_patch`)
    for a frontier multimodal teacher inspecting rendered planetary PNGs
  - `teacher_replay`: Deterministic end-to-end replay of logged Frontier Teacher patches

Hard invariants:
  - Strict `BlindSplitGuard` enforcement: segments 11-20 / `blind_test` NEVER access ground
    truth or non-null Oracle 2/3 metrics.
  - Strict best-checkpoint selection by deterministic physical composite score with atomic
    rollback on any regression or invalid patch.
  - Complete JSONL trajectory logging for downstream `HarnessEvolver` skill distillation.
"""

from __future__ import annotations

import copy
import inspect
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from astrocompile.agents.vlm_client import (
    VLMClient,
    VLMConfig,
    get_world_patch_model,
)
from astrocompile.schemas import (
    BlindSplitGuard,
    GeologicUnit,
    SiteSpec,
    TerramechanicsPatch,
    TripleOracleReport,
    WorldSpec,
)
from astrocompile.sdk.terramechanics import (
    apply_unit_manifold_adjustment,
    get_unit_nominal_params,
)
from astrocompile.sdk.world_builder import PlanetaryWorldBuilder
from astrocompile.skills import (
    apply_evolved_orbital_priors,
    get_skill_prompt_guide,
    init_bare_dtm_world,
    init_naive_cv_world,
)


def compute_composite_score(
    report: TripleOracleReport,
    mode: Literal["train_evolve", "blind_test", "lunar_zeroshot"] = "train_evolve",
) -> dict[str, float]:
    """Deterministic physical composite score (higher is better) for best-checkpoint selection.

    Components:
      - Oracle 1 (always active):
          +1.00 * orbital_shadow_iou  - 0.35 * min(orbital_l1_reflectance, 1.0)
      - Oracle 2 (train_evolve only, when non-null):
          -0.004 * min(navcam_horizon_rmse_px, 100.0) - 0.20 * min(navcam_sfd_wasserstein, 2.0)
      - Oracle 3 (train_evolve only, when non-null):
          -1.50 * min(slip_longitudinal_mae, 1.0)
          -0.02 * min(pitch_rmse_deg, 30.0) - 0.02 * min(roll_rmse_deg, 30.0)
    """
    o1_iou = float(report.orbital_shadow_iou)
    o1_l1 = min(float(report.orbital_l1_reflectance), 1.0)
    oracle1_score = o1_iou - 0.35 * o1_l1

    oracle2_score = 0.0
    oracle3_score = 0.0
    if mode == "train_evolve":
        if report.navcam_horizon_rmse_px is not None:
            oracle2_score -= 0.004 * min(float(report.navcam_horizon_rmse_px), 100.0)
        if report.navcam_sfd_wasserstein is not None:
            oracle2_score -= 0.20 * min(float(report.navcam_sfd_wasserstein), 2.0)
        if report.slip_longitudinal_mae is not None:
            oracle3_score -= 1.50 * min(float(report.slip_longitudinal_mae), 1.0)
        if report.pitch_rmse_deg is not None:
            oracle3_score -= 0.02 * min(float(report.pitch_rmse_deg), 30.0)
        if report.roll_rmse_deg is not None:
            oracle3_score -= 0.02 * min(float(report.roll_rmse_deg), 30.0)

    total = oracle1_score + oracle2_score + oracle3_score
    return {
        "oracle1_score": round(oracle1_score, 6),
        "oracle2_score": round(oracle2_score, 6),
        "oracle3_score": round(oracle3_score, 6),
        "composite_score": round(total, 6),
    }


def _extract_metrics_dict(
    report: TripleOracleReport,
    mode: Literal["train_evolve", "blind_test", "lunar_zeroshot"],
    eval_meta: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    meta = eval_meta or {}
    if isinstance(meta.get("scores"), dict) and "composite_score" in meta["scores"]:
        s = meta["scores"]
        scores = {
            "oracle1_score": float(s.get("oracle1_score", 0.0)),
            "oracle2_score": (
                float(s["oracle2_score"]) if s.get("oracle2_score") is not None else None
            ),
            "oracle3_score": (
                float(s["oracle3_score"]) if s.get("oracle3_score") is not None else None
            ),
            "composite_score": float(s["composite_score"]),
        }
    else:
        scores = compute_composite_score(report, mode=mode)

    out: dict[str, Any] = {
        "orbital_shadow_iou": round(float(report.orbital_shadow_iou), 6),
        "outcrop_boulder_shadow_iou": (
            round(float(report.outcrop_boulder_shadow_iou), 6)
            if getattr(report, "outcrop_boulder_shadow_iou", None) is not None
            else None
        ),
        "raw_shadow_iou": (
            round(float(report.raw_shadow_iou), 6)
            if getattr(report, "raw_shadow_iou", None) is not None
            else round(float(report.orbital_shadow_iou), 6)
        ),
        "tar_mask_fraction": (
            round(float(report.tar_mask_fraction), 5)
            if getattr(report, "tar_mask_fraction", None) is not None
            else None
        ),
        "farfield_skirt_used": bool(getattr(report, "farfield_skirt_used", False)),
        "orbital_l1_reflectance": round(float(report.orbital_l1_reflectance), 6),
        "navcam_horizon_rmse_px": (
            round(float(report.navcam_horizon_rmse_px), 4)
            if report.navcam_horizon_rmse_px is not None
            else None
        ),
        "navcam_sfd_wasserstein": (
            round(float(report.navcam_sfd_wasserstein), 4)
            if report.navcam_sfd_wasserstein is not None
            else None
        ),
        "slip_longitudinal_mae": (
            round(float(report.slip_longitudinal_mae), 6)
            if report.slip_longitudinal_mae is not None
            else None
        ),
        "slip_lateral_mae_m": (
            round(float(report.slip_lateral_mae_m), 4)
            if report.slip_lateral_mae_m is not None
            else None
        ),
        "pitch_rmse_deg": (
            round(float(report.pitch_rmse_deg), 4)
            if report.pitch_rmse_deg is not None
            else None
        ),
        "roll_rmse_deg": (
            round(float(report.roll_rmse_deg), 4)
            if report.roll_rmse_deg is not None
            else None
        ),
        "passed_all_gates": bool(report.passed_all_gates),
        **scores,
    }

    # Include signed physical diagnostics from TripleOracleEvaluator (train_evolve only)
    o1 = meta.get("oracle1") if isinstance(meta.get("oracle1"), dict) else None
    if o1:
        bsh = o1.get("boulder_shadow_metrics") or {}
        if "precision" in bsh:
            out["shadow_precision"] = round(float(bsh["precision"]), 4)
        if "recall" in bsh:
            out["shadow_recall"] = round(float(bsh["recall"]), 4)
    if mode == "train_evolve":
        o2 = meta.get("oracle2") if isinstance(meta.get("oracle2"), dict) else None
        if o2 and o2.get("navcam_horizon_rmse_deg") is not None:
            out["navcam_horizon_rmse_deg"] = round(float(o2["navcam_horizon_rmse_deg"]), 3)
        o3 = meta.get("oracle3") if isinstance(meta.get("oracle3"), dict) else None
        if o3:
            for k in (
                "sim_mean_slip",
                "gt_segment_slip",
                "sim_peak_slip",
                "gt_peak_slip",
                "pitch_pearson_r",
                "roll_pearson_r",
                "mean_sinkage_m",
                "reached_final_waypoint",
            ):
                if k in o3 and o3[k] is not None:
                    out[k] = round(float(o3[k]), 5) if isinstance(o3[k], (int, float)) and not isinstance(o3[k], bool) else o3[k]
            real_s = o3.get("gt_segment_slip", o3.get("real_mean_slip"))
            if real_s is not None:
                out["real_mean_slip"] = round(float(real_s), 5)
            if o3.get("sim_mean_slip") is not None and real_s is not None:
                out["slip_bias_sim_minus_real"] = round(
                    float(o3["sim_mean_slip"]) - float(real_s), 5
                )
            if o3.get("slip_hotspots_xy"):
                out["slip_hotspots_top3"] = o3["slip_hotspots_xy"][:3]
    return out


def _compute_metric_deltas(
    before: dict[str, Any], after: dict[str, Any]
) -> dict[str, Optional[float]]:
    keys = (
        "orbital_shadow_iou",
        "outcrop_boulder_shadow_iou",
        "raw_shadow_iou",
        "orbital_l1_reflectance",
        "navcam_horizon_rmse_px",
        "navcam_sfd_wasserstein",
        "slip_longitudinal_mae",
        "pitch_rmse_deg",
        "roll_rmse_deg",
        "composite_score",
    )
    deltas: dict[str, Optional[float]] = {}
    for k in keys:
        b = before.get(k)
        a = after.get(k)
        if b is not None and a is not None:
            deltas[f"delta_{k}"] = round(float(a) - float(b), 6)
        else:
            deltas[f"delta_{k}"] = None
    return deltas


def _summarize_world(builder: PlanetaryWorldBuilder) -> dict[str, Any]:
    """Produce compact, anonymized world state summary for Geo-Critic prompts."""
    world = builder.build_world_spec()
    boulders = world.boulder_catalog.boulders
    heights = [b.height_m for b in boulders]
    patches_summary = [
        {
            "patch_id": p.patch_id,
            "geologic_unit": p.geologic_unit,
            "priority": p.priority,
            "k_phi": round(p.params.k_phi, 1),
            "friction_deg": round(p.params.friction_deg, 2),
            "cohesion_pa": round(p.params.cohesion_pa, 1),
            "janosi_k_m": round(p.params.janosi_k_m, 4),
            "is_rigid_override": p.is_rigid_override,
            "n_vertices": len(p.polygon_local_m),
        }
        for p in world.terramechanics_patches
    ]
    return {
        "size_xy_m": list(world.site.size_xy_m),
        "sun_azimuth_deg": round(world.site.hirise_sun_azimuth_deg, 2),
        "sun_elevation_deg": round(world.site.hirise_sun_elevation_deg, 2),
        "shadow_azimuth_deg": round(world.site.shadow_azimuth_deg, 2),
        "default_geologic_unit": world.default_geologic_unit,
        "n_boulders": len(boulders),
        "boulder_height_min_m": round(min(heights), 3) if heights else 0.0,
        "boulder_height_median_m": (
            round(sorted(heights)[len(heights) // 2], 3) if heights else 0.0
        ),
        "boulder_height_max_m": round(max(heights), 3) if heights else 0.0,
        "cfa_percent": round(world.boulder_catalog.cfa_percent, 4),
        "tar_fft_enabled": bool(
            world.metadata.get("tar_fft_enabled", False) or ("tar_fft" in world.metadata)
        ),
        "tar_fft_stats": world.metadata.get("tar_fft"),
        "terramechanics_patches": patches_summary,
        "photometry": (
            {
                "default_w": round(world.photometry.default_w, 4),
                "default_b": round(world.photometry.default_b, 4),
                "dust_tau": round(world.photometry.dust_tau, 4),
            }
            if world.photometry
            else None
        ),
    }


def _fallback_apply_critic_patch(
    builder: PlanetaryWorldBuilder,
    patch_dict: dict[str, Any],
) -> dict[str, Any]:
    """Deterministic fallback patch applier used if SDK v2 `apply_critic_patch` is unavailable."""
    actions = patch_dict.get("actions", [])
    applied: list[dict[str, Any]] = []
    for raw_act in actions:
        act = raw_act.model_dump() if hasattr(raw_act, "model_dump") else dict(raw_act)
        kind = act.get("action")
        if kind == "delete_boulders_in_roi":
            cx = float(act["center_x_m"])
            cy = float(act["center_y_m"])
            rad = float(act.get("radius_m", 4.0))
            before_n = len(builder._boulders)
            builder._boulders = [
                b for b in builder._boulders if math.hypot(b.x_m - cx, b.y_m - cy) > rad
            ]
            applied.append({"action": kind, "removed": before_n - len(builder._boulders)})
        elif kind == "add_boulder":
            b = builder.instantiate_boulder_from_shadow(
                x_m=float(act["x_m"]),
                y_m=float(act["y_m"]),
                shadow_len_m=float(act.get("shadow_len_m", 1.5)),
                major_axis_m=float(act.get("major_axis_m", 1.2)),
                yaw_deg=float(act.get("yaw_deg", 0.0)),
                morphology=act.get("morphology", "angular_basalt"),
                burial_ratio=float(act.get("burial_ratio", 0.25)),
                source="critic_patch",
            )
            applied.append({"action": kind, "boulder_id": b.boulder_id, "height_m": b.height_m})
        elif kind == "paint_soil_patch":
            unit: GeologicUnit = act["geologic_unit"]
            params = get_unit_nominal_params(unit)
            if "stiffness_scale_lambda" in act or "friction_delta_deg" in act:
                params = apply_unit_manifold_adjustment(
                    unit,
                    params,
                    stiffness_scale_lambda=float(act.get("stiffness_scale_lambda", 1.0)),
                    friction_delta_deg=float(act.get("friction_delta_deg", 0.0)),
                )
            poly = [tuple(map(float, pt)) for pt in act["polygon_local_m"]]
            patch_id = act.get("patch_id") or f"critic_patch_{len(builder._patches) + 1:03d}"
            tpatch = TerramechanicsPatch(
                patch_id=patch_id,
                geologic_unit=unit,
                polygon_local_m=poly,
                crism_mineral_signature=act.get("crism_mineral_signature", {}),
                ripple_wavelength_m=act.get("ripple_wavelength_m"),
                params=params,
                is_rigid_override=bool(act.get("is_rigid_override", unit == "exposed_bedrock")),
                priority=int(act.get("priority", 10)),
            )
            builder.paint_terramechanics_patch(tpatch)
            applied.append({"action": kind, "patch_id": patch_id, "unit": unit})
        elif kind == "adjust_soil_manifold":
            unit = act["geologic_unit"]
            lam = float(act.get("stiffness_scale_lambda", 1.0))
            dphi = float(act.get("friction_delta_deg", 0.0))
            updated_count = 0
            for idx, existing in enumerate(builder._patches):
                if existing.geologic_unit == unit:
                    new_p = apply_unit_manifold_adjustment(unit, existing.params, lam, dphi)
                    builder._patches[idx] = existing.model_copy(update={"params": new_p})
                    updated_count += 1
            if updated_count == 0:
                # Apply across full site polygon as a bounded geologic unit patch
                sx, sy = builder.spec.size_xy_m
                x0, y0 = builder.x_origin_m, builder.y_origin_m
                full_poly = [(x0, y0), (x0 + sx, y0), (x0 + sx, y0 + sy), (x0, y0 + sy)]
                base_p = get_unit_nominal_params(unit)
                new_p = apply_unit_manifold_adjustment(unit, base_p, lam, dphi)
                builder.paint_terramechanics_patch(
                    TerramechanicsPatch(
                        patch_id=f"manifold_{unit}_{len(builder._patches) + 1:02d}",
                        geologic_unit=unit,
                        polygon_local_m=full_poly,
                        params=new_p,
                        is_rigid_override=(unit == "exposed_bedrock"),
                        priority=5,
                    )
                )
                updated_count = 1
            applied.append(
                {"action": kind, "unit": unit, "updated_patches": updated_count, "lambda": lam, "delta_phi": dphi}
            )
        elif kind == "tune_hapke":
            cur = builder.photometry or builder.configure_hapke_photometry()
            builder.configure_hapke_photometry(
                dust_tau=float(act.get("dust_tau", cur.dust_tau)),
                default_w=float(act.get("default_w", cur.default_w)),
                default_b=float(act.get("default_b", cur.default_b)),
            )
            applied.append({"action": kind})
        elif kind == "enable_tar_fft_filter":
            builder.metadata["tar_fft_enabled"] = True
            applied.append({"action": kind, "tar_fft_enabled": True})
        elif kind == "scale_boulder_heights":
            scale = float(act.get("height_scale", 1.0))
            scale = max(0.35, min(2.5, scale))
            for idx, b in enumerate(builder._boulders):
                nh = max(0.08, min(14.5, b.height_m * scale))
                a, b_ax, _ = b.semi_axes_m
                builder._boulders[idx] = b.model_copy(
                    update={"height_m": round(nh, 4), "semi_axes_m": (a, b_ax, round(0.5 * nh, 4))}
                )
            applied.append({"action": kind, "scale": scale, "count": len(builder._boulders)})
        else:
            raise ValueError(f"Unsupported WorldPatch action: {kind}")
    return {"applied_count": len(applied), "details": applied}


def apply_world_patch_safe(
    builder: PlanetaryWorldBuilder,
    patch_dict: dict[str, Any],
) -> tuple[bool, dict[str, Any]]:
    """Apply a WorldPatch atomically via SDK `apply_critic_patch` with rollback on failure."""
    snapshot_world = builder.build_world_spec()
    snapshot_dtm = builder.dtm_array
    snapshot_res = builder.dtm_res_m
    snapshot_orig = (builder.x_origin_m, builder.y_origin_m)

    normalized = copy.deepcopy(patch_dict)
    # De-anonymize site_id so VLM proposals built on `mars_tile_XX` match builder.spec.site_id
    normalized["site_id"] = builder.spec.site_id
    if not normalized.get("patch_id"):
        it = int(normalized.get("iteration", 0))
        normalized["patch_id"] = f"{builder.spec.site_id}_iter{it:02d}"
    if "author" not in normalized:
        normalized["author"] = "local_vlm"
    normalized.pop("teacher_reasoning", None)

    patch_model_cls = get_world_patch_model()
    try:
        patch_obj = patch_model_cls.model_validate(normalized)
        if hasattr(builder, "apply_critic_patch"):
            result = builder.apply_critic_patch(patch_obj)
        else:
            result = _fallback_apply_critic_patch(builder, patch_obj.model_dump())
        # Force full WorldSpec validation after mutation to guarantee physical legality
        _ = builder.build_world_spec()
        return True, (result if isinstance(result, dict) else {"result": result})
    except Exception as exc:
        # Atomic rollback
        restored = PlanetaryWorldBuilder.from_world_spec(
            snapshot_world, blind_guard=builder.blind_guard
        )
        builder._boulders = restored._boulders
        builder._patches = restored._patches
        builder.photometry = restored.photometry
        builder.metadata = restored.metadata
        builder.default_geologic_unit = restored.default_geologic_unit
        builder.dtm_array = snapshot_dtm
        builder.dtm_res_m = snapshot_res
        builder.x_origin_m, builder.y_origin_m = snapshot_orig
        return False, {"error": f"{type(exc).__name__}: {exc}"}


def _restore_builder_from_world(
    builder: PlanetaryWorldBuilder, world_spec: WorldSpec
) -> None:
    """Restore builder mutable fields from a validated `WorldSpec` while preserving DTM cache."""
    dtm_arr = builder.dtm_array
    dtm_res = builder.dtm_res_m
    x0, y0 = builder.x_origin_m, builder.y_origin_m
    restored = PlanetaryWorldBuilder.from_world_spec(
        world_spec, blind_guard=builder.blind_guard
    )
    builder._boulders = restored._boulders
    builder._patches = restored._patches
    builder.photometry = restored.photometry
    builder.metadata = restored.metadata
    builder.default_geologic_unit = restored.default_geologic_unit
    builder.dtm_path = restored.dtm_path
    builder.ortho_path = restored.ortho_path
    builder.dtm_array = dtm_arr
    builder.dtm_res_m = dtm_res
    builder.x_origin_m = x0
    builder.y_origin_m = y0


def _collect_artifact_images(
    eval_meta: dict[str, Any], iter_dir: Path, max_images: int = 4
) -> list[str]:
    """Collect ordered high-signal diagnostic PNG paths produced by TripleOracleEvaluator."""
    ordered: list[str] = []
    seen: set[str] = set()

    def _add(val: Any) -> None:
        if len(ordered) >= max_images:
            return
        if isinstance(val, (str, Path)):
            s_raw = str(val).strip()
            if not s_raw:
                return
            p = Path(s_raw)
            if p.suffix.lower() == ".png" and p.exists():
                # Skip binary shadow masks when rich composite overlays exist
                if p.name.endswith("_shadow_mask.png") or p.name.startswith("real_shadow_mask"):
                    return
                s = str(p)
                if s not in seen:
                    seen.add(s)
                    ordered.append(s)
        elif isinstance(val, (list, tuple)):
            for item in val:
                _add(item)

    arts = eval_meta.get("artifacts") if isinstance(eval_meta.get("artifacts"), dict) else {}
    for container in (arts, eval_meta):
        for key in (
            "comparison_png",
            "orbital_shadow_diff_png",
            "shadow_diff_png",
            "hotspot_grid_png",
            "navcam_overlay_png",
            "scm_trace_png",
            "image_paths",
        ):
            if key in container:
                _add(container[key])

    if iter_dir.exists():
        for name in (
            "oracle1_orbital_shadow_diff.png",
            "orbital_shadow_diff.png",
            "hotspots/residual_hotspots_grid.png",
            "hotspots/hotspot_grid.png",
            "navcam_overlay.png",
            "scm_trace.png",
        ):
            _add(iter_dir / name)
    return ordered


def _invoke_triple_oracle(
    world_spec: WorldSpec,
    site_dir: Path,
    mode: Literal["train_evolve", "blind_test", "lunar_zeroshot"],
    iter_dir: Path,
    iteration: int,
    evaluator: Optional[Any] = None,
) -> tuple[TripleOracleReport, dict[str, Any]]:
    """Invoke `TripleOracleEvaluator.evaluate_detailed(...)` across evaluator signatures."""
    iter_dir.mkdir(parents=True, exist_ok=True)
    if evaluator is None:
        from astrocompile.sim.triple_oracle import TripleOracleEvaluator

        evaluator = TripleOracleEvaluator()

    if hasattr(evaluator, "evaluate_detailed"):
        eval_fn = evaluator.evaluate_detailed
    elif hasattr(evaluator, "evaluate"):
        eval_fn = evaluator.evaluate
    else:
        eval_fn = evaluator

    sig = inspect.signature(eval_fn)
    params = sig.parameters
    kwargs: dict[str, Any] = {}

    if "world_spec" in params:
        kwargs["world_spec"] = world_spec
    elif "world" in params:
        kwargs["world"] = world_spec

    if "site_dir" in params:
        kwargs["site_dir"] = site_dir
    if "mode" in params:
        kwargs["mode"] = mode
    if "out_dir" in params:
        kwargs["out_dir"] = iter_dir
    elif "output_dir" in params:
        kwargs["output_dir"] = iter_dir
    if "iteration" in params:
        kwargs["iteration"] = iteration

    raw = eval_fn(**kwargs)
    if isinstance(raw, tuple) and len(raw) == 2 and isinstance(raw[0], TripleOracleReport):
        report, meta = raw[0], dict(raw[1] or {})
    elif isinstance(raw, TripleOracleReport):
        report = raw
        meta = dict(getattr(evaluator, "last_result", None) or {})
        if "artifacts" not in meta:
            meta["artifacts"] = dict(getattr(evaluator, "last_artifacts", {}) or {})
    elif isinstance(raw, dict) and ("report_model" in raw or "report" in raw):
        rm = raw.get("report_model")
        if isinstance(rm, TripleOracleReport):
            report = rm
        else:
            rep_val = raw["report"]
            report = (
                rep_val
                if isinstance(rep_val, TripleOracleReport)
                else TripleOracleReport.model_validate(rep_val)
            )
        meta = {k: v for k, v in raw.items() if k != "report_model"}
    else:
        raise TypeError(f"Unexpected TripleOracleEvaluator return type: {type(raw)}")

    return report, meta


class CompilationConfig(BaseModel):
    """Execution configuration for `ClosedLoopCompiler`."""

    model_config = ConfigDict(extra="forbid")

    mode: Literal[
        "baseline_bare",
        "baseline_naive_cv",
        "local_vlm",
        "teacher_replay",
        "teacher_interactive",
    ] = "local_vlm"
    skill_tier: Literal["base", "evolved"] = "base"
    max_iters: int = Field(default=4, ge=0, le=8)
    min_improvement_eps: float = Field(default=1e-5, ge=0.0)
    stop_on_pass: bool = False
    vlm_config: VLMConfig = Field(default_factory=VLMConfig)


class TrajectoryStep(BaseModel):
    """Single logged closed-loop iteration step stored in `trajectory.jsonl`."""

    model_config = ConfigDict(extra="forbid")

    site_id: str
    anonymous_site_id: str
    segment_index: Optional[int] = None
    data_split: Literal["train_evolve", "blind_test", "lunar_zeroshot"]
    mode: str
    skill_tier: str
    iteration: int = Field(ge=0)
    before_metrics: dict[str, Any]
    after_metrics: dict[str, Any]
    delta_metrics: dict[str, Optional[float]]
    diagnosis: str = ""
    reasoning_trace: str = ""
    visual_evidence_paths: list[str] = Field(default_factory=list)
    patch_dict: Optional[dict[str, Any]] = None
    patch_apply_ok: bool = True
    patch_apply_result: dict[str, Any] = Field(default_factory=dict)
    accepted_as_best: bool = False
    best_iter_so_far: int = 0
    best_composite_so_far: float = 0.0
    vlm_model: str = ""
    vlm_retries: int = 0
    vlm_latency_s: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    oracle_latency_s: float = 0.0
    timestamp_utc: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


class CompilationResult(BaseModel):
    """Final summary artifact returned by `ClosedLoopCompiler.compile_site()`."""

    model_config = ConfigDict(extra="forbid")

    site_id: str
    anonymous_site_id: str
    segment_index: Optional[int] = None
    data_split: Literal["train_evolve", "blind_test", "lunar_zeroshot"]
    mode: str
    skill_tier: str
    total_iterations: int
    best_iteration: int
    initial_metrics: dict[str, Any]
    best_metrics: dict[str, Any]
    total_deltas: dict[str, Optional[float]]
    total_wall_s: float
    best_world_spec_path: str
    best_oracle_report_path: str
    trajectory_jsonl_path: str
    evolved_priors_summary: Optional[dict[str, Any]] = None


class ClosedLoopCompiler:
    """Architect -> Coder -> Triple-Oracle -> Geo-Critic closed-loop planetary compiler."""

    def __init__(
        self,
        config: Optional[CompilationConfig] = None,
        *,
        vlm_client: Optional[VLMClient] = None,
        evaluator: Optional[Any] = None,
    ) -> None:
        self.config: CompilationConfig = config or CompilationConfig()
        self.vlm_client: Optional[VLMClient] = vlm_client
        self.evaluator: Optional[Any] = evaluator

    def _get_vlm_client(self) -> VLMClient:
        if self.vlm_client is None:
            self.vlm_client = VLMClient(config=self.config.vlm_config)
        return self.vlm_client

    @staticmethod
    def _anonymous_site_id(site_spec: SiteSpec) -> str:
        idx = site_spec.segment_index if site_spec.segment_index is not None else 0
        prefix = "lunar" if site_spec.body == "moon" else "mars"
        return f"{prefix}_tile_{idx:02d}"

    def _initialize_world(
        self,
        site_spec: SiteSpec,
        dtm_path: Path,
        ortho_path: Path,
        site_dir: Path,
        guard: BlindSplitGuard,
        crism_stats: Optional[dict[str, float]] = None,
    ) -> tuple[PlanetaryWorldBuilder, Optional[dict[str, Any]]]:
        """Architect & Coder step (Iteration 0)."""
        evolved_summary: Optional[dict[str, Any]] = None
        if self.config.mode == "baseline_bare":
            builder = init_bare_dtm_world(
                site_spec, dtm_path, ortho_path, blind_guard=guard
            )
            return builder, None

        if self.config.skill_tier == "evolved" and self.config.mode == "local_vlm":
            builder = init_bare_dtm_world(
                site_spec, dtm_path, ortho_path, blind_guard=guard
            )
            evolved_summary = apply_evolved_orbital_priors(
                builder, site_dir=site_dir, crism_stats=crism_stats
            )
            # If evolved priors did not populate boulders (e.g. pre-distillation stub), fall back cleanly
            if not evolved_summary.get("applied", False):
                builder = init_naive_cv_world(
                    site_spec, dtm_path, ortho_path, blind_guard=guard
                )
            return builder, evolved_summary

        # Default initial world for naive_cv, local_vlm(base), teacher_interactive, teacher_replay
        builder = init_naive_cv_world(
            site_spec, dtm_path, ortho_path, blind_guard=guard
        )
        return builder, None

    def _save_iter_state(
        self,
        iter_dir: Path,
        world_spec: WorldSpec,
        report: TripleOracleReport,
        metrics: dict[str, Any],
        extra: Optional[dict[str, Any]] = None,
    ) -> None:
        iter_dir.mkdir(parents=True, exist_ok=True)
        (iter_dir / "world_spec.json").write_text(
            world_spec.model_dump_json(indent=2) + "\n", encoding="utf-8", newline="\n"
        )
        (iter_dir / "oracle_report.json").write_text(
            report.model_dump_json(indent=2) + "\n", encoding="utf-8", newline="\n"
        )
        summary = {"metrics": metrics, **(extra or {})}
        (iter_dir / "iter_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n"
        )

    @staticmethod
    def _append_trajectory(jsonl_path: Path, step: TrajectoryStep) -> None:
        jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        with jsonl_path.open("a", encoding="utf-8", newline="\n") as f:
            f.write(step.model_dump_json() + "\n")

    def compile_site(
        self,
        *,
        site_spec: SiteSpec,
        dtm_path: str | Path,
        ortho_path: str | Path,
        site_dir: str | Path,
        out_dir: str | Path,
        crism_stats: Optional[dict[str, float]] = None,
        teacher_patches: Optional[list[dict[str, Any]]] = None,
    ) -> CompilationResult:
        """Run full closed-loop compilation for one site with strict best-checkpoint selection."""
        t_wall0 = time.perf_counter()
        guard = BlindSplitGuard.from_site(site_spec)
        oracle_mode: Literal["train_evolve", "blind_test", "lunar_zeroshot"] = (
            "blind_test" if guard.is_blind_sealed else site_spec.data_split
        )
        anon_id = self._anonymous_site_id(site_spec)

        dtm_p = Path(dtm_path)
        ortho_p = Path(ortho_path)
        site_p = Path(site_dir)
        out_p = Path(out_dir)
        out_p.mkdir(parents=True, exist_ok=True)

        guard.assert_path_allowed(dtm_p)
        guard.assert_path_allowed(ortho_p)

        traj_path = out_p / "trajectory.jsonl"
        if traj_path.exists():
            traj_path.unlink()

        builder, evolved_summary = self._initialize_world(
            site_spec=site_spec,
            dtm_path=dtm_p,
            ortho_path=ortho_p,
            site_dir=site_p,
            guard=guard,
            crism_stats=crism_stats,
        )

        # --- Iteration 0 evaluation ---
        iter0_dir = out_p / "iter_00"
        t_eval0 = time.perf_counter()
        world0 = builder.build_world_spec()
        report0, meta0 = _invoke_triple_oracle(
            world0, site_p, oracle_mode, iter0_dir, 0, evaluator=self.evaluator
        )
        eval0_s = round(time.perf_counter() - t_eval0, 3)
        guard.assert_oracle_report_allowed(report0)

        metrics0 = _extract_metrics_dict(report0, oracle_mode, eval_meta=meta0)
        images_prev = _collect_artifact_images(meta0, iter0_dir)
        self._save_iter_state(
            iter0_dir, world0, report0, metrics0, extra={"visual_evidence_paths": images_prev}
        )

        best_iter = 0
        best_world = world0
        best_report = report0
        best_metrics = copy.deepcopy(metrics0)
        best_score = float(metrics0["composite_score"])
        best_images = list(images_prev)

        step0 = TrajectoryStep(
            site_id=site_spec.site_id,
            anonymous_site_id=anon_id,
            segment_index=site_spec.segment_index,
            data_split=site_spec.data_split,
            mode=self.config.mode,
            skill_tier=self.config.skill_tier,
            iteration=0,
            before_metrics=metrics0,
            after_metrics=metrics0,
            delta_metrics=_compute_metric_deltas(metrics0, metrics0),
            diagnosis=f"Initial {self.config.mode} ({self.config.skill_tier}) compilation.",
            visual_evidence_paths=images_prev,
            patch_dict=None,
            patch_apply_ok=True,
            patch_apply_result=evolved_summary or {},
            accepted_as_best=True,
            best_iter_so_far=0,
            best_composite_so_far=best_score,
            oracle_latency_s=eval0_s,
        )
        self._append_trajectory(traj_path, step0)

        # Baselines stop right after iteration 0
        if self.config.mode in ("baseline_bare", "baseline_naive_cv"):
            max_iters = 0
        elif self.config.mode == "teacher_replay":
            max_iters = len(teacher_patches or [])
        else:
            max_iters = self.config.max_iters

        history_for_vlm: list[dict[str, Any]] = []
        skill_guide = get_skill_prompt_guide(self.config.skill_tier)
        completed_iters = 0

        for it in range(1, max_iters + 1):
            if self.config.stop_on_pass and best_report.passed_all_gates:
                break

            completed_iters = it
            iter_dir = out_p / f"iter_{it:02d}"
            iter_dir.mkdir(parents=True, exist_ok=True)
            before_metrics = copy.deepcopy(best_metrics)

            patch_dict: Optional[dict[str, Any]] = None
            diagnosis = ""
            reasoning_trace = ""
            vlm_model = ""
            vlm_retries = 0
            vlm_latency = 0.0
            p_tok = 0
            c_tok = 0

            if self.config.mode == "teacher_replay":
                assert teacher_patches is not None
                patch_dict = copy.deepcopy(teacher_patches[it - 1])
                diagnosis = str(patch_dict.get("diagnosis", "Frontier Teacher patch"))
                reasoning_trace = str(patch_dict.get("teacher_reasoning", diagnosis))
                vlm_model = "frontier_multimodal_teacher"
            elif self.config.mode == "local_vlm":
                client = self._get_vlm_client()
                oracle_prompt_metrics = {
                    **best_metrics,
                    "evaluation_mode": oracle_mode,
                    "blind_mode_orbital_only": bool(oracle_mode == "blind_test"),
                    "orbital_hotspots_xy": [
                        {"x_m": round(x, 2), "y_m": round(y, 2), "tag": tag}
                        for x, y, tag in best_report.orbital_hotspots_xy[:8]
                    ],
                    "critic_hints": list(best_report.critic_patch_instructions[:6]),
                }
                vlm_res = client.propose_world_patch(
                    anonymous_site_id=anon_id,
                    iteration=it,
                    oracle_metrics=oracle_prompt_metrics,
                    world_summary=_summarize_world(builder),
                    image_paths=best_images,
                    skill_prompt_guide=skill_guide,
                    history_summary=history_for_vlm[-3:],
                )
                vlm_model = vlm_res.model_used
                vlm_retries = vlm_res.retries_used
                vlm_latency = vlm_res.latency_s
                p_tok = vlm_res.prompt_tokens
                c_tok = vlm_res.completion_tokens
                reasoning_trace = vlm_res.reasoning_trace
                if not vlm_res.valid or vlm_res.patch_dict is None:
                    diagnosis = f"VLM failed schema validation: {vlm_res.error}"
                    step_fail = TrajectoryStep(
                        site_id=site_spec.site_id,
                        anonymous_site_id=anon_id,
                        segment_index=site_spec.segment_index,
                        data_split=site_spec.data_split,
                        mode=self.config.mode,
                        skill_tier=self.config.skill_tier,
                        iteration=it,
                        before_metrics=before_metrics,
                        after_metrics=before_metrics,
                        delta_metrics=_compute_metric_deltas(before_metrics, before_metrics),
                        diagnosis=diagnosis,
                        reasoning_trace=reasoning_trace,
                        visual_evidence_paths=best_images,
                        patch_dict=None,
                        patch_apply_ok=False,
                        patch_apply_result={"error": vlm_res.error},
                        accepted_as_best=False,
                        best_iter_so_far=best_iter,
                        best_composite_so_far=best_score,
                        vlm_model=vlm_model,
                        vlm_retries=vlm_retries,
                        vlm_latency_s=vlm_latency,
                        prompt_tokens=p_tok,
                        completion_tokens=c_tok,
                        oracle_latency_s=0.0,
                    )
                    self._append_trajectory(traj_path, step_fail)
                    history_for_vlm.append(
                        {"iteration": it, "accepted": False, "error": vlm_res.error}
                    )
                    continue
                patch_dict = vlm_res.patch_dict
                diagnosis = str(patch_dict.get("diagnosis", ""))
            else:
                break

            (iter_dir / "proposed_patch.json").write_text(
                json.dumps(patch_dict, indent=2) + "\n", encoding="utf-8", newline="\n"
            )
            apply_ok, apply_result = apply_world_patch_safe(builder, patch_dict)
            if not apply_ok:
                step_err = TrajectoryStep(
                    site_id=site_spec.site_id,
                    anonymous_site_id=anon_id,
                    segment_index=site_spec.segment_index,
                    data_split=site_spec.data_split,
                    mode=self.config.mode,
                    skill_tier=self.config.skill_tier,
                    iteration=it,
                    before_metrics=before_metrics,
                    after_metrics=before_metrics,
                    delta_metrics=_compute_metric_deltas(before_metrics, before_metrics),
                    diagnosis=diagnosis,
                    reasoning_trace=reasoning_trace,
                    visual_evidence_paths=best_images,
                    patch_dict=patch_dict,
                    patch_apply_ok=False,
                    patch_apply_result=apply_result,
                    accepted_as_best=False,
                    best_iter_so_far=best_iter,
                    best_composite_so_far=best_score,
                    vlm_model=vlm_model,
                    vlm_retries=vlm_retries,
                    vlm_latency_s=vlm_latency,
                    prompt_tokens=p_tok,
                    completion_tokens=c_tok,
                    oracle_latency_s=0.0,
                )
                self._append_trajectory(traj_path, step_err)
                history_for_vlm.append(
                    {"iteration": it, "accepted": False, "apply_error": apply_result.get("error")}
                )
                continue

            # Evaluate patched candidate with TripleOracleEvaluator
            t_ev = time.perf_counter()
            cand_world = builder.build_world_spec()
            cand_report, cand_meta = _invoke_triple_oracle(
                cand_world, site_p, oracle_mode, iter_dir, it, evaluator=self.evaluator
            )
            ev_s = round(time.perf_counter() - t_ev, 3)
            guard.assert_oracle_report_allowed(cand_report)

            cand_metrics = _extract_metrics_dict(cand_report, oracle_mode, eval_meta=cand_meta)
            cand_images = _collect_artifact_images(cand_meta, iter_dir)
            cand_score = float(cand_metrics["composite_score"])
            deltas = _compute_metric_deltas(before_metrics, cand_metrics)

            accepted = cand_score > (best_score + self.config.min_improvement_eps)
            if accepted:
                best_iter = it
                best_world = cand_world
                best_report = cand_report
                best_metrics = copy.deepcopy(cand_metrics)
                best_score = cand_score
                best_images = list(cand_images)
            else:
                # Strict rollback to best checkpoint so regressions never cascade
                _restore_builder_from_world(builder, best_world)

            self._save_iter_state(
                iter_dir,
                cand_world,
                cand_report,
                cand_metrics,
                extra={
                    "accepted_as_best": accepted,
                    "deltas": deltas,
                    "visual_evidence_paths": cand_images,
                    "apply_result": apply_result,
                },
            )

            step = TrajectoryStep(
                site_id=site_spec.site_id,
                anonymous_site_id=anon_id,
                segment_index=site_spec.segment_index,
                data_split=site_spec.data_split,
                mode=self.config.mode,
                skill_tier=self.config.skill_tier,
                iteration=it,
                before_metrics=before_metrics,
                after_metrics=cand_metrics,
                delta_metrics=deltas,
                diagnosis=diagnosis,
                reasoning_trace=reasoning_trace,
                visual_evidence_paths=cand_images,
                patch_dict=patch_dict,
                patch_apply_ok=True,
                patch_apply_result=apply_result,
                accepted_as_best=accepted,
                best_iter_so_far=best_iter,
                best_composite_so_far=best_score,
                vlm_model=vlm_model,
                vlm_retries=vlm_retries,
                vlm_latency_s=vlm_latency,
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                oracle_latency_s=ev_s,
            )
            self._append_trajectory(traj_path, step)

            history_for_vlm.append(
                {
                    "iteration": it,
                    "accepted": accepted,
                    "actions": [
                        a.get("action_type") or a.get("action")
                        for a in (patch_dict.get("actions") or [])
                    ],
                    "delta_composite": deltas.get("delta_composite_score"),
                    "delta_shadow_iou": deltas.get("delta_orbital_shadow_iou"),
                    "delta_slip_mae": deltas.get("delta_slip_longitudinal_mae"),
                }
            )

        # Persist best checkpoint artifacts
        best_world_path = out_p / "best_world_spec.json"
        best_report_path = out_p / "best_oracle_report.json"
        best_world_path.write_text(
            best_world.model_dump_json(indent=2) + "\n", encoding="utf-8", newline="\n"
        )
        best_report_path.write_text(
            best_report.model_dump_json(indent=2) + "\n", encoding="utf-8", newline="\n"
        )

        result = CompilationResult(
            site_id=site_spec.site_id,
            anonymous_site_id=anon_id,
            segment_index=site_spec.segment_index,
            data_split=site_spec.data_split,
            mode=self.config.mode,
            skill_tier=self.config.skill_tier,
            total_iterations=completed_iters,
            best_iteration=best_iter,
            initial_metrics=metrics0,
            best_metrics=best_metrics,
            total_deltas=_compute_metric_deltas(metrics0, best_metrics),
            total_wall_s=round(time.perf_counter() - t_wall0, 3),
            best_world_spec_path=str(best_world_path),
            best_oracle_report_path=str(best_report_path),
            trajectory_jsonl_path=str(traj_path),
            evolved_priors_summary=evolved_summary,
        )
        (out_p / "compilation_summary.json").write_text(
            result.model_dump_json(indent=2) + "\n", encoding="utf-8", newline="\n"
        )
        return result

    # --- Interactive Frontier Teacher stepwise API (train_evolve ONLY) ---

    def teacher_init_site(
        self,
        *,
        site_spec: SiteSpec,
        dtm_path: str | Path,
        ortho_path: str | Path,
        site_dir: str | Path,
        out_dir: str | Path,
    ) -> dict[str, Any]:
        """Initialize Iteration 0 for interactive frontier multimodal teacher inspection."""
        guard = BlindSplitGuard.from_site(site_spec)
        guard.assert_ground_truth_access("frontier_teacher_interactive_session")

        out_p = Path(out_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        traj_path = out_p / "trajectory.jsonl"
        if traj_path.exists():
            traj_path.unlink()

        builder = init_naive_cv_world(
            site_spec, Path(dtm_path), Path(ortho_path), blind_guard=guard
        )
        iter0_dir = out_p / "iter_00"
        t0 = time.perf_counter()
        world0 = builder.build_world_spec()
        report0, meta0 = _invoke_triple_oracle(
            world0, Path(site_dir), "train_evolve", iter0_dir, 0, evaluator=self.evaluator
        )
        ev_s = round(time.perf_counter() - t0, 3)

        metrics0 = _extract_metrics_dict(report0, "train_evolve", eval_meta=meta0)
        images0 = _collect_artifact_images(meta0, iter0_dir)
        self._save_iter_state(
            iter0_dir, world0, report0, metrics0, extra={"visual_evidence_paths": images0}
        )

        # Persist best checkpoint pointers
        (out_p / "best_world_spec.json").write_text(
            world0.model_dump_json(indent=2) + "\n", encoding="utf-8", newline="\n"
        )
        (out_p / "best_oracle_report.json").write_text(
            report0.model_dump_json(indent=2) + "\n", encoding="utf-8", newline="\n"
        )
        state = {
            "site_id": site_spec.site_id,
            "anonymous_site_id": self._anonymous_site_id(site_spec),
            "segment_index": site_spec.segment_index,
            "data_split": site_spec.data_split,
            "site_dir": str(site_dir),
            "last_iteration": 0,
            "best_iteration": 0,
            "initial_metrics": metrics0,
            "best_metrics": metrics0,
            "best_images": images0,
            "world_summary": _summarize_world(builder),
            "hotspots_xy": [
                {"x_m": round(x, 2), "y_m": round(y, 2), "tag": tag}
                for x, y, tag in report0.orbital_hotspots_xy[:10]
            ],
        }
        (out_p / "teacher_state.json").write_text(
            json.dumps(state, indent=2) + "\n", encoding="utf-8", newline="\n"
        )

        step0 = TrajectoryStep(
            site_id=site_spec.site_id,
            anonymous_site_id=state["anonymous_site_id"],
            segment_index=site_spec.segment_index,
            data_split=site_spec.data_split,
            mode="teacher_interactive",
            skill_tier="frontier_teacher",
            iteration=0,
            before_metrics=metrics0,
            after_metrics=metrics0,
            delta_metrics=_compute_metric_deltas(metrics0, metrics0),
            diagnosis="Initial naive CV baseline before Frontier Teacher visual inspection.",
            visual_evidence_paths=images0,
            patch_dict=None,
            patch_apply_ok=True,
            accepted_as_best=True,
            best_iter_so_far=0,
            best_composite_so_far=float(metrics0["composite_score"]),
            vlm_model="frontier_multimodal_teacher",
            oracle_latency_s=ev_s,
        )
        self._append_trajectory(traj_path, step0)
        return state

    def teacher_apply_patch(
        self,
        *,
        out_dir: str | Path,
        patch_dict: dict[str, Any],
        teacher_reasoning: str = "",
        site_dir: Optional[str | Path] = None,
    ) -> dict[str, Any]:
        """Apply ONE Frontier Teacher WorldPatch to the current best checkpoint and re-evaluate."""
        out_p = Path(out_dir)
        state = json.loads((out_p / "teacher_state.json").read_text(encoding="utf-8"))
        best_world = PlanetaryWorldBuilder.load_world_spec(out_p / "best_world_spec.json")
        guard = BlindSplitGuard.from_site(best_world.site)
        guard.assert_ground_truth_access("frontier_teacher_interactive_patch")

        builder = PlanetaryWorldBuilder.from_world_spec(best_world, blind_guard=guard)
        if best_world.dtm_path:
            sx, sy = float(best_world.site.size_xy_m[0]), float(best_world.site.size_xy_m[1])
            builder.load_base_dtm(
                best_world.dtm_path,
                micro_roughness_rms_m=best_world.micro_roughness_rms_m,
                x_origin_m=-0.5 * sx,
                y_origin_m=-0.5 * sy,
            )

        next_iter = int(state["last_iteration"]) + 1
        iter_dir = out_p / f"iter_{next_iter:02d}"
        iter_dir.mkdir(parents=True, exist_ok=True)
        (iter_dir / "teacher_patch.json").write_text(
            json.dumps(patch_dict, indent=2) + "\n", encoding="utf-8", newline="\n"
        )

        before_metrics = copy.deepcopy(state["best_metrics"])
        best_score = float(before_metrics["composite_score"])
        apply_ok, apply_result = apply_world_patch_safe(builder, patch_dict)
        if not apply_ok:
            raise RuntimeError(f"Teacher patch failed to apply cleanly: {apply_result}")

        site_p = Path(site_dir or state["site_dir"])
        t0 = time.perf_counter()
        cand_world = builder.build_world_spec()
        cand_report, cand_meta = _invoke_triple_oracle(
            cand_world, site_p, "train_evolve", iter_dir, next_iter, evaluator=self.evaluator
        )
        ev_s = round(time.perf_counter() - t0, 3)

        cand_metrics = _extract_metrics_dict(cand_report, "train_evolve", eval_meta=cand_meta)
        cand_images = _collect_artifact_images(cand_meta, iter_dir)
        deltas = _compute_metric_deltas(before_metrics, cand_metrics)
        cand_score = float(cand_metrics["composite_score"])
        accepted = cand_score > (best_score + self.config.min_improvement_eps)

        self._save_iter_state(
            iter_dir,
            cand_world,
            cand_report,
            cand_metrics,
            extra={
                "accepted_as_best": accepted,
                "deltas": deltas,
                "visual_evidence_paths": cand_images,
                "apply_result": apply_result,
                "teacher_reasoning": teacher_reasoning,
            },
        )

        state["last_iteration"] = next_iter
        if accepted:
            state["best_iteration"] = next_iter
            state["best_metrics"] = cand_metrics
            state["best_images"] = cand_images
            state["world_summary"] = _summarize_world(builder)
            state["hotspots_xy"] = [
                {"x_m": round(x, 2), "y_m": round(y, 2), "tag": tag}
                for x, y, tag in cand_report.orbital_hotspots_xy[:10]
            ]
            (out_p / "best_world_spec.json").write_text(
                cand_world.model_dump_json(indent=2) + "\n", encoding="utf-8", newline="\n"
            )
            (out_p / "best_oracle_report.json").write_text(
                cand_report.model_dump_json(indent=2) + "\n", encoding="utf-8", newline="\n"
            )

        (out_p / "teacher_state.json").write_text(
            json.dumps(state, indent=2) + "\n", encoding="utf-8", newline="\n"
        )

        step = TrajectoryStep(
            site_id=best_world.site.site_id,
            anonymous_site_id=state["anonymous_site_id"],
            segment_index=best_world.site.segment_index,
            data_split=best_world.site.data_split,
            mode="teacher_interactive",
            skill_tier="frontier_teacher",
            iteration=next_iter,
            before_metrics=before_metrics,
            after_metrics=cand_metrics,
            delta_metrics=deltas,
            diagnosis=str(patch_dict.get("diagnosis", "")),
            reasoning_trace=teacher_reasoning or str(patch_dict.get("diagnosis", "")),
            visual_evidence_paths=cand_images,
            patch_dict=patch_dict,
            patch_apply_ok=True,
            patch_apply_result=apply_result,
            accepted_as_best=accepted,
            best_iter_so_far=int(state["best_iteration"]),
            best_composite_so_far=float(state["best_metrics"]["composite_score"]),
            vlm_model="frontier_multimodal_teacher",
            oracle_latency_s=ev_s,
        )
        self._append_trajectory(out_p / "trajectory.jsonl", step)

        # Also update compilation_summary.json so downstream summarizer reads Teacher seamlessly
        summary = CompilationResult(
            site_id=best_world.site.site_id,
            anonymous_site_id=state["anonymous_site_id"],
            segment_index=best_world.site.segment_index,
            data_split=best_world.site.data_split,
            mode="teacher_interactive",
            skill_tier="frontier_teacher",
            total_iterations=next_iter,
            best_iteration=int(state["best_iteration"]),
            initial_metrics=state["initial_metrics"],
            best_metrics=state["best_metrics"],
            total_deltas=_compute_metric_deltas(state["initial_metrics"], state["best_metrics"]),
            total_wall_s=ev_s,
            best_world_spec_path=str(out_p / "best_world_spec.json"),
            best_oracle_report_path=str(out_p / "best_oracle_report.json"),
            trajectory_jsonl_path=str(out_p / "trajectory.jsonl"),
        )
        (out_p / "compilation_summary.json").write_text(
            summary.model_dump_json(indent=2) + "\n", encoding="utf-8", newline="\n"
        )
        return {
            "iteration": next_iter,
            "accepted_as_best": accepted,
            "before_metrics": before_metrics,
            "after_metrics": cand_metrics,
            "deltas": deltas,
            "best_iteration": state["best_iteration"],
            "best_metrics": state["best_metrics"],
            "visual_evidence_paths": cand_images,
        }
