"""Base deterministic skills for un-evolved AstroCompile world initialization and patching.

These primitives establish the pre-evolution compilation baselines:
  1. `init_bare_dtm_world`: Bare 1m HiRISE DTM + uniform Martian cohesive regolith (0 boulders).
  2. `init_naive_cv_world`: Bare DTM + static CV boulder detection (without TAR FFT filtering).
  3. Minimal rule helpers and base VLM prompt guidance (without evolved Mars physical priors).
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from astrocompile.schemas import (
    BlindSplitGuard,
    GeologicUnit,
    SiteSpec,
    TerramechanicsPatch,
)
from astrocompile.sdk.shadow_inversion import detect_boulders_from_hirise_ortho
from astrocompile.sdk.terramechanics import get_unit_nominal_params
from astrocompile.sdk.world_builder import PlanetaryWorldBuilder


@dataclass(frozen=True)
class SkillMetadata:
    """Structured descriptor for an executable AstroCompile skill."""

    name: str
    tier: str  # "base" or "evolved"
    description: str
    trigger_symptom: str
    callable_fn: Callable[..., Any]
    version: str = "1.0.0"


class SkillRegistry:
    """Registry of inspectable deterministic skills exposed to compiler loops and evolvers."""

    def __init__(self) -> None:
        self._skills: dict[str, SkillMetadata] = {}

    def register(self, meta: SkillMetadata) -> None:
        self._skills[meta.name] = meta

    def get(self, name: str) -> SkillMetadata:
        if name not in self._skills:
            raise KeyError(f"Skill '{name}' not found in registry")
        return self._skills[name]

    def list_skills(self) -> list[SkillMetadata]:
        return list(self._skills.values())

    def names(self) -> list[str]:
        return list(self._skills.keys())

    def format_for_prompt(self) -> str:
        if not self._skills:
            return "(no registered skills)"
        lines = []
        for meta in self._skills.values():
            lines.append(
                f"- `{meta.name}` [{meta.tier}]: {meta.description} "
                f"(trigger: {meta.trigger_symptom})"
            )
        return "\n".join(lines)


def init_bare_dtm_world(
    site_spec: SiteSpec,
    dtm_path: str | Path,
    ortho_path: str | Path,
    *,
    blind_guard: Optional[BlindSplitGuard] = None,
    default_unit: Optional[GeologicUnit] = None,
    micro_roughness_rms_m: float = 0.015,
    x_origin_m: Optional[float] = None,
    y_origin_m: Optional[float] = None,
) -> PlanetaryWorldBuilder:
    """Initialize a bare-DTM world with zero 3D boulders and uniform default regolith.

    Defaults to centered Local Level Frame `[-size_x/2, +size_x/2] x [-size_y/2, +size_y/2]`
    matching PyChrono SCM and Mitsuba 3 Hapke site coordinate conventions.
    """
    guard = blind_guard or BlindSplitGuard.from_site(site_spec)
    guard.assert_path_allowed(dtm_path)
    guard.assert_path_allowed(ortho_path)

    x0 = -0.5 * float(site_spec.size_xy_m[0]) if x_origin_m is None else float(x_origin_m)
    y0 = -0.5 * float(site_spec.size_xy_m[1]) if y_origin_m is None else float(y_origin_m)

    builder = PlanetaryWorldBuilder(
        spec=site_spec,
        blind_guard=guard,
        default_geologic_unit=default_unit,
    )
    builder.load_base_dtm(
        dtm_path,
        micro_roughness_rms_m=micro_roughness_rms_m,
        x_origin_m=x0,
        y_origin_m=y0,
    )
    builder.ortho_path = str(ortho_path)
    builder.configure_hapke_photometry(albedo_raster_path=str(ortho_path))
    # Seed a priority-0 full-site background patch so AdjustSoilManifoldAction always has a target
    sx, sy = float(site_spec.size_xy_m[0]), float(site_spec.size_xy_m[1])
    bg_unit = builder.default_geologic_unit
    builder.paint_terramechanics_patch(
        TerramechanicsPatch(
            patch_id="bg_default_regolith",
            geologic_unit=bg_unit,
            polygon_local_m=[(x0, y0), (x0 + sx, y0), (x0 + sx, y0 + sy), (x0, y0 + sy)],
            params=get_unit_nominal_params(bg_unit),
            is_rigid_override=(bg_unit == "exposed_bedrock"),
            priority=0,
        )
    )
    builder.metadata["init_skill"] = "init_bare_dtm_world"
    builder.metadata["tar_fft_enabled"] = False
    return builder


def _read_ortho_array(ortho_path: str | Path) -> tuple[np.ndarray, Optional[float]]:
    """Read a single-band HiRISE/LROC ortho GeoTIFF into a 2D float32/uint8 numpy array."""
    import rasterio

    with rasterio.open(Path(ortho_path)) as src:
        band = src.read(1)
        res = float(abs(src.transform.a)) if src.transform is not None else None
        if src.nodata is not None:
            valid = band != src.nodata
            if np.any(valid):
                fill = np.median(band[valid])
                band = np.where(valid, band, fill)
        return np.asarray(band), res


def init_naive_cv_world(
    site_spec: SiteSpec,
    dtm_path: str | Path,
    ortho_path: str | Path,
    *,
    blind_guard: Optional[BlindSplitGuard] = None,
    default_unit: Optional[GeologicUnit] = None,
    micro_roughness_rms_m: float = 0.015,
    max_boulders: int = 150,
    x_origin_m: Optional[float] = None,
    y_origin_m: Optional[float] = None,
) -> PlanetaryWorldBuilder:
    """Initialize a static-CV world using orbital shadow detection without TAR masking."""
    builder = init_bare_dtm_world(
        site_spec=site_spec,
        dtm_path=dtm_path,
        ortho_path=ortho_path,
        blind_guard=blind_guard,
        default_unit=default_unit,
        micro_roughness_rms_m=micro_roughness_rms_m,
        x_origin_m=x_origin_m,
        y_origin_m=y_origin_m,
    )

    ortho_arr, ortho_res = _read_ortho_array(ortho_path)
    det_sig = inspect.signature(detect_boulders_from_hirise_ortho)
    det_kwargs: dict[str, Any] = {}
    if "max_boulders" in det_sig.parameters:
        det_kwargs["max_boulders"] = max_boulders
    if "filter_ripples" in det_sig.parameters:
        det_kwargs["filter_ripples"] = False
    builder.detect_and_add_boulders_from_hirise(
        ortho=ortho_arr,
        ortho_path=str(ortho_path),
        ortho_res_m=ortho_res or site_spec.ortho_resolution_m,
        **det_kwargs,
    )
    builder.metadata["init_skill"] = "init_naive_cv_world"
    builder.metadata["tar_fft_enabled"] = False
    return builder


def suggest_boulder_cleanup_actions(
    hotspots_xy: list[tuple[float, float, str]],
    *,
    delete_radius_m: float = 4.0,
    default_add_shadow_len_m: float = 1.6,
    default_add_major_axis_m: float = 1.4,
    max_actions: int = 4,
) -> list[dict[str, Any]]:
    """Convert raw orbital shadow hotspots into simple boulder add/delete WorldPatch actions."""
    actions: list[dict[str, Any]] = []
    for x_m, y_m, tag in hotspots_xy:
        if len(actions) >= max_actions:
            break
        tag_l = str(tag).lower()
        if "excess" in tag_l or "false_positive" in tag_l or "fp" in tag_l:
            cx, cy = float(x_m), float(y_m)
            r = float(delete_radius_m)
            actions.append(
                {
                    "action_type": "delete_boulders_in_roi",
                    "x_min_m": round(cx - r, 2),
                    "x_max_m": round(cx + r, 2),
                    "y_min_m": round(cy - r, 2),
                    "y_max_m": round(cy + r, 2),
                }
            )
        elif "missing" in tag_l or "false_negative" in tag_l or "fn" in tag_l:
            actions.append(
                {
                    "action_type": "add_boulder",
                    "x_m": round(float(x_m), 2),
                    "y_m": round(float(y_m), 2),
                    "shadow_len_m": float(default_add_shadow_len_m),
                    "major_axis_m": float(default_add_major_axis_m),
                    "yaw_deg": 0.0,
                    "morphology": "angular_basalt",
                    "burial_ratio": 0.25,
                }
            )
    return actions


def suggest_soil_manifold_action(
    geologic_unit: GeologicUnit,
    sim_slip: float,
    real_slip: float,
    *,
    deadband: float = 0.02,
) -> Optional[dict[str, Any]]:
    """Compute a conservative bounded 2-DOF soil manifold adjustment from slip residual."""
    err = float(sim_slip) - float(real_slip)
    if abs(err) <= deadband:
        return None
    if err > 0.0:
        # Simulated slip is too HIGH -> soil is too soft/slippery -> increase stiffness & friction
        scale = min(1.8, 1.0 + min(0.8, 2.5 * err))
        delta_phi = min(4.0, 12.0 * err)
        reason = (
            f"Simulated slip ({sim_slip:.3f}) exceeds observed ({real_slip:.3f}); "
            f"stiffen {geologic_unit} and increase internal friction."
        )
    else:
        # Simulated slip is too LOW -> soil is too stiff -> reduce stiffness & friction
        mag = abs(err)
        scale = max(0.45, 1.0 - min(0.55, 2.5 * mag))
        delta_phi = -min(4.0, 12.0 * mag)
        reason = (
            f"Simulated slip ({sim_slip:.3f}) underpredicts observed ({real_slip:.3f}); "
            f"soften {geologic_unit} and decrease internal friction."
        )
    return {
        "action_type": "adjust_soil_manifold",
        "target_unit": geologic_unit,
        "stiffness_scale_lambda": round(scale, 3),
        "friction_delta_deg": round(delta_phi, 2),
        "apply_to_all_patches": False,
    }


BASE_SKILL_PROMPT_GUIDE: str = """
You are the Geo-Critic inside AstroCompile, an orbital-to-physics planetary world compiler.
Inspect the provided multi-panel residual images and quantitative Triple-Oracle metrics, then emit ONE strict JSON WorldPatch to reduce physical and photometric residuals.

Coordinate & Physics Conventions:
- Local Level Frame: X = East [m], Y = North [m], centered at `(0, 0)` spanning `[-size_x/2, +size_x/2] x [-size_y/2, +size_y/2]` (e.g., `[-75, +75] m` for a 150m tile).
- Orbital Shadow Residual Panel: compare real orbital image vs rendered Hapke simulation under the exact sun azimuth/elevation. Blue/excess regions indicate simulated shadows absent in reality (false-positive boulders or oversized boulders); red/missing regions indicate real shadows missing in simulation (undetected boulders or undersized boulders).
- Terramechanics Constraints (JPL physical bounds): NEVER invent unphysical soil numbers. Adjust soil strictly via legal geologic units (`exposed_bedrock`, `fractured_pavement`, `cohesive_regolith`, `loose_aeolian_sand`, `tar_megaripple`, `dust_mantled_slope`, `lunar_highland_regolith`) and 2-DOF manifold adjustments (`stiffness_scale_lambda`, `friction_delta_deg`).
- Keep edits surgical (1 to 6 high-confidence actions per iteration) and justify every action with visual or quantitative evidence.
""".strip()


BASE_SKILL_REGISTRY = SkillRegistry()
BASE_SKILL_REGISTRY.register(
    SkillMetadata(
        name="init_bare_dtm_world",
        tier="base",
        description="Load 1m HiRISE DTM with uniform default regolith and zero boulders.",
        trigger_symptom="bare_baseline",
        callable_fn=init_bare_dtm_world,
    )
)
BASE_SKILL_REGISTRY.register(
    SkillMetadata(
        name="init_naive_cv_world",
        tier="base",
        description="Detect orbital shadow blobs using static CV without ripple filtering.",
        trigger_symptom="naive_cv_baseline",
        callable_fn=init_naive_cv_world,
    )
)
BASE_SKILL_REGISTRY.register(
    SkillMetadata(
        name="suggest_boulder_cleanup_actions",
        tier="base",
        description="Map orbital FP/FN hotspots to basic delete/add boulder actions.",
        trigger_symptom="orbital_shadow_hotspots",
        callable_fn=suggest_boulder_cleanup_actions,
    )
)
BASE_SKILL_REGISTRY.register(
    SkillMetadata(
        name="suggest_soil_manifold_action",
        tier="base",
        description="Apply conservative 2-DOF Bekker-Wong stiffness/friction shift from slip error.",
        trigger_symptom="slip_residual",
        callable_fn=suggest_soil_manifold_action,
    )
)
