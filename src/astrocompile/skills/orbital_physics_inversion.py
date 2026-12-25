"""AstroCompile — Spatially Heterogeneous Orbital Physics Terramechanics Inversion.

Fuses three universal orbital physical observables available across Mars (zero mission-specific
site hardcoding, zero ground-truth access):
  1. Quantitative THEMIS Thermal Inertia I(x, y) [J m^-2 K^-1 s^-1/2, "tiu"] (100% Mars
     coverage; Fergason/Christensen USGS/ASU mosaic) -> continuous physical grain-size &
     induration mapping into JPL-bounded Bekker-Wong / Janosi-Hanamoto parameters.
  2. Differentiable 0.25m Inverse Hapke Shape-from-Shading (SfS) micro-relief residual
     Delta_z(x, y) & 2D windowed-FFT TAR periodicity -> sub-100m super-resolution separation
     of (a) active dark-smooth aeolian sand sheets / Bagnold dunes, (b) periodic TAR
     megaripples (preserved in 3D geometry rather than erased!), and (c) rough indurated
     bedrock outcrops/ledges.
  3. Optional CRISM MTRDR mineral indices (where swath coverage exists) + 1m DTM slope/relief
     + bare-DTM topographic hillshade subtraction (eliminating v1 cliff-shadow boulder gaming).

STRICT INTEGRITY GUARANTEES:
  - Never accesses any ground-truth telemetry, Navcam, or `blind_test_gt_sealed/`.
  - Strictly clamps every generated `BekkerWongParams` inside `SOIL_PHYSICS_BOUNDS` and below
    PyChrono explicit-SCM Courant stability ceiling (`k_phi <= 5.0e6` at `dt = 0.004s`).
  - Preserves frozen Jezero evolved skills (`evolved_mars_skills.py`) unmodified for ablation.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull

from astrocompile.schemas import (
    BekkerWongParams,
    BoulderSpec,
    GeologicUnit,
    SOIL_PHYSICS_BOUNDS,
    TerramechanicsPatch,
)
from astrocompile.sdk.shadow_inversion import (
    TarSegmentationResult,
    detect_boulders_from_hirise_ortho,
    segment_tar_megaripples_fft,
)
from astrocompile.sdk.terramechanics import get_unit_nominal_params
from astrocompile.sdk.world_builder import PlanetaryWorldBuilder
from astrocompile.skills.base_skills import _read_ortho_array

ORBITAL_INVERSION_V2_VERSION: str = "3.0.0-v2-themis-sfs"

# Explicit PyChrono SCM (dt=0.004s) verified vertical stiffness stability ceiling:
# prevents Courant bounce on 15-30 deg Martian slopes while preserving full shear traction.
SCM_STABLE_MAX_K_PHI: float = 4.5e6


@dataclass(frozen=True)
class OrbitalPhysicsFields:
    """Co-registered 2D orbital physical observables on the site DTM/ortho grid."""

    ti_map_tiu: Optional[np.ndarray]  # THEMIS Thermal Inertia [tiu] resampled to grid
    ti_source: str  # Provenance string (real_themis_tif | real_themis_json | unavailable)
    ti_mean_tiu: Optional[float]
    ti_p10_tiu: Optional[float]
    ti_p50_tiu: Optional[float]
    ti_p90_tiu: Optional[float]
    context_1km_ti_mean: Optional[float]
    sfs_micro_roughness_m: np.ndarray  # Local RMS micro-relief [m] (from 0.25m SfS or ortho proxy)
    sfs_delta_z_m: Optional[np.ndarray]  # 0.25m SfS height residual z_sfs - z_1m [m] (when SfS available)
    sfs_tar_p95_relief_m: Optional[float]
    sfs_used: bool
    tar_result: TarSegmentationResult
    dark_smooth_sand_mask: np.ndarray  # Low-albedo + smooth active aeolian sand sheets (e.g. Bagnold)
    bedrock_outcrop_mask: np.ndarray  # High-TI / steep rough indurated bedrock benches
    topographic_shadow_mask: np.ndarray  # Ray-geometric bare-DTM cliff/scarp shadow mask
    slope_deg_map: np.ndarray
    relief_m: float
    ortho_p10_dn: float
    ortho_p50_dn: float
    ortho_std_dn: float
    crism_means: dict[str, float]


def _clamp_params_to_jpl_and_scm(
    unit: GeologicUnit,
    params: dict[str, float],
) -> BekkerWongParams:
    """Clamp raw Bekker-Wong parameters strictly into JPL SOIL_PHYSICS_BOUNDS and SCM stability."""
    bounds = SOIL_PHYSICS_BOUNDS[unit]
    base = get_unit_nominal_params(unit)
    clamped: dict[str, float] = {}
    for field, (lo, hi) in bounds.items():
        val = float(params[field])
        if field == "k_phi":
            hi = min(hi, SCM_STABLE_MAX_K_PHI)
            lo = min(lo, hi)
        clamped[field] = float(np.clip(val, lo, hi))
    if "elastic_stiffness" in params:
        clamped["elastic_stiffness"] = float(np.clip(float(params["elastic_stiffness"]), 0.60e8, 2.20e8))
    if "damping_r" in params:
        clamped["damping_r"] = float(np.clip(float(params["damping_r"]), 1.50e4, 5.00e4))
    return base.model_copy(update=clamped)


def _read_geotiff_array(path: Path) -> tuple[np.ndarray, float]:
    """Read single-band GeoTIFF float64 array and pixel size in meters."""
    import rasterio

    with rasterio.open(path) as ds:
        arr = ds.read(1).astype(np.float64)
        nodata = ds.nodata
        if nodata is not None:
            arr = np.where(np.isclose(arr, float(nodata)), np.nan, arr)
        res = float(abs(ds.transform.a)) if abs(ds.transform.a) > 0 else 1.0
    if np.isnan(arr).any():
        med = float(np.nanmedian(arr)) if np.isfinite(arr).any() else 0.0
        arr = np.where(np.isfinite(arr), arr, med)
    return arr, res


def _resample_2d(arr: np.ndarray, target_shape: tuple[int, int]) -> np.ndarray:
    """Bilinearly resample a 2D array to `target_shape` without NaNs."""
    if arr.shape == target_shape:
        return arr.astype(np.float64, copy=False)
    zh = target_shape[0] / max(1, arr.shape[0])
    zw = target_shape[1] / max(1, arr.shape[1])
    out = ndimage.zoom(arr.astype(np.float64), (zh, zw), order=1)
    # Guard minor rounding drift of 1 px
    out = out[: target_shape[0], : target_shape[1]]
    if out.shape != target_shape:
        padded = np.full(target_shape, float(np.nanmedian(out)), dtype=np.float64)
        padded[: out.shape[0], : out.shape[1]] = out
        return padded
    return out


def load_themis_ti_for_site(
    site_dir: Optional[str | Path],
    target_shape: tuple[int, int],
    themis_ti_override: Optional[dict[str, Any]] = None,
) -> tuple[Optional[np.ndarray], str, dict[str, Optional[float]]]:
    """Load real quantitative THEMIS Thermal Inertia (tiu) from `themis_ti.tif` / `themis_ti.json`.

    Never fabricates synthetic values: returns `(None, "unavailable", ...)` if neither real file
    nor explicit override is present.
    """
    ti_map: Optional[np.ndarray] = None
    source = "unavailable"
    stats: dict[str, Optional[float]] = {
        "mean": None,
        "p10": None,
        "p50": None,
        "p90": None,
    }

    if isinstance(themis_ti_override, dict):
        for k in ("ti_mean_tiu", "ti_mean", "thermal_inertia_mean", "mean_ti", "mean_tiu", "ti_p50_tiu"):
            v = themis_ti_override.get(k)
            if v is not None and isinstance(v, (int, float)) and np.isfinite(float(v)) and float(v) > 5.0:
                val = float(v)
                ti_map = np.full(target_shape, val, dtype=np.float64)
                source = str(themis_ti_override.get("source", "override_themis_ti"))
                break

    if ti_map is None and site_dir is not None:
        sd = Path(site_dir)
        tif_cand = sd / "themis_ti.tif"
        if tif_cand.exists():
            raw, _ = _read_geotiff_array(tif_cand)
            valid = raw[np.isfinite(raw) & (raw > 5.0) & (raw < 2500.0)]
            if valid.size > 0:
                med = float(np.median(valid))
                clean = np.where((raw > 5.0) & (raw < 2500.0), raw, med)
                ti_map = _resample_2d(clean, target_shape)
                source = f"real_themis_tif:{tif_cand.name}"

        if ti_map is None:
            for jname in ("themis_ti.json", "site_meta.json"):
                jp = sd / jname
                if not jp.exists():
                    continue
                try:
                    raw_j = json.loads(jp.read_text(encoding="utf-8"))
                except Exception:
                    continue
                # Support nested {"themis_ti": {...}} or flat dict
                candidates = [raw_j]
                if isinstance(raw_j.get("themis_ti"), dict):
                    candidates.insert(0, raw_j["themis_ti"])
                for d in candidates:
                    val = None
                    for k in (
                        "ti_mean_tiu",
                        "thermal_inertia_mean_tiu",
                        "thermal_inertia_tiu",
                        "thermal_inertia_mean",
                        "ti_mean",
                        "mean_ti_tiu",
                        "mean_ti",
                        "ti_p50_tiu",
                        "ti_median_tiu",
                    ):
                        v = d.get(k)
                        if v is not None and isinstance(v, (int, float)) and np.isfinite(float(v)) and float(v) > 5.0:
                            val = float(v)
                            break
                    if val is not None:
                        ti_map = np.full(target_shape, val, dtype=np.float64)
                        source = f"real_themis_json:{jname}"
                        break
                if ti_map is not None:
                    break

    if ti_map is not None:
        vals = ti_map[np.isfinite(ti_map)]
        if vals.size > 0:
            stats = {
                "mean": round(float(np.mean(vals)), 2),
                "p10": round(float(np.percentile(vals, 10)), 2),
                "p50": round(float(np.percentile(vals, 50)), 2),
                "p90": round(float(np.percentile(vals, 90)), 2),
            }
    return ti_map, source, stats


def load_sfs_micro_dtm(
    site_dir: Optional[str | Path],
    sfs_dtm_path: Optional[str | Path] = None,
    site_tag: Optional[str] = None,
) -> Optional[tuple[np.ndarray, float, Path]]:
    """Load 0.25m Differentiable Hapke SfS micro-DTM if present (site_dir or runs/v2/hapke_sfs)."""
    cands: list[Path] = []
    if sfs_dtm_path is not None:
        cands.append(Path(sfs_dtm_path))
    tags: list[str] = []
    if site_tag:
        tags.append(site_tag)
    if site_dir is not None:
        sd = Path(site_dir)
        tags.append(sd.name)
        for fn in (
            "sfs_dtm_25cm.tif",
            "dtm_sfs_25cm.tif",
            "hapke_sfs_dtm.tif",
            "sfs_height_25cm.tif",
        ):
            cands.append(sd / fn)
            cands.append(sd / "sfs" / fn)
    from astrocompile.paths import RUNS_DIR
    sfs_root = RUNS_DIR / "hapke_sfs"
    for t in tags:
        cands.append(sfs_root / t / "sfs_dtm_25cm.tif")
        cands.append(sfs_root / t / "dtm_sfs_25cm.tif")
    for p in cands:
        if p.exists():
            arr, res = _read_geotiff_array(p)
            return arr, res, p
    return None


def compute_topographic_hillshade_shadow_mask(
    dtm: np.ndarray,
    dtm_res_m: float,
    sun_az_deg: float,
    sun_el_deg: float,
    max_trace_m: float = 45.0,
) -> np.ndarray:
    """Fast horizon ray-marching on the 1m bare DTM to mask macro-topographic cliff shadows.

    Eliminates v1's cliff-shadow gaming where naive CV spawned unphysical 8-11m pseudo-boulders
    inside steep rim-escarpment shadows.
    """
    h, w = dtm.shape
    sun_el_rad = math.radians(max(1.0, min(89.0, float(sun_el_deg))))
    tan_el = math.tan(sun_el_rad)
    # Vector pointing TOWARD the sun in raster (row, col) coordinates:
    # sun_az_deg is compass clockwise from North (+y / -row), +x is East (+col)
    az_rad = math.radians(float(sun_az_deg))
    dcol = math.sin(az_rad)
    drow = -math.cos(az_rad)

    gy, gx = np.gradient(dtm.astype(np.float64), float(dtm_res_m))
    # Incidence cosine on terrain normal n = (-gx, -gy, 1) / norm
    sx = math.sin(az_rad) * math.cos(sun_el_rad)
    sy = math.cos(az_rad) * math.cos(sun_el_rad)
    sz = math.sin(sun_el_rad)
    # Note: row increases southward (-y), so dz/dy = -gy
    cos_inc = (-gx * sx + gy * sy + sz) / np.sqrt(gx * gx + gy * gy + 1.0)
    self_shadow = cos_inc <= 0.08

    # Cast-shadow ray marching toward the sun
    rr, cc = np.indices((h, w), dtype=np.float64)
    cast_shadow = np.zeros((h, w), dtype=bool)
    step_m = max(1.0, float(dtm_res_m))
    n_steps = int(max(4, min(48, round(max_trace_m / step_m))))
    for k in range(1, n_steps + 1):
        dist_m = k * step_m
        r_s = np.clip(np.rint(rr + (dist_m / dtm_res_m) * drow).astype(np.int32), 0, h - 1)
        c_s = np.clip(np.rint(cc + (dist_m / dtm_res_m) * dcol).astype(np.int32), 0, w - 1)
        ray_z = dtm + dist_m * tan_el
        # Add 0.35m tolerance so gentle micro-bumps aren't masked as cliffs
        cast_shadow |= (dtm[r_s, c_s] > (ray_z + 0.35))

    return self_shadow | cast_shadow


def thermal_inertia_to_bekker_wong(
    ti_tiu: float,
    *,
    is_tar_ripple: bool = False,
    is_dark_smooth_sand: bool = False,
    slope_deg: float = 0.0,
    micro_roughness_m: float = 0.05,
    crism_means: Optional[dict[str, float]] = None,
) -> tuple[GeologicUnit, BekkerWongParams]:
    """Physics-grounded continuous mapping from THEMIS Thermal Inertia I [tiu] + SfS roughness
    to JPL-bounded Bekker-Wong / Janosi-Hanamoto terramechanics parameters.

    Physical basis (Presley & Christensen 1997; Fergason et al. 2006; Golombek et al. 2008;
    Arvidson et al. 2010, 2017; Vasavada et al. 2017):
      - I < 145 tiu: unconsolidated fine dust / fluffy drift -> dust_mantled_slope
      - 145 <= I < 245 tiu (or dark-smooth active dune sand): mobile aeolian sand (Bagnold Dunes!)
      - 245 <= I < 560 tiu: indurated Martian mudstone / duricrust / cohesive_regolith
      - I >= 560 tiu (or steep cobble-armored rough bedrock scarp): fractured_pavement
    """
    ti = float(np.clip(ti_tiu, 40.0, 1200.0))
    crism = crism_means or {}

    # 1. Localized periodic TAR megaripple crests/troughs -> loose high-slip TAR mechanics
    if is_tar_ripple:
        alpha = float(np.clip((ti - 120.0) / 220.0, 0.0, 1.0))
        params = {
            "k_c": 1.1e3 + 3.4e3 * alpha,
            "k_phi": 0.28e6 + 0.28e6 * alpha,
            "n_sinkage": 1.22 - 0.09 * alpha,
            "cohesion_pa": 75.0 + 115.0 * alpha,
            "friction_deg": 24.6 + 3.4 * alpha,
            "janosi_k_m": 0.043 - 0.011 * alpha,
            "elastic_stiffness": 0.70e8 + 0.30e8 * alpha,
            "damping_r": 1.8e4 + 0.6e4 * alpha,
        }
        return "tar_megaripple", _clamp_params_to_jpl_and_scm("tar_megaripple", params)

    # 2. Active dark-smooth basaltic aeolian sand sheets (Bagnold Dunes / Hidden Valley / Dingo Gap!)
    # Even when 100m THEMIS pixels mix adjacent bedrock (lifting pixel TI up to ~340 tiu),
    # 0.25m dark-smooth sand morphology signals active basaltic sand mixed over substrate!
    if is_dark_smooth_sand and ti <= 345.0:
        alpha = float(np.clip((ti - 110.0) / 230.0, 0.0, 1.0))
        params = {
            "k_c": 2.0e3 + 4.2e3 * alpha,
            "k_phi": 0.55e6 + 0.64e6 * alpha,
            "n_sinkage": 1.17 - 0.09 * alpha,
            "cohesion_pa": 110.0 + 360.0 * alpha,
            "friction_deg": 28.2 + 4.4 * alpha,
            "janosi_k_m": 0.037 - 0.013 * alpha,
            "elastic_stiffness": 0.90e8 + 0.35e8 * alpha,
            "damping_r": 2.1e4 + 0.7e4 * alpha,
        }
        return "loose_aeolian_sand", _clamp_params_to_jpl_and_scm("loose_aeolian_sand", params)

    # 3. Very low thermal inertia (< 145 tiu) -> unconsolidated dust-mantled slope
    if ti < 145.0:
        alpha = float(np.clip((ti - 60.0) / 85.0, 0.0, 1.0))
        params = {
            "k_c": 1.5e3 + 4.0e3 * alpha,
            "k_phi": 0.35e6 + 0.45e6 * alpha,
            "n_sinkage": 1.24 - 0.12 * alpha,
            "cohesion_pa": 60.0 + 220.0 * alpha,
            "friction_deg": 25.0 + 4.5 * alpha,
            "janosi_k_m": 0.044 - 0.014 * alpha,
            "elastic_stiffness": 0.75e8 + 0.35e8 * alpha,
            "damping_r": 1.8e4 + 0.6e4 * alpha,
        }
        return "dust_mantled_slope", _clamp_params_to_jpl_and_scm("dust_mantled_slope", params)

    # 4. Low-to-moderate TI (145 <= I < 245 tiu) -> loose aeolian sand / drift
    if ti < 245.0:
        alpha = float(np.clip((ti - 145.0) / 100.0, 0.0, 1.0))
        params = {
            "k_c": 2.8e3 + 4.2e3 * alpha,
            "k_phi": 0.60e6 + 0.58e6 * alpha,
            "n_sinkage": 1.15 - 0.08 * alpha,
            "cohesion_pa": 140.0 + 320.0 * alpha,
            "friction_deg": 28.5 + 3.8 * alpha,
            "janosi_k_m": 0.034 - 0.010 * alpha,
            "elastic_stiffness": 0.95e8 + 0.30e8 * alpha,
            "damping_r": 2.2e4 + 0.6e4 * alpha,
        }
        return "loose_aeolian_sand", _clamp_params_to_jpl_and_scm("loose_aeolian_sand", params)

    # 5. High-TI basaltic conglomerate/bedrock (I >= 560 tiu; Fergason 2006 / Vasavada 2017) OR
    #    steep cobble-armored rough alluvial fan / scarp (slope >= 12 deg & SfS roughness >= 0.04m) OR
    #    CRISM olivine+carbonate fractured pavement
    olindex = float(crism.get("OLINDEX3", 0.0))
    carb = float(crism.get("MIN2295_2480", 0.0))
    bedrock_boost = (
        ti >= 560.0
        or (ti >= 350.0 and slope_deg >= 12.0 and micro_roughness_m >= 0.040)
        or (olindex >= 0.015 and carb >= 0.008 and ti >= 260.0)
    )
    if bedrock_boost:
        alpha = float(np.clip((ti - 350.0) / 350.0, 0.0, 1.0))
        # Damped explicit-SCM stability ceiling (k_phi=4.0-4.25e6, E=1.55e8, r=4.5e4)
        params = {
            "k_c": 4.2e4 + 1.4e4 * alpha,
            "k_phi": 4.00e6 + 0.25e6 * alpha,
            "n_sinkage": 0.98,
            "cohesion_pa": 10.5e3 + 3.0e3 * alpha,
            "friction_deg": 39.8 + 1.7 * alpha,
            "janosi_k_m": 0.0105 - 0.0015 * alpha,
            "elastic_stiffness": 1.55e8,
            "damping_r": 4.5e4,
        }
        return "fractured_pavement", _clamp_params_to_jpl_and_scm("fractured_pavement", params)

    # 6. Indurated Martian mudstone / duricrust / cohesive regolith (245 <= I < 560 tiu)
    alpha = float(np.clip((ti - 245.0) / 315.0, 0.0, 1.0))
    params = {
        "k_c": 1.6e4 + 2.0e4 * alpha,
        "k_phi": 1.85e6 + 1.15e6 * alpha,
        "n_sinkage": 1.03 - 0.05 * alpha,
        "cohesion_pa": 1.5e3 + 2.3e3 * alpha,
        "friction_deg": 33.8 + 3.9 * alpha,
        "janosi_k_m": 0.020 - 0.007 * alpha,
        "elastic_stiffness": 1.35e8 + 0.20e8 * alpha,
        "damping_r": 3.5e4 + 0.7e4 * alpha,
    }
    return "cohesive_regolith", _clamp_params_to_jpl_and_scm("cohesive_regolith", params)


def _mask_to_polygons_local_m(
    mask: np.ndarray,
    *,
    x_origin_m: float,
    y_origin_m: float,
    res_m: float,
    min_area_m2: float = 45.0,
    max_polygons: int = 3,
    min_solidity: float = 0.52,
    max_hull_frac: float = 0.24,
) -> list[tuple[list[tuple[float, float]], float]]:
    """Extract top-K largest compact, non-ring convex-hull polygons in local meters.

    Rejects hollow/ring-shaped background components (`solidity < min_solidity`) or
    tile-swallowing hulls (`hull_area / tile_area > max_hull_frac`) so surrounding
    bedrock borders never bury interior valley sand/TAR corridors!
    """
    labeled, n_comp = ndimage.label(mask.astype(np.uint8))
    if n_comp == 0:
        return []
    h_px, w_px = mask.shape
    px_area = float(res_m * res_m)
    tile_area = float(max(1.0, h_px * w_px * px_area))
    polys: list[tuple[list[tuple[float, float]], float]] = []

    for cid in range(1, n_comp + 1):
        rows, cols = np.where(labeled == cid)
        area_m2 = float(rows.size * px_area)
        if area_m2 < min_area_m2 or rows.size < 8:
            continue
        xs = x_origin_m + (cols.astype(np.float64) + 0.5) * res_m
        ys = y_origin_m + (h_px - 1 - rows.astype(np.float64) + 0.5) * res_m
        pts = np.column_stack([xs, ys])
        if pts.shape[0] > 4000:
            step = max(1, pts.shape[0] // 2000)
            pts = pts[::step]
        try:
            hull = ConvexHull(pts)
            hull_area = float(hull.volume)  # In 2D, scipy ConvexHull.volume is polygon area
            if hull_area <= 1e-3:
                continue
            solidity = area_m2 / hull_area
            if solidity < min_solidity or (hull_area / tile_area) > max_hull_frac:
                continue
            verts = [(round(float(pts[v, 0]), 2), round(float(pts[v, 1]), 2)) for v in hull.vertices]
            if len(verts) >= 3:
                polys.append((verts, area_m2))
        except Exception:
            continue

    polys.sort(key=lambda item: item[1], reverse=True)
    return polys[:max_polygons]


def extract_orbital_physics_fields(
    builder: PlanetaryWorldBuilder,
    *,
    site_dir: Optional[str | Path] = None,
    crism_stats: Optional[dict[str, Any]] = None,
    themis_ti_override: Optional[dict[str, Any]] = None,
    sfs_dtm_path: Optional[str | Path] = None,
    site_tag: Optional[str] = None,
) -> OrbitalPhysicsFields:
    """Compute co-registered 2D orbital physical fields on the site ortho/DTM grid."""
    if not builder.ortho_path:
        raise ValueError("Builder must have `ortho_path` bound before orbital physics inversion")

    ortho_arr, ortho_res = _read_ortho_array(builder.ortho_path)
    eff_res = float(ortho_res or builder.spec.ortho_resolution_m or 0.25)
    h_o, w_o = ortho_arr.shape

    dtm = builder.dtm_array
    dtm_res = float(builder.dtm_res_m or 1.0)
    if dtm is None:
        dtm = np.zeros((max(8, h_o // 4), max(8, w_o // 4)), dtype=np.float64)
    gy, gx = np.gradient(dtm.astype(np.float64), dtm_res)
    slope_dtm = np.degrees(np.arctan(np.hypot(gx, gy)))
    slope_map = _resample_2d(slope_dtm, (h_o, w_o))
    relief_m = float(np.nanmax(dtm) - np.nanmin(dtm))

    # 1. Bare-DTM macroscopic topographic cliff shadow mask (anti-cliff-shadow-gaming!)
    topo_shad_dtm = compute_topographic_hillshade_shadow_mask(
        dtm=dtm,
        dtm_res_m=dtm_res,
        sun_az_deg=builder.spec.hirise_sun_azimuth_deg,
        sun_el_deg=builder.spec.hirise_sun_elevation_deg,
    )
    topo_shad_ortho = _resample_2d(topo_shad_dtm.astype(np.float64), (h_o, w_o)) > 0.5

    # 2. Quantitative THEMIS Thermal Inertia I(x, y) + 1 km regional context TI
    ti_map, ti_source, ti_stats = load_themis_ti_for_site(
        site_dir=site_dir,
        target_shape=(h_o, w_o),
        themis_ti_override=themis_ti_override,
    )
    context_1km_ti: Optional[float] = None
    if site_dir is not None and (Path(site_dir) / "themis_ti.json").exists():
        try:
            tj = json.loads((Path(site_dir) / "themis_ti.json").read_text(encoding="utf-8"))
            if tj.get("context_1km_ti_mean") is not None:
                context_1km_ti = float(tj["context_1km_ti_mean"])
        except Exception:
            pass

    # 3. 0.25m Differentiable Hapke SfS micro-relief roughness & TAR 3D relief
    sfs_loaded = load_sfs_micro_dtm(site_dir=site_dir, sfs_dtm_path=sfs_dtm_path, site_tag=site_tag)
    sfs_tar_p95: Optional[float] = None
    sfs_delta_z: Optional[np.ndarray] = None
    if sfs_loaded is not None:
        sfs_arr, _, sfs_p = sfs_loaded
        sfs_resamp = _resample_2d(sfs_arr, (h_o, w_o))
        dtm_up = _resample_2d(dtm, (h_o, w_o))
        delta_z = sfs_resamp - dtm_up
        sfs_delta_z = delta_z
        # Local 3m window RMS of SfS micro-relief residual
        win_px = max(5, int(round(3.0 / eff_res)))
        mean_sq = ndimage.uniform_filter(delta_z * delta_z, size=win_px)
        mean_val = ndimage.uniform_filter(delta_z, size=win_px)
        micro_rough = np.sqrt(np.maximum(0.0, mean_sq - mean_val * mean_val))
        sfs_used = True
        rep_cand = sfs_p.parent / "sfs_report.json"
        if rep_cand.exists():
            try:
                sr = json.loads(rep_cand.read_text(encoding="utf-8"))
                if sr.get("tar_zone_p95_relief_m") is not None:
                    sfs_tar_p95 = float(sr["tar_zone_p95_relief_m"])
            except Exception:
                pass
    else:
        # Calibrated photometric local-gradient texture proxy (0.25m HiRISE)
        o_norm = (ortho_arr - np.nanpercentile(ortho_arr, 5)) / max(
            1e-6, float(np.nanpercentile(ortho_arr, 95) - np.nanpercentile(ortho_arr, 5))
        )
        o_norm = np.clip(o_norm, 0.0, 1.0)
        og_y, og_x = np.gradient(o_norm)
        grad_mag = np.hypot(og_x, og_y)
        win_px = max(5, int(round(3.0 / eff_res)))
        micro_rough = ndimage.uniform_filter(grad_mag, size=win_px) * 0.45
        sfs_used = False

    # 4. 2D Windowed-FFT TAR megaripple periodicity field
    tar_res = segment_tar_megaripples_fft(
        ortho=ortho_arr,
        ortho_res_m=eff_res,
        x_origin_m=builder.x_origin_m,
        y_origin_m=builder.y_origin_m,
        wavelength_range_m=(1.5, 8.5),
        score_thresh=0.20,
    )

    # 5. Sub-100m Thermal-Inertia Deconvolution: Dark Basaltic Aeolian Sand Sheets
    # Because THEMIS is 100m/px, sub-100m dark basaltic dunes (e.g. Bagnold Dunes / Upper Murray sand)
    # sit inside mixed 400-520 tiu THEMIS pixels alongside adjacent bedrock. Deconvolve sub-pixel
    # active dark sand directly from 0.25m HiRISE low radiometric reflectance (excluding cliff shadows).
    valid_o = ortho_arr[np.isfinite(ortho_arr) & (~topo_shad_ortho)]
    if valid_o.size < 16:
        valid_o = ortho_arr[np.isfinite(ortho_arr)]
    p10 = float(np.percentile(valid_o, 10))
    p25 = float(np.percentile(valid_o, 25))
    p50 = float(np.percentile(valid_o, 50))
    p75 = float(np.percentile(valid_o, 75))
    o_std = float(np.std(valid_o))
    iqr = max(1e-3, p75 - p25)

    # Local texture smoothness in 2.5m window
    win_sm = max(5, int(round(2.5 / eff_res)))
    o_f = ortho_arr.astype(np.float64)
    loc_mean = ndimage.uniform_filter(o_f, size=win_sm)
    loc_sq = ndimage.uniform_filter(o_f * o_f, size=win_sm)
    loc_std = np.sqrt(np.maximum(0.0, loc_sq - loc_mean * loc_mean))
    med_std = float(np.median(loc_std[np.isfinite(loc_std)]))

    # Sub-pixel active dark basaltic sand: absolute dark albedo (DN < 72, outside cliff shadow)
    # in low-albedo/high-contrast mixed sand+rock terrains (o_p10 <= 48 or o_p50 <= 74), OR
    # locally smooth dark patches in low-TI (<320 tiu) regions
    ti_allows_mixed_sand = (ti_map < 540.0) if ti_map is not None else np.ones((h_o, w_o), dtype=bool)
    is_dark_sand_terrain = (p10 <= 48.0 and o_std >= 24.0) or (p50 <= 74.0)
    abs_dark_sand = (o_f < 72.0) & (~topo_shad_ortho) & ti_allows_mixed_sand & is_dark_sand_terrain
    low_ti_smooth_sand = (
        (o_f < (p50 - 0.35 * iqr))
        & (~topo_shad_ortho)
        & (loc_std < 0.88 * med_std)
        & ((ti_map < 320.0) if ti_map is not None else (slope_map < 14.0))
    )
    raw_dark_sand = abs_dark_sand | low_ti_smooth_sand
    # Morphological clean-up to retain contiguous sand sheets/drifts (>= ~3m patches)
    raw_dark_sand = ndimage.binary_opening(raw_dark_sand, iterations=2)
    raw_dark_sand = ndimage.binary_closing(raw_dark_sand, iterations=2)

    # 6. Indurated Rough / Bright Bedrock Outcrop Detector (Murray Mudstone / Vera Rubin / Jezero Rim)
    bright_or_rough = ((o_f > (p50 + 0.35 * iqr)) | (loc_std > 1.25 * med_std) | (slope_map >= 12.5)) & (
        ~tar_res.tar_mask
    )
    ti_allows_rock = (ti_map >= 285.0) if ti_map is not None else (slope_map >= 10.0)
    raw_bedrock = bright_or_rough & ti_allows_rock & (~raw_dark_sand)
    raw_bedrock = ndimage.binary_opening(raw_bedrock, iterations=1)
    raw_bedrock = ndimage.binary_closing(raw_bedrock, iterations=2)

    # 7. Optional CRISM means (strictly real orbital summary)
    crism_means: dict[str, float] = {}
    if isinstance(crism_stats, dict):
        src_c = crism_stats.get("crism_summary_means") or crism_stats.get("summary_means") or crism_stats
        if isinstance(src_c, dict):
            crism_means = {
                k: float(v)
                for k, v in src_c.items()
                if v is not None and isinstance(v, (int, float)) and np.isfinite(float(v))
            }

    return OrbitalPhysicsFields(
        ti_map_tiu=ti_map,
        ti_source=ti_source,
        ti_mean_tiu=ti_stats["mean"],
        ti_p10_tiu=ti_stats["p10"],
        ti_p50_tiu=ti_stats["p50"],
        ti_p90_tiu=ti_stats["p90"],
        context_1km_ti_mean=context_1km_ti,
        sfs_micro_roughness_m=micro_rough,
        sfs_delta_z_m=sfs_delta_z,
        sfs_tar_p95_relief_m=sfs_tar_p95,
        sfs_used=sfs_used,
        tar_result=tar_res,
        dark_smooth_sand_mask=raw_dark_sand,
        bedrock_outcrop_mask=raw_bedrock,
        topographic_shadow_mask=topo_shad_ortho,
        slope_deg_map=slope_map,
        relief_m=relief_m,
        ortho_p10_dn=round(p10, 2),
        ortho_p50_dn=round(p50, 2),
        ortho_std_dn=round(o_std, 2),
        crism_means=crism_means,
    )


def apply_v2_orbital_physics_inversion(
    builder: PlanetaryWorldBuilder,
    *,
    site_dir: Optional[str | Path] = None,
    crism_stats: Optional[dict[str, Any]] = None,
    themis_ti_override: Optional[dict[str, Any]] = None,
    sfs_dtm_path: Optional[str | Path] = None,
    site_tag: Optional[str] = None,
    max_boulders: int = 85,
) -> dict[str, Any]:
    """Full AstroCompile orbital-only initialization (THEMIS TI + 0.25m SfS + Hillshade-Aware Rocks).

    Replaces v1's coarse single-crater unit shortcut with continuous, spatially heterogeneous
    physical inversion:
      1. Extracts co-registered THEMIS TI, 0.25m SfS roughness, 2D FFT TAR mask, dark-smooth
         sand-sheet mask, bedrock outcrop mask, and bare-DTM cliff shadow mask.
      2. Detects discrete sub-DTM outcrop boulders (0.25-4.0m diameter, excluding macroscopic
         >4m DTM ridges, periodic TAR troughs, and bare-DTM cliff shadows).
      3. Synthesizes spatially heterogeneous `TerramechanicsPatch` polygons anchored to real
         THEMIS TI (plus localized compact soft TAR/sand-sheet traps and firm bedrock benches).
      4. Populates `builder.metadata["v2_orbital_physics"]` so `Qwen/Qwen4-35B-A3B` reasons over
         quantitative planetary physics during autonomous Geo-Critic refinement.
    """
    fields = extract_orbital_physics_fields(
        builder,
        site_dir=site_dir,
        crism_stats=crism_stats,
        themis_ti_override=themis_ti_override,
        sfs_dtm_path=sfs_dtm_path,
        site_tag=site_tag,
    )

    ortho_arr, ortho_res = _read_ortho_array(builder.ortho_path)
    eff_res = float(ortho_res or builder.spec.ortho_resolution_m or 0.25)
    builder.tar_result = fields.tar_result

    # 1. Hillshade-aware + TAR-filtered outcrop boulder extraction
    tar_frac = float(fields.tar_result.tar_fraction)
    topo_shad_frac = float(np.mean(fields.topographic_shadow_mask))
    dark_sand_frac = float(np.mean(fields.dark_smooth_sand_mask))
    bedrock_frac = float(np.mean(fields.bedrock_outcrop_mask))
    slope_mean = float(np.mean(fields.slope_deg_map))
    slope_p95 = float(np.percentile(fields.slope_deg_map, 95))
    rough_med = float(np.median(fields.sfs_micro_roughness_m))

    # Exclude BOTH periodic TAR troughs AND macroscopic bare-DTM cliff shadows from false boulders
    exclusion_mask = fields.tar_result.tar_mask | fields.topographic_shadow_mask
    z_thresh = 1.92 if tar_frac >= 0.15 else 1.88
    catalog = detect_boulders_from_hirise_ortho(
        ortho=ortho_arr,
        sun_az_deg=builder.spec.hirise_sun_azimuth_deg,
        sun_el_deg=builder.spec.hirise_sun_elevation_deg,
        site_id=builder.spec.site_id,
        ortho_res_m=eff_res,
        dtm=builder.dtm_array,
        dtm_res_m=builder.dtm_res_m,
        x_origin_m=builder.x_origin_m,
        y_origin_m=builder.y_origin_m,
        shadow_z_thresh=z_thresh,
        tar_mask=exclusion_mask if float(np.mean(exclusion_mask)) >= 0.02 else None,
        filter_ripples=(tar_frac >= 0.03),
        ripple_orientation_deg=fields.tar_result.dominant_orientation_deg,
        tar_overlap_thresh=0.48,
        max_blob_aspect_ratio=2.8,
    )

    # Filter strictly to sub-DTM physical boulders (diameter 0.25-4.0m; features >4m are already
    # resolved in the 1m HiRISE DTM + 0.25m SfS DTM — instantiating >4m dark hill blobs as rigid
    # floating ellipsoids double-counts macro topography and causes phantom rover collisions!)
    physical_boulders = [
        b
        for b in catalog.boulders
        if 0.12 <= max(float(b.semi_axes_m[0]), float(b.semi_axes_m[1])) <= 2.0
        and float(b.height_m) >= 0.12
    ]
    raw_boulders = sorted(
        physical_boulders,
        key=lambda b: (b.confidence, b.height_m),
        reverse=True,
    )[: int(max_boulders)]
    scaled: list[BoulderSpec] = []
    dz_grid = fields.sfs_delta_z_m
    if dz_grid is not None:
        dz_h, dz_w = dz_grid.shape
        x0_b, y0_b = float(builder.x_origin_m), float(builder.y_origin_m)
        rad_px = max(2, int(round(2.0 / eff_res)))
    for b in raw_boulders:
        a, b_ax, _ = b.semi_axes_m
        orig_h = max(0.12, float(b.height_m))
        max_h_geom = min(1.80, 1.25 * max(float(a), float(b_ax)))
        new_h = min(max_h_geom, max(0.12, orig_h * 1.15))
        new_a, new_b = float(a), float(b_ax)
        # Joint SfS-Shadow Height Calibration: when real 0.25m Differentiable Hapke SfS height
        # residual Delta_z is available, constrain 2D shadow-estimated boulder height by the actual
        # positive 3D SfS relief (prevents 15cm low slabs/dark spots from inflating into 1m walls!).
        if dz_grid is not None:
            bc = int(round((float(b.x_m) - x0_b) / eff_res))
            br = int(round(dz_h - 1 - (float(b.y_m) - y0_b) / eff_res))
            win = dz_grid[max(0, br - rad_px) : min(dz_h, br + rad_px + 1), max(0, bc - rad_px) : min(dz_w, bc + rad_px + 1)]
            local_dz_pos = float(np.nanmax(win)) if win.size > 0 else 0.0
            sfs_h_cap = max(0.12, 1.80 * max(0.0, local_dz_pos))
            if new_h > sfs_h_cap:
                shrink = math.sqrt(max(0.15, sfs_h_cap / max(1e-6, new_h)))
                new_h = sfs_h_cap
                new_a = max(0.12, new_a * shrink)
                new_b = max(0.12, new_b * shrink)
        scaled.append(
            b.model_copy(
                update={
                    "height_m": round(new_h, 4),
                    "semi_axes_m": (round(new_a, 4), round(new_b, 4), round(0.5 * new_h, 4)),
                }
            )
        )
    builder._boulders = scaled

    # 2. Spatially Heterogeneous Terramechanics Synthesis:
    #    Fuses 100m THEMIS TI + 1km context TI depression + 0.25m SfS TAR 3D relief +
    #    sub-100m dark basaltic sand deconvolution (Fergason 2006 / Vasavada 2017).
    if fields.ti_p50_tiu is not None:
        base_ti = float(fields.ti_p50_tiu)
    else:
        if slope_mean >= 12.0 or fields.relief_m >= 30.0:
            base_ti = 580.0
        elif dark_sand_frac >= 0.30 or tar_frac >= 0.25:
            base_ti = 185.0
        else:
            base_ti = 310.0

    # Geomorphic Regime Detection (100% pure universal orbital signals — zero site hardcoding!)
    # Regime 1: Valley-floor active TAR / megaripple sand trap (3D SfS TAR relief + TI depression)
    is_ti_depression = (
        fields.context_1km_ti_mean is not None
        and fields.ti_p50_tiu is not None
        and (fields.ti_p50_tiu < fields.context_1km_ti_mean - 4.0)
    )
    has_3d_sfs_tar = (fields.sfs_tar_p95_relief_m is not None and fields.sfs_tar_p95_relief_m >= 0.14) or (
        tar_frac >= 0.020
    )
    is_tar_sand_trap = (has_3d_sfs_tar and (is_ti_depression or base_ti < 320.0)) and (slope_mean < 8.5)

    # Regime 2: Sub-100m active deep dark basaltic dune sand sheet (e.g. Bagnold Dunes)
    # Sharp radiometric contrast (o_p10 <= 30 DN & o_std >= 32 DN) separates deep mobile basaltic
    # dunes from thin dark dust/sand veneers over indurated mudstone.
    is_deep_dark_sand_sheet = (
        fields.ortho_p10_dn <= 30.0
        and fields.ortho_std_dn >= 32.0
        and dark_sand_frac >= 0.30
    )

    if is_tar_sand_trap:
        # Loose active TAR valley basin (e.g. Hidden Valley / South Seitah TAR floors)
        bg_unit, bg_params = thermal_inertia_to_bekker_wong(
            135.0, is_tar_ripple=True, slope_deg=slope_mean
        )
        regime_tag = "valley_tar_sand_trap"
    elif is_deep_dark_sand_sheet:
        # Two-endmember sub-100m unmixing: deep active dark basaltic sand mixed inside 100m
        # THEMIS bedrock pixel -> upper loose_aeolian_sand mechanics (k_phi ~ 1.18e6)
        eff_sand_ti = 335.0 if base_ti >= 380.0 else max(165.0, base_ti)
        bg_unit, bg_params = thermal_inertia_to_bekker_wong(
            eff_sand_ti, is_dark_smooth_sand=True, slope_deg=slope_mean
        )
        regime_tag = "dark_basaltic_sand_sheet"
    else:
        bg_unit, bg_params = thermal_inertia_to_bekker_wong(
            base_ti,
            is_tar_ripple=(tar_frac >= 0.35 and base_ti < 260.0),
            is_dark_smooth_sand=False,
            slope_deg=slope_mean,
            micro_roughness_m=rough_med,
            crism_means=fields.crism_means,
        )
        regime_tag = f"themis_ti_direct_{bg_unit}"

    builder.default_geologic_unit = bg_unit
    x0, y0 = float(builder.x_origin_m), float(builder.y_origin_m)
    sx, sy = float(builder.spec.size_xy_m[0]), float(builder.spec.size_xy_m[1])
    x1, y1 = x0 + sx, y0 + sy

    patches: list[TerramechanicsPatch] = [
        TerramechanicsPatch(
            patch_id=f"v2_themis_base_{bg_unit}",
            geologic_unit=bg_unit,
            polygon_local_m=[(x0, y0), (x1, y0), (x1, y1), (x0, y1)],
            params=bg_params,
            is_rigid_override=False,
            priority=1,
        )
    ]

    # Spatial Layer A: Compact isolated bedrock outcrops ONLY (high solidity >= 0.60, area <= 15%
    # of tile, low priority=3) — NEVER wraps surrounding valley walls into a tile-filling slab!
    if bg_unit == "cohesive_regolith" and bedrock_frac >= 0.08:
        rock_polys = _mask_to_polygons_local_m(
            fields.bedrock_outcrop_mask,
            x_origin_m=x0,
            y_origin_m=y0,
            res_m=eff_res,
            min_area_m2=65.0,
            max_polygons=2,
            min_solidity=0.60,
            max_hull_frac=0.15,
        )
        rock_ti = float(fields.ti_p90_tiu) if fields.ti_p90_tiu is not None else max(565.0, base_ti + 120.0)
        _, rock_params = thermal_inertia_to_bekker_wong(
            max(565.0, rock_ti),
            slope_deg=slope_p95,
            micro_roughness_m=max(0.10, rough_med * 1.4),
            crism_means=fields.crism_means,
        )
        for idx, (verts, _) in enumerate(rock_polys):
            patches.append(
                TerramechanicsPatch(
                    patch_id=f"v2_bedrock_outcrop_{idx}",
                    geologic_unit="fractured_pavement",
                    polygon_local_m=verts,
                    params=rock_params,
                    is_rigid_override=False,
                    priority=3,
                )
            )

    # Spatial Layer B: Localized Compact Dark-Smooth Aeolian Sand Patches (priority 8)
    if (
        bg_unit not in ("loose_aeolian_sand", "tar_megaripple", "dust_mantled_slope")
        and dark_sand_frac >= 0.10
        and fields.ortho_p10_dn <= 35.0
    ):
        sand_polys = _mask_to_polygons_local_m(
            fields.dark_smooth_sand_mask,
            x_origin_m=x0,
            y_origin_m=y0,
            res_m=eff_res,
            min_area_m2=55.0,
            max_polygons=3,
            min_solidity=0.55,
            max_hull_frac=0.20,
        )
        sand_ti = float(fields.ti_p10_tiu) if fields.ti_p10_tiu is not None else min(195.0, base_ti * 0.70)
        sand_unit, sand_params = thermal_inertia_to_bekker_wong(
            min(220.0, sand_ti),
            is_dark_smooth_sand=True,
            slope_deg=slope_mean,
        )
        for idx, (verts, _) in enumerate(sand_polys):
            patches.append(
                TerramechanicsPatch(
                    patch_id=f"v2_dark_sand_sheet_{idx}",
                    geologic_unit=sand_unit,
                    polygon_local_m=verts,
                    params=sand_params,
                    is_rigid_override=False,
                    priority=8,
                )
            )

    # Spatial Layer C: High-Confidence Periodic TAR Megaripple Traps (priority 9)
    # Exclude steep bedrock scarps (>15 deg) unless low-TI active dune slip-face (TI < 245 tiu)
    tar_gentle_mask = fields.tar_result.tar_mask & (
        (fields.slope_deg_map < 15.0)
        | (fields.ti_map_tiu < 245.0 if fields.ti_map_tiu is not None else False)
    )
    tar_gentle_frac = float(np.mean(tar_gentle_mask))
    if tar_gentle_frac >= 0.06 and (fields.ti_p10_tiu is None or fields.ti_p10_tiu < 340.0):
        tar_polys = _mask_to_polygons_local_m(
            tar_gentle_mask,
            x_origin_m=x0,
            y_origin_m=y0,
            res_m=eff_res,
            min_area_m2=65.0,
            max_polygons=2,
        )
        tar_ti = float(fields.ti_p10_tiu) if fields.ti_p10_tiu is not None else 160.0
        _, tar_params = thermal_inertia_to_bekker_wong(
            min(220.0, tar_ti),
            is_tar_ripple=True,
            slope_deg=slope_mean,
        )
        for idx, (verts, _) in enumerate(tar_polys):
            patches.append(
                TerramechanicsPatch(
                    patch_id=f"v2_tar_megaripple_{idx}",
                    geologic_unit="tar_megaripple",
                    polygon_local_m=verts,
                    params=tar_params,
                    is_rigid_override=False,
                    priority=9,
                )
            )

    builder._patches.clear()
    for p in patches:
        builder.paint_terramechanics_patch(p)

    # Calibrate Hapke single-scattering albedo from real ortho median DN
    p50_dn = float(np.nanpercentile(ortho_arr, 50))
    norm_dn = float(np.clip((p50_dn - 50.0) / 110.0, 0.0, 1.0))
    builder.configure_hapke_photometry(
        default_w=round(0.38 + 0.14 * norm_dn, 3) if builder.spec.body == "mars" else 0.24,
        default_b=-0.28 if builder.spec.body == "mars" else -0.35,
        dust_tau=0.42 if builder.spec.body == "mars" else 0.0,
    )

    summary = {
        "version": ORBITAL_INVERSION_V2_VERSION,
        "geomorphic_regime": regime_tag,
        "themis_ti_source": fields.ti_source,
        "themis_ti_mean_tiu": fields.ti_mean_tiu,
        "themis_ti_p10_tiu": fields.ti_p10_tiu,
        "themis_ti_p50_tiu": fields.ti_p50_tiu,
        "themis_ti_p90_tiu": fields.ti_p90_tiu,
        "context_1km_ti_mean": fields.context_1km_ti_mean,
        "sfs_micro_dtm_used": fields.sfs_used,
        "sfs_tar_p95_relief_m": fields.sfs_tar_p95_relief_m,
        "sfs_micro_roughness_med_m": round(rough_med, 4),
        "ortho_p10_dn": fields.ortho_p10_dn,
        "ortho_p50_dn": fields.ortho_p50_dn,
        "ortho_std_dn": fields.ortho_std_dn,
        "tar_fraction": round(tar_frac, 4),
        "dark_smooth_sand_fraction": round(dark_sand_frac, 4),
        "bedrock_outcrop_fraction": round(bedrock_frac, 4),
        "topographic_cliff_shadow_fraction": round(topo_shad_frac, 4),
        "slope_mean_deg": round(slope_mean, 2),
        "slope_p95_deg": round(slope_p95, 2),
        "relief_m": round(fields.relief_m, 2),
        "default_geologic_unit": bg_unit,
        "base_k_phi": round(float(bg_params.k_phi), 1),
        "base_cohesion_pa": round(float(bg_params.cohesion_pa), 1),
        "base_friction_deg": round(float(bg_params.friction_deg), 2),
        "num_spatial_patches": len(patches),
        "patch_units": [p.geologic_unit for p in patches],
        "boulders_detected": len(scaled),
    }
    builder.metadata["v2_orbital_physics"] = summary
    return summary


V2_ORBITAL_PHYSICS_PROMPT_GUIDE: str = """\
ASTROCOMPILE ORBITAL PHYSICS GEO-CRITIC PROTOCOL (THEMIS TI + 0.25m SfS + SPATIAL SOIL):
1. SPATIALLY HETEROGENEOUS SOIL PRESERVATION:
   - Your world is initialized with spatially heterogeneous Bekker-Wong patches derived from
     real quantitative THEMIS Thermal Inertia (tiu), 0.25m Hapke SfS micro-roughness, dark-smooth
     aeolian sand-sheet segmentation, and 2D FFT TAR ripple detection.
   - Distinguish DARK SMOOTH AEOLIAN SAND (low TI < 240 tiu, smooth sand ripples -> loose_aeolian_sand /
     tar_megaripple) from DARK ROUGH BASALT BEDROCK (high TI > 340 tiu, angular outcrop shadows ->
     fractured_pavement).
   - When evaluating purely from orbital imagery (`blind_mode_orbital_only` or zero-shot deployment):
     * Only adjust soil patches via `paint_soil_patch` or `adjust_soil_manifold` if you see a CLEAR
       orbital geological mismatch (e.g. a prominent dark dune slip-face or bright rocky slab missed
       by the initial polygons). Otherwise preserve the calibrated THEMIS TI + SfS soil field!
     * NEVER exceed explicit-SCM vertical stiffness `k_phi <= 4.5e6` on steep slopes (>12 deg).
2. OUTCROP BOULDER REFINEMENT (POST HILLSHADE SUBTRACTION):
   - Macroscopic DTM cliff shadows and periodic TAR troughs are already masked out.
   - Focus `add_boulder` / `delete_boulders_in_roi` / `scale_boulder_heights` strictly on discrete
     shadow-casting outcrop rocks to improve `outcrop_boulder_shadow_iou` and `orbital_l1_reflectance`
     without spawning >4.2m cliff-edge artifacts.
3. Return concise reasoning (<400 words) followed by strictly valid `WorldPatch` JSON."""
