"""CRISM mineral & HiRISE TAR texture -> physically bounded Bekker-Wong/SCM terramechanics mapping."""

from __future__ import annotations

import math
from typing import Any, Literal, Optional

import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull

from astrocompile.schemas import (
    BekkerWongParams,
    GeologicUnit,
    SOIL_PHYSICS_BOUNDS,
    TerramechanicsPatch,
)

# Canonical midpoint / literature nominal parameters for each planetary geologic unit
_UNIT_NOMINAL_PARAMS: dict[str, dict[str, float]] = {
    "exposed_bedrock": {
        "k_c": 1.0e5,
        "k_phi": 1.5e7,
        "n_sinkage": 0.70,
        "cohesion_pa": 2.5e4,
        "friction_deg": 42.0,
        "janosi_k_m": 0.008,
        "elastic_stiffness": 5.0e8,
        "damping_r": 5.0e4,
        "hapke_w": 0.58,
        "hapke_b": 0.20,
    },
    "fractured_pavement": {
        "k_c": 5.0e4,
        "k_phi": 6.0e6,
        "n_sinkage": 0.90,
        "cohesion_pa": 9.0e3,
        "friction_deg": 39.0,
        "janosi_k_m": 0.011,
        "elastic_stiffness": 3.0e8,
        "damping_r": 4.0e4,
        "hapke_w": 0.54,
        "hapke_b": 0.22,
    },
    "cohesive_regolith": {
        "k_c": 2.0e4,
        "k_phi": 2.4e6,
        "n_sinkage": 1.00,
        "cohesion_pa": 2.2e3,
        "friction_deg": 35.0,
        "janosi_k_m": 0.018,
        "elastic_stiffness": 2.0e8,
        "damping_r": 3.0e4,
        "hapke_w": 0.48,
        "hapke_b": 0.25,
    },
    "loose_aeolian_sand": {
        "k_c": 5.0e3,
        "k_phi": 0.85e6,
        "n_sinkage": 1.10,
        "cohesion_pa": 200.0,
        "friction_deg": 30.5,
        "janosi_k_m": 0.030,
        "elastic_stiffness": 1.2e8,
        "damping_r": 2.5e4,
        "hapke_w": 0.34,
        "hapke_b": 0.30,
    },
    "tar_megaripple": {
        "k_c": 1.0e3,
        "k_phi": 0.38e6,
        "n_sinkage": 1.22,
        "cohesion_pa": 75.0,
        "friction_deg": 25.5,
        "janosi_k_m": 0.045,
        "elastic_stiffness": 8.0e7,
        "damping_r": 2.0e4,
        "hapke_w": 0.44,
        "hapke_b": 0.35,
    },
    "dust_mantled_slope": {
        "k_c": 2.5e3,
        "k_phi": 0.60e6,
        "n_sinkage": 1.18,
        "cohesion_pa": 150.0,
        "friction_deg": 27.5,
        "janosi_k_m": 0.038,
        "elastic_stiffness": 1.0e8,
        "damping_r": 2.2e4,
        "hapke_w": 0.62,
        "hapke_b": 0.28,
    },
    "lunar_highland_regolith": {
        "k_c": 1.5e4,
        "k_phi": 1.3e6,
        "n_sinkage": 1.08,
        "cohesion_pa": 700.0,
        "friction_deg": 36.5,
        "janosi_k_m": 0.020,
        "elastic_stiffness": 1.8e8,
        "damping_r": 2.8e4,
        "hapke_w": 0.24,
        "hapke_b": -0.35,
    },
}


def get_unit_nominal_params(geologic_unit: GeologicUnit) -> BekkerWongParams:
    """Return canonical JPL literature prior parameters for a geologic unit."""
    return BekkerWongParams(**_UNIT_NOMINAL_PARAMS[geologic_unit])


def clip_params_to_unit_bounds(
    geologic_unit: GeologicUnit,
    params: BekkerWongParams,
) -> BekkerWongParams:
    """Strictly clamp Bekker-Wong parameters into the legal JPL physical bounds of `geologic_unit`."""
    bounds = SOIL_PHYSICS_BOUNDS[geologic_unit]
    data = params.model_dump()
    for field_name, (lo, hi) in bounds.items():
        data[field_name] = float(min(max(data[field_name], lo), hi))
    return BekkerWongParams(**data)


def apply_unit_manifold_adjustment(
    geologic_unit: GeologicUnit,
    base_params: BekkerWongParams,
    stiffness_scale_lambda: float = 1.0,
    friction_delta_deg: float = 0.0,
) -> BekkerWongParams:
    """Apply Guardrail #3 (2-DOF physical manifold calibration) strictly within JPL bounds."""
    if stiffness_scale_lambda <= 0.0:
        raise ValueError(f"stiffness_scale_lambda must be positive, got {stiffness_scale_lambda}")

    data = base_params.model_dump()
    data["k_phi"] = data["k_phi"] * stiffness_scale_lambda
    data["k_c"] = data["k_c"] * stiffness_scale_lambda
    data["cohesion_pa"] = data["cohesion_pa"] * stiffness_scale_lambda
    data["janosi_k_m"] = data["janosi_k_m"] / (stiffness_scale_lambda**0.5)
    data["friction_deg"] = data["friction_deg"] + friction_delta_deg
    bounds = SOIL_PHYSICS_BOUNDS[geologic_unit]
    for field_name, (lo, hi) in bounds.items():
        data[field_name] = float(min(max(data[field_name], lo), hi))
    return BekkerWongParams(**data)


def map_crism_mineral_to_terramechanics(
    crism_sr_stats: dict[str, float],
    ripple_wavelength_m: Optional[float] = None,
    slope_deg: float = 0.0,
    body: Literal["mars", "moon"] = "mars",
    albedo: Optional[float] = None,
) -> tuple[GeologicUnit, BekkerWongParams, bool]:
    """Map CRISM MTRDR summary parameters + HiRISE ripple texture + slope to terramechanics prior."""
    if body == "moon":
        params = get_unit_nominal_params("lunar_highland_regolith")
        if slope_deg > 15.0:
            params = apply_unit_manifold_adjustment("lunar_highland_regolith", params, 0.85, -1.5)
        return ("lunar_highland_regolith", params, False)

    olindex3 = float(crism_sr_stats.get("OLINDEX3", 0.0))
    carbonate = float(crism_sr_stats.get("MIN2295_2480", 0.0))
    clay_d2300 = float(crism_sr_stats.get("D2300", 0.0))
    hydrated = float(crism_sr_stats.get("BD1900_2", 0.0))

    # 1. Periodic HiRISE Transverse Aeolian Ridges (TARs / Megaripples, lambda in [1.2, 8.0] m)
    if ripple_wavelength_m is not None and 1.2 <= ripple_wavelength_m <= 8.5:
        unit: GeologicUnit = "tar_megaripple"
        params = get_unit_nominal_params(unit)
        if ripple_wavelength_m >= 3.0 or slope_deg >= 10.0:
            params = apply_unit_manifold_adjustment(unit, params, 0.80, -1.5)
        return (unit, params, False)

    # 2. Dark mobile aeolian sand sheets
    if albedo is not None and albedo < 0.14 and carbonate < 0.015 and olindex3 < 0.03:
        unit = "loose_aeolian_sand"
        params = get_unit_nominal_params(unit)
        if slope_deg >= 10.0:
            params = apply_unit_manifold_adjustment(unit, params, 0.85, -1.0)
        return (unit, params, False)

    # 3. High-albedo dust-mantled slopes
    if slope_deg >= 14.0 and (albedo is not None and albedo >= 0.24) and olindex3 < 0.025 and carbonate < 0.015:
        unit = "dust_mantled_slope"
        return (unit, get_unit_nominal_params(unit), False)

    # 4. Exposed crystalline olivine or Mg-carbonate bedrock outcrops
    if olindex3 >= 0.045 or carbonate >= 0.025:
        unit = "exposed_bedrock"
        return (unit, get_unit_nominal_params(unit), True)

    # 5. Moderate bedrock / fractured pavement
    if olindex3 >= 0.025 or carbonate >= 0.015 or (clay_d2300 >= 0.020 and hydrated >= 0.020):
        unit = "fractured_pavement"
        return (unit, get_unit_nominal_params(unit), False)

    # 6. Default Martian cohesive mixed regolith
    unit = "cohesive_regolith"
    params = get_unit_nominal_params(unit)
    if albedo is not None:
        params = params.model_copy(update={"hapke_w": float(min(max(albedo * 2.2, 0.20), 0.75))})
    return (unit, params, False)


def _sample_grid_box_median(
    grid: Optional[np.ndarray],
    x0_frac: float,
    x1_frac: float,
    y0_frac: float,
    y1_frac: float,
) -> Optional[float]:
    """Sample finite median from a North-up 2D grid over normalized Local Level box fractions."""
    if grid is None or grid.ndim != 2:
        return None
    h, w = grid.shape
    c0 = max(0, min(w - 1, int(math.floor(x0_frac * w))))
    c1 = max(c0 + 1, min(w, int(math.ceil(x1_frac * w))))
    # North-up: y=1 -> row=0, y=0 -> row=h
    r0 = max(0, min(h - 1, int(math.floor((1.0 - y1_frac) * h))))
    r1 = max(r0 + 1, min(h, int(math.ceil((1.0 - y0_frac) * h))))
    sub = grid[r0:r1, c0:c1]
    finite = sub[np.isfinite(sub)]
    if finite.size == 0:
        return None
    return float(np.median(finite))


def _polygons_from_boolean_mask(
    mask: np.ndarray,
    size_xy_m: tuple[float, float],
    x_origin_m: float,
    y_origin_m: float,
    min_area_m2: float = 64.0,
) -> list[list[tuple[float, float]]]:
    """Extract convex-hull polygons in Local Level Frame from a North-up boolean mask."""
    h, w = mask.shape
    dx = size_xy_m[0] / max(w, 1)
    dy = size_xy_m[1] / max(h, 1)
    min_px = max(9, int(math.ceil(min_area_m2 / max(dx * dy, 1e-6))))
    lbl, n_zones = ndimage.label(mask)
    if n_zones == 0:
        return []
    polys: list[list[tuple[float, float]]] = []
    for zid, slc in enumerate(ndimage.find_objects(lbl), start=1):
        if slc is None:
            continue
        sub = lbl[slc] == zid
        if int(sub.sum()) < min_px:
            continue
        border = sub & (~ndimage.binary_erosion(sub))
        br, bc = np.nonzero(border)
        if len(br) < 3:
            br, bc = np.nonzero(sub)
        rows = br.astype(np.float64) + slc[0].start
        cols = bc.astype(np.float64) + slc[1].start
        xs = x_origin_m + (cols + 0.5) * dx
        ys = y_origin_m + (h - (rows + 0.5)) * dy
        pts = np.column_stack([xs, ys])
        try:
            hull = ConvexHull(pts)
            poly = [(round(float(pts[v, 0]), 3), round(float(pts[v, 1]), 3)) for v in hull.vertices]
            if len(poly) >= 3:
                polys.append(poly)
        except Exception:
            xmin, xmax = float(xs.min()), float(xs.max())
            ymin, ymax = float(ys.min()), float(ys.max())
            if xmax > xmin and ymax > ymin:
                polys.append(
                    [
                        (round(xmin, 3), round(ymin, 3)),
                        (round(xmax, 3), round(ymin, 3)),
                        (round(xmax, 3), round(ymax, 3)),
                        (round(xmin, 3), round(ymax, 3)),
                    ]
                )
    return polys


def build_patches_from_crism_and_tar(
    site_id: str,
    size_xy_m: tuple[float, float],
    x_origin_m: float = 0.0,
    y_origin_m: float = 0.0,
    crism_grid: Optional[dict[str, np.ndarray]] = None,
    tar_result: Optional[Any] = None,
    tar_mask: Optional[np.ndarray] = None,
    ripple_wavelength_m: Optional[float] = None,
    slope_grid_deg: Optional[np.ndarray] = None,
    albedo_grid: Optional[np.ndarray] = None,
    body: Literal["mars", "moon"] = "mars",
    grid_cells_xy: tuple[int, int] = (4, 4),
    min_tar_area_m2: float = 64.0,
) -> list[TerramechanicsPatch]:
    """Auto-initialize physically bounded `TerramechanicsPatch` polygons from CRISM + TAR + slope.

    Layering:
      1. Base mineral/slope/albedo macro-cells (`priority=1`) derived from real CRISM summary
         parameter grids (`OLINDEX3`, `MIN2295_2480`, `D2300`, `BD1900_2`) + DTM slope + albedo.
         Never fabricates missing CRISM bands: only finite values are logged.
      2. High-priority eolian TAR overlay (`priority=10`) generated from 2D FFT `tar_result`
         (or raw `tar_mask`), overriding underlying bedrock/regolith where periodic sand ripples sit.
    """
    sx, sy = size_xy_m
    nx, ny = max(1, int(grid_cells_xy[0])), max(1, int(grid_cells_xy[1]))
    patches: list[TerramechanicsPatch] = []

    # 1. Base CRISM + Slope + Albedo macro-grid cells (priority=1)
    for iy in range(ny):
        y0_f, y1_f = iy / ny, (iy + 1) / ny
        y0_m, y1_m = y_origin_m + y0_f * sy, y_origin_m + y1_f * sy
        for ix in range(nx):
            x0_f, x1_f = ix / nx, (ix + 1) / nx
            x0_m, x1_m = x_origin_m + x0_f * sx, x_origin_m + x1_f * sx

            cell_crism: dict[str, float] = {}
            if crism_grid:
                for band_name, arr in crism_grid.items():
                    val = _sample_grid_box_median(arr, x0_f, x1_f, y0_f, y1_f)
                    if val is not None:
                        cell_crism[band_name] = round(val, 5)

            cell_slope = _sample_grid_box_median(slope_grid_deg, x0_f, x1_f, y0_f, y1_f)
            slope_val = cell_slope if cell_slope is not None else 0.0
            cell_albedo = _sample_grid_box_median(albedo_grid, x0_f, x1_f, y0_f, y1_f)

            unit, params, is_rigid = map_crism_mineral_to_terramechanics(
                crism_sr_stats=cell_crism,
                ripple_wavelength_m=None,
                slope_deg=slope_val,
                body=body,
                albedo=cell_albedo,
            )
            poly = [
                (round(x0_m, 3), round(y0_m, 3)),
                (round(x1_m, 3), round(y0_m, 3)),
                (round(x1_m, 3), round(y1_m, 3)),
                (round(x0_m, 3), round(y1_m, 3)),
            ]
            patches.append(
                TerramechanicsPatch(
                    patch_id=f"{site_id}_crism_r{iy}_c{ix}",
                    geologic_unit=unit,
                    polygon_local_m=poly,
                    crism_mineral_signature=cell_crism,
                    params=params,
                    is_rigid_override=is_rigid,
                    priority=1,
                )
            )

    # 2. High-priority TAR megaripple overlay patches (priority=10)
    tar_polygons: list[list[tuple[float, float]]] = []
    eff_wl: Optional[float] = ripple_wavelength_m
    if tar_result is not None:
        tar_polygons = list(getattr(tar_result, "tar_polygons_local_m", []))
        if eff_wl is None:
            eff_wl = getattr(tar_result, "dominant_wavelength_m", None)
    elif tar_mask is not None and np.any(tar_mask):
        tar_polygons = _polygons_from_boolean_mask(
            mask=np.asarray(tar_mask, dtype=bool),
            size_xy_m=size_xy_m,
            x_origin_m=x_origin_m,
            y_origin_m=y_origin_m,
            min_area_m2=min_tar_area_m2,
        )

    if tar_polygons and body == "mars":
        wl_used = float(eff_wl) if (eff_wl is not None and 1.2 <= eff_wl <= 8.5) else 4.0
        for idx, poly in enumerate(tar_polygons, start=1):
            # Sample median slope inside polygon bbox
            xs = [p[0] for p in poly]
            ys = [p[1] for p in poly]
            x0_f = max(0.0, min(1.0, (min(xs) - x_origin_m) / max(sx, 1e-6)))
            x1_f = max(0.0, min(1.0, (max(xs) - x_origin_m) / max(sx, 1e-6)))
            y0_f = max(0.0, min(1.0, (min(ys) - y_origin_m) / max(sy, 1e-6)))
            y1_f = max(0.0, min(1.0, (max(ys) - y_origin_m) / max(sy, 1e-6)))
            tar_slope = _sample_grid_box_median(slope_grid_deg, x0_f, x1_f, y0_f, y1_f) or 0.0
            tar_unit, tar_params, tar_rigid = map_crism_mineral_to_terramechanics(
                crism_sr_stats={},
                ripple_wavelength_m=wl_used,
                slope_deg=tar_slope,
                body="mars",
            )
            patches.append(
                TerramechanicsPatch(
                    patch_id=f"{site_id}_tar_fft_{idx:02d}",
                    geologic_unit=tar_unit,
                    polygon_local_m=poly,
                    ripple_wavelength_m=round(wl_used, 3),
                    params=tar_params,
                    is_rigid_override=tar_rigid,
                    priority=10,
                )
            )

    return patches


def point_in_polygon(x: float, y: float, polygon: list[tuple[float, float]]) -> bool:
    """Fast pure-Python ray-casting point-in-polygon check."""
    inside = False
    n = len(polygon)
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / ((yj - yi) + 1e-15) + xi):
            inside = not inside
        j = i
    return inside


class SpatialSoilField:
    """Fast spatial soil lookup callable consumed by PyChrono veh.SCMTerrain callbacks."""

    def __init__(
        self,
        patches: list[TerramechanicsPatch],
        default_unit: GeologicUnit = "cohesive_regolith",
    ) -> None:
        self._ordered_patches = sorted(
            enumerate(patches),
            key=lambda item: (item[1].priority, item[0]),
            reverse=True,
        )
        self._bboxes = [
            (
                min(p[0] for p in patch.polygon_local_m),
                max(p[0] for p in patch.polygon_local_m),
                min(p[1] for p in patch.polygon_local_m),
                max(p[1] for p in patch.polygon_local_m),
            )
            for _, patch in self._ordered_patches
        ]
        self.default_unit: GeologicUnit = default_unit
        self.default_params: BekkerWongParams = get_unit_nominal_params(default_unit)

    def query(self, x_m: float, y_m: float) -> tuple[BekkerWongParams, bool, GeologicUnit]:
        """Return (BekkerWongParams, is_rigid_override, geologic_unit) at Local Level (x_m, y_m)."""
        for (_, patch), (xmin, xmax, ymin, ymax) in zip(self._ordered_patches, self._bboxes):
            if xmin <= x_m <= xmax and ymin <= y_m <= ymax:
                if point_in_polygon(x_m, y_m, patch.polygon_local_m):
                    return (patch.params, patch.is_rigid_override, patch.geologic_unit)
        return (self.default_params, False, self.default_unit)

    def __call__(self, x_m: float, y_m: float) -> tuple[BekkerWongParams, bool]:
        params, is_rigid, _ = self.query(x_m, y_m)
        return (params, is_rigid)


def build_spatial_soil_lookup(
    patches: list[TerramechanicsPatch],
    default_unit: GeologicUnit = "cohesive_regolith",
) -> SpatialSoilField:
    """Construct a fast spatial lookup field for `veh.SCMTerrain.RegisterSoilParametersCallback`."""
    return SpatialSoilField(patches=patches, default_unit=default_unit)
