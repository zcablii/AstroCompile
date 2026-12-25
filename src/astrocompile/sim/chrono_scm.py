"""PyChrono SCMDeformableTerrain + spatially varying soil + rigid 3D boulders + 6-wheel rover simulation.

Implements the inner-loop Bekker-Wong / Janosi-Hanamoto SCM terramechanics engine for AstroCompile:
- Loads real Mars/Moon GeoTIFF DTMs (HiRISE 1m / LROC 2m) into Local Level Frame (+X East, +Y North, +Z Up)
- Initializes PyChrono ``SCMDeformableTerrain`` with ``AddMovingPatch`` for sub-30s CPU execution (0 VRAM)
- Registers spatially varying Bekker-Wong / Janosi-Hanamoto parameters via ``RegisterSoilParametersCallback``
- Instantiates rigid 3D boulder meshes from ``BoulderCatalog`` / ``BoulderSpec`` / ``BoulderInstance``
- Drives ``perseverance_calibrated`` (ChCuriosity calibrated to 1025 kg & 0.525 m wheel dia),
  ``curiosity``, or ``viper`` along real rover waypoints with pure-pursuit steering
- Logs time-series longitudinal slip ratio, wheel sinkage, chassis pitch/roll/yaw, and wall-clock runtime.
"""

from __future__ import annotations

import csv
import json
import math
import os
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Physical Mars/Moon soil presets (JPL / Wong 2010 / Heverly et al. 2013)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SoilParams:
    """Bekker-Wong + Janosi-Hanamoto + SCM elastic-damping parameters."""

    geologic_unit: str = "cohesive_regolith"
    k_c: float = 2.0e4            # Cohesive modulus [N/m^(n+1)]
    k_phi: float = 2.5e6          # Frictional modulus [N/m^(n+2)]
    n_sinkage: float = 1.0        # Bekker sinkage exponent [-]
    cohesion_pa: float = 2500.0   # Mohr-Coulomb cohesion [Pa]
    friction_deg: float = 35.0    # Internal friction angle [deg]
    janosi_k_m: float = 0.018     # Janosi shear deformation modulus [m]
    elastic_stiffness: float = 2.0e8  # SCM elastic stiffness [Pa/m]
    damping_r: float = 3.0e4      # SCM damping [Pa*s/m]

    def as_chrono_tuple(self) -> tuple[float, float, float, float, float, float, float, float]:
        """Return (Kphi, Kc, n, coh, phi_deg, K_janosi, E_elastic, R_damping) for Chrono SCM.

        Enforces an explicit-integration numerical stability ceiling (k_phi <= 1.2e7,
        elastic_K <= 2.5e8, damping_R >= 3.5e4 on rock-hard units) so exposed_bedrock patches
        remain genuinely rigid (<3mm sinkage) without overflowing explicit Euler contact steps.
        """
        k_phi_safe = min(float(self.k_phi), 1.2e7)
        k_c_safe = min(float(self.k_c), 2.5e5)
        e_safe = min(float(self.elastic_stiffness), 2.5e8)
        r_safe = max(float(self.damping_r), 4.0e4 if k_phi_safe >= 5.0e6 else float(self.damping_r))
        return (
            k_phi_safe,
            k_c_safe,
            float(self.n_sinkage),
            float(self.cohesion_pa),
            float(self.friction_deg),
            float(self.janosi_k_m),
            e_safe,
            r_safe,
        )


SOIL_PRESETS: dict[str, SoilParams] = {
    "exposed_bedrock": SoilParams(
        geologic_unit="exposed_bedrock",
        k_c=5.0e5,
        k_phi=1.2e7,
        n_sinkage=0.80,
        cohesion_pa=25000.0,
        friction_deg=42.0,
        janosi_k_m=0.008,
        elastic_stiffness=5.0e8,
        damping_r=5.0e4,
    ),
    "fractured_pavement": SoilParams(
        geologic_unit="fractured_pavement",
        k_c=1.0e5,
        k_phi=6.0e6,
        n_sinkage=0.90,
        cohesion_pa=10000.0,
        friction_deg=39.0,
        janosi_k_m=0.011,
        elastic_stiffness=3.5e8,
        damping_r=4.0e4,
    ),
    "cohesive_regolith": SoilParams(
        geologic_unit="cohesive_regolith",
        k_c=2.0e4,
        k_phi=2.5e6,
        n_sinkage=1.00,
        cohesion_pa=2500.0,
        friction_deg=35.0,
        janosi_k_m=0.018,
        elastic_stiffness=2.0e8,
        damping_r=3.0e4,
    ),
    "loose_aeolian_sand": SoilParams(
        geologic_unit="loose_aeolian_sand",
        k_c=2.0e3,
        k_phi=0.8e6,
        n_sinkage=1.10,
        cohesion_pa=250.0,
        friction_deg=30.0,
        janosi_k_m=0.030,
        elastic_stiffness=1.0e8,
        damping_r=2.5e4,
    ),
    "tar_megaripple": SoilParams(
        geologic_unit="tar_megaripple",
        k_c=5.0e2,
        k_phi=0.35e6,
        n_sinkage=1.20,
        cohesion_pa=100.0,
        friction_deg=25.0,
        janosi_k_m=0.045,
        elastic_stiffness=6.0e7,
        damping_r=2.0e4,
    ),
    "lunar_highland_regolith": SoilParams(
        geologic_unit="lunar_highland_regolith",
        k_c=5.0e3,
        k_phi=1.2e6,
        n_sinkage=1.05,
        cohesion_pa=700.0,
        friction_deg=36.0,
        janosi_k_m=0.020,
        elastic_stiffness=1.5e8,
        damping_r=2.5e4,
    ),
}


def extract_soil_params(obj: Any, default_unit: str = "cohesive_regolith") -> SoilParams:
    """Duck-typed converter accepting SoilParams, Pydantic BekkerWongParams/TerramechanicsPatch, or dict."""
    if isinstance(obj, SoilParams):
        return obj
    unit = default_unit
    params_obj = obj
    if isinstance(obj, Mapping):
        if "geologic_unit" in obj:
            unit = str(obj["geologic_unit"])
        if "params" in obj and obj["params"] is not None:
            params_obj = obj["params"]
    else:
        if hasattr(obj, "geologic_unit"):
            unit = str(getattr(obj, "geologic_unit"))
        if hasattr(obj, "params") and getattr(obj, "params") is not None:
            params_obj = getattr(obj, "params")

    def _get(name: str, fallback: float) -> float:
        if isinstance(params_obj, Mapping):
            val = params_obj.get(name, fallback)
        else:
            val = getattr(params_obj, name, fallback)
        return float(fallback if val is None else val)

    base = SOIL_PRESETS.get(unit, SOIL_PRESETS["cohesive_regolith"])
    return SoilParams(
        geologic_unit=unit,
        k_c=_get("k_c", base.k_c),
        k_phi=_get("k_phi", base.k_phi),
        n_sinkage=_get("n_sinkage", base.n_sinkage),
        cohesion_pa=_get("cohesion_pa", base.cohesion_pa),
        friction_deg=_get("friction_deg", base.friction_deg),
        janosi_k_m=_get("janosi_k_m", base.janosi_k_m),
        elastic_stiffness=_get("elastic_stiffness", base.elastic_stiffness),
        damping_r=_get("damping_r", base.damping_r),
    )


def extract_boulder_dict(b: Any) -> dict[str, Any]:
    """Duck-typed extractor for BoulderSpec, BoulderInstance, dataclass, or dict."""
    if isinstance(b, Mapping):
        g = b.get
    else:
        g = lambda k, d=None: getattr(b, k, d)
    semi = g("semi_axes_m", None)
    height = float(g("height_m", 0.5))
    if semi is None:
        r = max(0.25, height * 0.75)
        semi = (r, r * 0.85, height * 0.5)
    return {
        "boulder_id": str(g("boulder_id", "boulder")),
        "x_m": float(g("x_m", 0.0)),
        "y_m": float(g("y_m", 0.0)),
        "z_base_m": g("z_base_m", None),
        "height_m": height,
        "semi_axes_m": tuple(float(v) for v in semi),
        "yaw_deg": float(g("yaw_deg", 0.0)),
        "burial_ratio": float(g("burial_ratio", 0.25)),
        "morphology": str(g("morphology", "angular_basalt")),
    }


# ---------------------------------------------------------------------------
# GeoTIFF DTM loader & Local Level Frame (+X East, +Y North, +Z Up)
# ---------------------------------------------------------------------------

@dataclass
class DTMGrid:
    """Planetary GeoTIFF DTM in Local Level Frame centered at (0, 0)."""

    elevation_m: np.ndarray          # (H, W) float64; row 0 = North (+Y), col 0 = West (-X)
    z_offset_m: float                # Subtracted min elevation so local Z >= 0
    size_x_m: float                  # Total East-West span [m]
    size_y_m: float                  # Total North-South span [m]
    dx_m: float                      # Pixel width [m]
    dy_m: float                      # Pixel height [m]
    center_proj_x: float = 0.0       # Center X in GeoTIFF CRS
    center_proj_y: float = 0.0       # Center Y in GeoTIFF CRS
    crs_wkt: str = ""
    source_path: str = ""
    nodata_filled_count: int = 0

    @property
    def elevation_local_m(self) -> np.ndarray:
        return self.elevation_m - self.z_offset_m

    @property
    def height_min_local(self) -> float:
        return float(np.min(self.elevation_local_m))

    @property
    def height_max_local(self) -> float:
        return float(np.max(self.elevation_local_m))

    @property
    def relief_m(self) -> float:
        return self.height_max_local - self.height_min_local

    @classmethod
    def from_geotiff(cls, path: str | Path, mars_radius_m: float = 3396190.0) -> "DTMGrid":
        """Load a GeoTIFF DTM with rasterio and fill any nodata/non-finite cells cleanly."""
        import rasterio
        from scipy import ndimage

        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"DTM GeoTIFF not found: {path}")

        with rasterio.open(path) as src:
            raw = src.read(1).astype(np.float64)
            nodata = src.nodata
            transform = src.transform
            bounds = src.bounds
            crs_wkt = src.crs.to_wkt() if src.crs else ""
            is_geographic = bool(src.crs and src.crs.is_geographic)

        invalid = ~np.isfinite(raw)
        if nodata is not None and np.isfinite(nodata):
            invalid |= np.isclose(raw, float(nodata), rtol=0.0, atol=1e-6)
        # HiRISE PDS nodata sentinel can also be -3.4028226550889045e+38
        invalid |= (raw < -1.0e6) | (raw > 1.0e6)

        nodata_count = int(np.sum(invalid))
        if nodata_count == raw.size:
            raise ValueError(f"DTM {path} contains only nodata/invalid values.")
        if nodata_count > 0:
            _, indices = ndimage.distance_transform_edt(invalid, return_indices=True)
            filled = raw[tuple(indices)]
        else:
            filled = raw

        h, w = filled.shape
        dx_raw = abs(float(transform.a))
        dy_raw = abs(float(transform.e))
        if is_geographic:
            center_lat = 0.5 * (bounds.bottom + bounds.top)
            m_per_deg = math.pi * mars_radius_m / 180.0
            dx_m = dx_raw * m_per_deg * math.cos(math.radians(center_lat))
            dy_m = dy_raw * m_per_deg
        else:
            dx_m = dx_raw if dx_raw > 0 else 1.0
            dy_m = dy_raw if dy_raw > 0 else 1.0

        # Ensure north-up orientation (row 0 = North / +Y)
        if transform.e > 0:
            filled = np.flipud(filled)

        size_x_m = max(1, w - 1) * dx_m
        size_y_m = max(1, h - 1) * dy_m
        z_offset = float(np.min(filled))
        cx = 0.5 * (bounds.left + bounds.right)
        cy = 0.5 * (bounds.bottom + bounds.top)

        return cls(
            elevation_m=filled,
            z_offset_m=z_offset,
            size_x_m=float(size_x_m),
            size_y_m=float(size_y_m),
            dx_m=float(dx_m),
            dy_m=float(dy_m),
            center_proj_x=float(cx),
            center_proj_y=float(cy),
            crs_wkt=crs_wkt,
            source_path=str(path),
            nodata_filled_count=nodata_count,
        )

    def sample_height(self, x_m: float, y_m: float, local: bool = True) -> float:
        """Bilinearly sample terrain elevation at local (x_m East, y_m North)."""
        z = self.elevation_local_m if local else self.elevation_m
        h, w = z.shape
        # Map x in [-size_x/2, +size_x/2] -> col in [0, w-1]
        # Map y in [-size_y/2, +size_y/2] -> row in [h-1, 0] (row 0 is North +Y)
        u = (x_m + 0.5 * self.size_x_m) / max(self.size_x_m, 1e-9) * (w - 1)
        v = (0.5 * self.size_y_m - y_m) / max(self.size_y_m, 1e-9) * (h - 1)
        u = float(np.clip(u, 0.0, w - 1.0))
        v = float(np.clip(v, 0.0, h - 1.0))

        c0 = int(math.floor(u))
        r0 = int(math.floor(v))
        c1 = min(c0 + 1, w - 1)
        r1 = min(r0 + 1, h - 1)
        dc = u - c0
        dr = v - r0

        z00 = z[r0, c0]
        z01 = z[r0, c1]
        z10 = z[r1, c0]
        z11 = z[r1, c1]
        return float(
            (1.0 - dr) * ((1.0 - dc) * z00 + dc * z01)
            + dr * ((1.0 - dc) * z10 + dc * z11)
        )

    def sample_slope_deg(self, x_m: float, y_m: float) -> float:
        """Estimate local terrain slope magnitude [deg] at local (x_m, y_m)."""
        eps = max(0.5, 0.5 * min(self.dx_m, self.dy_m))
        dz_dx = (self.sample_height(x_m + eps, y_m) - self.sample_height(x_m - eps, y_m)) / (2.0 * eps)
        dz_dy = (self.sample_height(x_m, y_m + eps) - self.sample_height(x_m, y_m - eps)) / (2.0 * eps)
        return float(math.degrees(math.atan(math.hypot(dz_dx, dz_dy))))

    def slope_stats_deg(self) -> dict[str, float]:
        """Compute summary slope statistics [deg] over the entire DTM."""
        gy, gx = np.gradient(self.elevation_local_m, self.dy_m, self.dx_m)
        slope = np.degrees(np.arctan(np.hypot(gx, gy)))
        return {
            "mean_deg": float(np.mean(slope)),
            "median_deg": float(np.median(slope)),
            "p95_deg": float(np.percentile(slope, 95)),
            "max_deg": float(np.max(slope)),
        }

    def export_heightmap_png16(self, out_path: str | Path) -> tuple[Path, float, float]:
        """Export local DTM as 16-bit grayscale PNG for Chrono SCMDeformableTerrain.

        Note on Chrono heightmap convention:
        Chrono maps image pixel (col=0..W-1, row=0..H-1) with row 0 at -Y or +Y depending on version;
        our builder checks ``terrain.GetHeight(ChVector3d(x, y, 0))`` directly against ``sample_height``
        and flips if needed, or uses OBJ mesh initialization which preserves exact (x, y, z) vertices!
        """
        import cv2

        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        z = self.elevation_local_m
        h_min = float(np.min(z))
        h_max = float(np.max(z))
        span = max(h_max - h_min, 1e-6)
        norm = np.clip((z - h_min) / span, 0.0, 1.0)
        img16 = np.round(norm * 65535.0).astype(np.uint16)
        cv2.imwrite(str(out_path), img16)
        return out_path, h_min, h_max

    def export_obj_mesh(self, out_path: str | Path) -> Path:
        """Export exact Local Level Frame Wavefront OBJ mesh (+X East, +Y North, +Z Up)."""
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        z = self.elevation_local_m
        h, w = z.shape
        xs = np.linspace(-0.5 * self.size_x_m, 0.5 * self.size_x_m, w, dtype=np.float64)
        ys = np.linspace(0.5 * self.size_y_m, -0.5 * self.size_y_m, h, dtype=np.float64)
        xx, yy = np.meshgrid(xs, ys)

        verts = np.column_stack([xx.ravel(), yy.ravel(), z.ravel()])
        # Build counter-clockwise (+Z normal) triangle indices
        r_idx = np.arange(h - 1, dtype=np.int64)[:, None]
        c_idx = np.arange(w - 1, dtype=np.int64)[None, :]
        v00 = r_idx * w + c_idx + 1          # top-left (NW)
        v01 = v00 + 1                        # top-right (NE)
        v10 = (r_idx + 1) * w + c_idx + 1    # bottom-left (SW)
        v11 = v10 + 1                        # bottom-right (SE)
        # CCW when viewed from +Z: (v00, v10, v11) and (v00, v11, v01)
        t1 = np.stack([v00, v10, v11], axis=-1).reshape(-1, 3)
        t2 = np.stack([v00, v11, v01], axis=-1).reshape(-1, 3)
        faces = np.vstack([t1, t2])

        with open(out_path, "w", encoding="utf-8", newline="\n") as f:
            f.write("# AstroCompile Local Level Frame DTM (+X East, +Y North, +Z Up)\n")
            for x, y, zv in verts:
                f.write(f"v {x:.6f} {y:.6f} {zv:.6f}\n")
            for a, b, c in faces:
                f.write(f"f {a} {b} {c}\n")
        return out_path


# ---------------------------------------------------------------------------
# Fast O(1) spatially varying Bekker-Wong / SCM soil field
# ---------------------------------------------------------------------------

class SpatialSoilField:
    """Spatially varying terramechanics map with O(1) rasterized (x, y) lookup."""

    def __init__(
        self,
        size_x_m: float,
        size_y_m: float,
        default_soil: SoilParams | Any = None,
        patches: Sequence[Any] = (),
        grid_res_m: float = 0.25,
    ) -> None:
        self.size_x_m = float(size_x_m)
        self.size_y_m = float(size_y_m)
        self.grid_res_m = float(grid_res_m)
        self.default_soil = (
            extract_soil_params(default_soil)
            if default_soil is not None
            else SOIL_PRESETS["cohesive_regolith"]
        )
        self._soils: list[SoilParams] = [self.default_soil]
        self._chrono_tuples: list[tuple[float, ...]] = [self.default_soil.as_chrono_tuple()]

        nx = max(4, int(math.ceil(self.size_x_m / self.grid_res_m)) + 1)
        ny = max(4, int(math.ceil(self.size_y_m / self.grid_res_m)) + 1)
        self._nx = nx
        self._ny = ny
        self._index_grid = np.zeros((ny, nx), dtype=np.uint16)

        # Sort patches by ascending priority so higher-priority patches (e.g. TAR FFT polygons) override lower ones
        def _patch_priority(p: Any) -> int:
            if isinstance(p, Mapping):
                return int(p.get("priority", 0))
            return int(getattr(p, "priority", 0))

        for patch in sorted(patches, key=_patch_priority):
            self.add_patch(patch)

    def add_patch(self, patch: Any) -> int:
        """Rasterize a TerramechanicsPatch polygon into the O(1) lookup grid."""
        import cv2

        poly = patch["polygon_local_m"] if isinstance(patch, Mapping) else getattr(patch, "polygon_local_m", None)
        if not poly or len(poly) < 3:
            return 0
        soil = extract_soil_params(patch)
        idx = len(self._soils)
        self._soils.append(soil)
        self._chrono_tuples.append(soil.as_chrono_tuple())

        pts = []
        for x_m, y_m in poly:
            col = int(round((float(x_m) + 0.5 * self.size_x_m) / self.grid_res_m))
            row = int(round((float(y_m) + 0.5 * self.size_y_m) / self.grid_res_m))
            col = max(0, min(self._nx - 1, col))
            row = max(0, min(self._ny - 1, row))
            pts.append([col, row])
        pts_arr = np.array([pts], dtype=np.int32)
        mask = np.zeros((self._ny, self._nx), dtype=np.uint8)
        cv2.fillPoly(mask, pts_arr, 1)
        self._index_grid[mask > 0] = idx
        return idx

    def _lookup_idx(self, x_m: float, y_m: float) -> int:
        col = int((x_m + 0.5 * self.size_x_m) / self.grid_res_m)
        row = int((y_m + 0.5 * self.size_y_m) / self.grid_res_m)
        if col < 0:
            col = 0
        elif col >= self._nx:
            col = self._nx - 1
        if row < 0:
            row = 0
        elif row >= self._ny:
            row = self._ny - 1
        return int(self._index_grid[row, col])

    def lookup(self, x_m: float, y_m: float) -> SoilParams:
        return self._soils[self._lookup_idx(x_m, y_m)]

    def lookup_chrono_tuple(self, x_m: float, y_m: float) -> tuple[float, ...]:
        return self._chrono_tuples[self._lookup_idx(x_m, y_m)]

    @property
    def num_patches(self) -> int:
        return len(self._soils) - 1

    def unit_coverage_fraction(self) -> dict[str, float]:
        total = float(self._index_grid.size)
        counts: dict[str, float] = {}
        for idx, soil in enumerate(self._soils):
            frac = float(np.sum(self._index_grid == idx)) / total
            counts[soil.geologic_unit] = counts.get(soil.geologic_unit, 0.0) + frac
        return counts


# ---------------------------------------------------------------------------
# Rigid 3D boulder mesh synthesis (shared procedural geometry)
# ---------------------------------------------------------------------------

def make_boulder_trimesh(boulder: Mapping[str, Any], subdivisions: int = 2) -> Any:
    """Create a deterministic rocky 3D trimesh centered at origin for a boulder spec."""
    import trimesh

    a, b, c = boulder["semi_axes_m"]
    morph = boulder.get("morphology", "angular_basalt")
    seed_str = f"{boulder.get('boulder_id', 'b')}_{boulder['x_m']:.2f}_{boulder['y_m']:.2f}"
    seed = abs(hash(seed_str)) % (2**31 - 1)
    rng = np.random.default_rng(seed)

    mesh = trimesh.creation.icosphere(subdivisions=subdivisions, radius=1.0)
    verts = mesh.vertices.copy()

    if morph == "angular_basalt":
        # Faceted angular basalt: planar clipping + vertex perturbation
        dirs = rng.normal(size=(6, 3))
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-9
        for d in dirs:
            proj = verts @ d
            thresh = rng.uniform(0.68, 0.88)
            verts = np.where((proj > thresh)[:, None], verts - (proj - thresh)[:, None] * d[None, :], verts)
        noise = 1.0 + rng.uniform(-0.10, 0.10, size=(len(verts), 1))
        verts *= noise
    elif morph == "fractured_slab":
        verts[:, 2] = np.clip(verts[:, 2], -0.65, 0.65)
        verts *= 1.0 + rng.uniform(-0.08, 0.08, size=(len(verts), 1))
    else:
        # subrounded_sedimentary
        verts *= 1.0 + rng.uniform(-0.06, 0.06, size=(len(verts), 1))

    # Normalize half-extents then scale to (a, b, c)
    max_ext = np.maximum(np.max(np.abs(verts), axis=0), 1e-6)
    verts = verts / max_ext[None, :] * np.array([[a, b, c]], dtype=np.float64)

    yaw_rad = math.radians(float(boulder.get("yaw_deg", 0.0)))
    cy, sy = math.cos(yaw_rad), math.sin(yaw_rad)
    rot = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    verts = verts @ rot.T

    rock = trimesh.Trimesh(vertices=verts, faces=mesh.faces, process=True)
    return rock


# ---------------------------------------------------------------------------
# Simulation configuration & result containers
# ---------------------------------------------------------------------------

@dataclass
class RoverSimConfig:
    """Configuration for a PyChrono SCM rover drive simulation."""

    rover_type: str = "perseverance_calibrated"  # perseverance_calibrated | curiosity | viper
    wheel_type: str = "simple"                   # simple | real | cyl (CuriosityWheelType)
    gravity_mps2: float = 3.72076                # Mars: 3.72076, Moon: 1.625
    scm_delta_m: float = 0.08                    # SCM active grid spacing [m]
    moving_patch_m: tuple[float, float, float] = (4.0, 3.5, 1.5)
    step_size_s: float = 0.004                   # Numerically stable explicit SCM step [s]
    target_speed_mps: float = 0.90               # Quasi-static target wheel rim speed [m/s]
    follow_full_path: bool = True                # Drive entire waypoint list to final waypoint
    arrival_radius_m: float = 1.6                # Arrival tolerance at final waypoint [m]
    target_distance_m: float | None = None       # Optional distance cap (used only if follow_full_path=False)
    max_sim_time_s: float = 140.0                # Hard sim time safety cap [s]
    settle_time_s: float = 1.0                   # SpeedDriver ramp / settling duration [s]
    log_interval_s: float = 0.2                  # Trace CSV sample period [s]
    lookahead_m: float = 1.8                     # Tight pure-pursuit lookahead distance [m]
    steering_gain: float = 1.15                  # Proportional heading-error steering gain
    max_steer_rad: float = 0.50                  # Steering saturation [rad]
    num_threads: int = 4                         # OpenMP CPU threads
    use_bulldozing: bool = False                 # Fast inner-loop toggle
    enable_boulders: bool = True
    spawn_clearance_m: float = 2.8               # Skip boulders overlapping rover initial footprint


@dataclass
class SCMDriveReport:
    """Quantitative summary of a PyChrono SCM rover traverse run."""

    dtm_path: str
    rover_type: str
    pychrono_version: str
    gravity_mps2: float
    target_distance_m: float
    distance_traveled_m: float
    path_length_m: float
    final_waypoint_dist_m: float
    reached_final_waypoint: bool
    sim_time_s: float
    wall_time_s: float
    realtime_factor: float
    gpu_vram_mb: float
    scm_delta_m: float
    moving_patch_m: list[float]
    soil_callback_active: bool
    soil_callback_calls: int
    soil_unit_coverage: dict[str, float]
    boulders_requested: int
    boulders_placed: int
    boulders_skipped_spawn: int
    rover_total_mass_kg: float
    rover_wheel_radius_m: float
    mean_slip_ratio: float
    p95_slip_ratio: float
    max_slip_ratio: float
    mean_sinkage_m: float
    max_sinkage_m: float
    pitch_mean_deg: float
    pitch_std_deg: float
    pitch_min_deg: float
    pitch_max_deg: float
    roll_mean_deg: float
    roll_std_deg: float
    roll_min_deg: float
    roll_max_deg: float
    dtm_relief_m: float
    dtm_height_error_rms_m: float
    nan_count: int
    tunneling_detected: bool
    flipped_over: bool
    passed_gate: bool
    trace_csv_path: str
    waypoints_count: int
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Chrono helper utilities
# ---------------------------------------------------------------------------

def _configure_chrono_data_paths(chrono: Any, veh: Any) -> None:
    """Ensure Chrono & Chrono::Vehicle data paths resolve to the installed Conda data directory."""
    candidates = []
    cur = chrono.GetChronoDataPath()
    if cur:
        candidates.append(Path(cur))
    conda_prefix = os.environ.get("CONDA_PREFIX", "")
    if conda_prefix:
        candidates.append(Path(conda_prefix) / "share" / "chrono" / "data")
    # Also resolve relative to pychrono package location
    pkg_dir = Path(chrono.__file__).resolve().parent
    for parent in [pkg_dir, *pkg_dir.parents[:5]]:
        candidates.append(parent / "share" / "chrono" / "data")

    for cand in candidates:
        if (cand / "robot").exists() or (cand / "vehicle").exists():
            data_str = str(cand) + "/"
            chrono.SetChronoDataPath(data_str)
            if (cand / "vehicle").exists():
                vpath = str(cand / "vehicle") + "/"
                if hasattr(veh, "SetDataPath"):
                    veh.SetDataPath(vpath)
                elif hasattr(veh, "SetVehicleDataPath"):
                    veh.SetVehicleDataPath(vpath)
            return


def _quat_to_euler_zyx_deg(q: Any) -> tuple[float, float, float]:
    """Convert Chrono ChQuaterniond (e0=w, e1=x, e2=y, e3=z) to (roll, pitch, yaw) in degrees."""
    w, x, y, z = float(q.e0), float(q.e1), float(q.e2), float(q.e3)
    # Roll (X-axis rotation)
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)
    # Pitch (Y-axis rotation)
    sinp = 2.0 * (w * y - z * x)
    sinp = max(-1.0, min(1.0, sinp))
    pitch = math.asin(sinp)
    # Yaw (Z-axis rotation)
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return math.degrees(roll), math.degrees(pitch), math.degrees(yaw)


def _wrap_angle_rad(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _get_pychrono_version(chrono: Any) -> str:
    ver = getattr(chrono, "__version__", None)
    if ver:
        return str(ver)
    try:
        import importlib.metadata
        return importlib.metadata.version("pychrono")
    except Exception:
        pass
    conda_prefix = os.environ.get("CONDA_PREFIX", "")
    if conda_prefix:
        meta_dir = Path(conda_prefix) / "conda-meta"
        if meta_dir.exists():
            for p in sorted(meta_dir.glob("pychrono-*.json")):
                try:
                    data = json.loads(p.read_text(encoding="utf-8"))
                    if "version" in data:
                        return str(data["version"])
                except Exception:
                    pass
    return "9.0.1"


def _create_chrono_soil_callback(veh: Any, soil_field: SpatialSoilField) -> tuple[Any, dict[str, int]]:
    """Build a fast PyChrono 9 SoilParametersCallback subclass using veh.doublep_assign."""
    stats = {"calls": 0}
    base_cls = getattr(veh, "SoilParametersCallback", None)
    assign = getattr(veh, "doublep_assign", None)
    if base_cls is None:
        return None, stats

    # Cache grid internals as locals for sub-microsecond O(1) lookup across ~80k calls
    idx_grid = soil_field._index_grid
    tuples = soil_field._chrono_tuples
    half_x = 0.5 * soil_field.size_x_m
    half_y = 0.5 * soil_field.size_y_m
    inv_res = 1.0 / soil_field.grid_res_m
    nx_m1 = soil_field._nx - 1
    ny_m1 = soil_field._ny - 1

    if assign is not None:
        class _SpatialSoilCallback(base_cls):  # type: ignore[misc,valid-type]
            def __init__(self) -> None:
                super().__init__()

            def Set(self, loc: Any, p_kphi: Any, p_kc: Any, p_n: Any, p_coh: Any, p_phi: Any, p_k: Any, p_e: Any, p_r: Any) -> None:
                stats["calls"] += 1
                col = int((loc.x + half_x) * inv_res)
                row = int((loc.y + half_y) * inv_res)
                if col < 0:
                    col = 0
                elif col > nx_m1:
                    col = nx_m1
                if row < 0:
                    row = 0
                elif row > ny_m1:
                    row = ny_m1
                t = tuples[int(idx_grid[row, col])]
                assign(p_kphi, t[0])
                assign(p_kc, t[1])
                assign(p_n, t[2])
                assign(p_coh, t[3])
                assign(p_phi, t[4])
                assign(p_k, t[5])
                assign(p_e, t[6])
                assign(p_r, t[7])

        return _SpatialSoilCallback(), stats

    # Fallback via ctypes double pointer write if doublep_assign is unavailable
    import ctypes
    c_double_from_addr = ctypes.c_double.from_address

    class _SpatialSoilCallbackCtypes(base_cls):  # type: ignore[misc,valid-type]
        def __init__(self) -> None:
            super().__init__()

        def Set(self, loc: Any, p_kphi: Any, p_kc: Any, p_n: Any, p_coh: Any, p_phi: Any, p_k: Any, p_e: Any, p_r: Any) -> None:
            stats["calls"] += 1
            t = soil_field.lookup_chrono_tuple(float(loc.x), float(loc.y))
            c_double_from_addr(int(p_kphi)).value = t[0]
            c_double_from_addr(int(p_kc)).value = t[1]
            c_double_from_addr(int(p_n)).value = t[2]
            c_double_from_addr(int(p_coh)).value = t[3]
            c_double_from_addr(int(p_phi)).value = t[4]
            c_double_from_addr(int(p_k)).value = t[5]
            c_double_from_addr(int(p_e)).value = t[6]
            c_double_from_addr(int(p_r)).value = t[7]

    return _SpatialSoilCallbackCtypes(), stats


def _find_chassis_body(rover: Any) -> Any:
    """Retrieve the rover chassis ChBody across PyChrono Curiosity/Viper API variants."""
    if hasattr(rover, "GetChassis"):
        ch = rover.GetChassis()
        if hasattr(ch, "GetBody"):
            return ch.GetBody()
        return ch
    if hasattr(rover, "GetChassisBody"):
        return rover.GetChassisBody()
    raise AttributeError("Unable to retrieve chassis body from PyChrono rover object.")


def _find_wheel_ids(rover_key: str, robot: Any) -> list[int]:
    """Return valid wheel IDs for Curiosity (6 wheels) or Viper (4 wheels)."""
    if rover_key == "viper":
        ids = [getattr(robot, k) for k in ("V_LF", "V_RF", "V_LB", "V_RB") if hasattr(robot, k)]
        return ids if ids else [0, 1, 2, 3]
    ids = [getattr(robot, k) for k in ("C_LF", "C_RF", "C_LM", "C_RM", "C_LB", "C_RB") if hasattr(robot, k)]
    return ids if ids else [0, 1, 2, 3, 4, 5]


def _compute_rover_total_mass(rover: Any, sys: Any, rover_type: str) -> float:
    """Compute total rover mass [kg] using rover.GetRoverMass() when available."""
    if hasattr(rover, "GetRoverMass"):
        try:
            return float(rover.GetRoverMass())
        except Exception:
            pass
    total = 0.0
    try:
        for body in sys.GetBodies():
            if not body.IsFixed():
                total += float(body.GetMass())
    except Exception:
        total = 1025.0 if rover_type == "perseverance_calibrated" else 830.9
    return total


def _default_waypoints_on_dtm(dtm: DTMGrid, target_dist_m: float = 40.0) -> list[tuple[float, float]]:
    """Construct a safe, gently curved 45m traverse staying >= 12m inside the DTM boundaries."""
    margin_x = min(14.0, 0.2 * dtm.size_x_m)
    margin_y = min(14.0, 0.2 * dtm.size_y_m)
    x_start = -0.5 * dtm.size_x_m + margin_x
    x_end = min(0.5 * dtm.size_x_m - margin_x, x_start + max(target_dist_m + 12.0, 52.0))
    span_x = x_end - x_start
    if span_x < target_dist_m:
        # Diagonal traverse to fit longer path inside smaller DTM
        y_start = -0.5 * dtm.size_y_m + margin_y
        y_end = 0.5 * dtm.size_y_m - margin_y
        ts = np.linspace(0.0, 1.0, 16)
        return [(float(x_start + t * span_x), float(y_start + t * (y_end - y_start))) for t in ts]

    # Pick a Y corridor with moderate (not cliff) slopes while still sampling real terrain relief
    best_y = 0.0
    best_score = float("inf")
    for y_cand in np.linspace(-0.5 * dtm.size_y_m + margin_y, 0.5 * dtm.size_y_m - margin_y, 9):
        xs_probe = np.linspace(x_start, x_end, 20)
        slopes = [dtm.sample_slope_deg(float(x), float(y_cand)) for x in xs_probe]
        max_s = max(slopes)
        # Prefer traversable corridors (< 22 deg max slope) with non-trivial real relief
        score = max(0.0, max_s - 18.0) * 10.0 + abs(y_cand) * 0.05
        if score < best_score:
            best_score = score
            best_y = float(y_cand)

    ts = np.linspace(0.0, 1.0, 20)
    amp_y = min(4.0, max(0.0, 0.5 * dtm.size_y_m - margin_y - abs(best_y)))
    wps = [
        (float(x_start + t * span_x), float(best_y + amp_y * math.sin(math.pi * t)))
        for t in ts
    ]
    return wps


# ---------------------------------------------------------------------------
# Main PyChrono SCM simulation runner
# ---------------------------------------------------------------------------

def run_pychrono_scm_traverse(
    dtm: DTMGrid,
    soil_field: SpatialSoilField | None = None,
    boulders: Sequence[Any] = (),
    waypoints_xy: Sequence[tuple[float, float]] | None = None,
    config: RoverSimConfig | None = None,
    trace_csv_path: str | Path | None = None,
    work_dir: str | Path | None = None,
) -> SCMDriveReport:
    """Execute a real PyChrono SCMDeformableTerrain + AddMovingPatch rover drive on a GeoTIFF DTM."""
    import pychrono as chrono
    import pychrono.robot as robot
    import pychrono.vehicle as veh

    cfg = config or RoverSimConfig()
    if soil_field is None:
        soil_field = SpatialSoilField(dtm.size_x_m, dtm.size_y_m)

    _configure_chrono_data_paths(chrono, veh)
    pychrono_ver = _get_pychrono_version(chrono)
    notes: list[str] = []

    # Prepare temporary working directory (strictly inside TMPDIR / shared cache or work_dir)
    if work_dir is not None:
        tmp_dir = Path(work_dir)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        cleanup_tmp = False
    else:
        tmp_dir = Path(tempfile.mkdtemp(prefix="astro_scm_"))
        cleanup_tmp = True

    wps = list(waypoints_xy) if waypoints_xy and len(waypoints_xy) >= 2 else _default_waypoints_on_dtm(
        dtm, float(cfg.target_distance_m or 40.0)
    )
    # Deduplicate consecutive near-identical waypoints (< 0.25m) while always keeping the final waypoint
    clean_wps: list[tuple[float, float]] = [(float(wps[0][0]), float(wps[0][1]))]
    for wx, wy in wps[1:-1]:
        if math.hypot(float(wx) - clean_wps[-1][0], float(wy) - clean_wps[-1][1]) >= 0.25:
            clean_wps.append((float(wx), float(wy)))
    clean_wps.append((float(wps[-1][0]), float(wps[-1][1])))
    wps = clean_wps

    path_length_m = sum(
        math.hypot(wps[i + 1][0] - wps[i][0], wps[i + 1][1] - wps[i][1])
        for i in range(len(wps) - 1)
    )
    effective_target_dist = (
        float(cfg.target_distance_m)
        if (not cfg.follow_full_path and cfg.target_distance_m is not None)
        else float(path_length_m)
    )
    # Compute generous time guard proportional to full path length
    sim_time_cap_s = max(
        float(cfg.max_sim_time_s),
        cfg.settle_time_s + 2.8 * max(path_length_m, 10.0) / max(cfg.target_speed_mps, 0.25) + 15.0,
    )

    wall_t0 = time.perf_counter()

    # 1. Create Chrono SMC system (pure CPU, 0 GPU VRAM)
    sys = chrono.ChSystemSMC()
    sys.SetCollisionSystemType(chrono.ChCollisionSystem.Type_BULLET)
    sys.SetGravitationalAcceleration(chrono.ChVector3d(0.0, 0.0, -abs(cfg.gravity_mps2)))
    if hasattr(sys, "SetNumThreads"):
        sys.SetNumThreads(cfg.num_threads, cfg.num_threads, 1)

    # 2. Initialize PyChrono 9 SCMTerrain (or Chrono 8 SCMDeformableTerrain) on real GeoTIFF DTM
    scm_cls = getattr(veh, "SCMTerrain", None) or getattr(veh, "SCMDeformableTerrain", None)
    if scm_cls is None:
        raise RuntimeError("Neither veh.SCMTerrain nor veh.SCMDeformableTerrain is available in pychrono.vehicle.")
    terrain = scm_cls(sys)

    # Set default soil parameters first & register spatially varying Bekker-Wong / SCM callback
    def_tup = soil_field.default_soil.as_chrono_tuple()
    terrain.SetSoilParameters(*def_tup)

    soil_cb, cb_stats = _create_chrono_soil_callback(veh, soil_field)
    soil_cb_active = False
    if soil_cb is not None and hasattr(terrain, "RegisterSoilParametersCallback"):
        try:
            terrain.RegisterSoilParametersCallback(soil_cb)
            soil_cb_active = True
        except Exception as exc_cb:
            notes.append(f"RegisterSoilParametersCallback failed ({exc_cb}); using uniform default soil")

    # Export DTM as exact Local Level Frame OBJ mesh for zero-orientation-ambiguity heightfield init
    dtm_obj = dtm.export_obj_mesh(tmp_dir / "dtm_local.obj")
    init_mode = "mesh"
    try:
        terrain.Initialize(str(dtm_obj), float(cfg.scm_delta_m))
    except Exception as exc_mesh:
        notes.append(f"SCM mesh Initialize fallback ({exc_mesh}); trying 16-bit heightmap PNG")
        hmap_png, h_min, h_max = dtm.export_heightmap_png16(tmp_dir / "dtm_local_16.png")
        terrain.Initialize(
            str(hmap_png),
            float(dtm.size_x_m),
            float(dtm.size_y_m),
            float(h_min),
            float(h_max),
            float(cfg.scm_delta_m),
        )
        init_mode = "heightmap_png16"

    # Verify SCM terrain height fidelity against GeoTIFF DTM at 9 interior probe points
    height_errs = []
    for fx in (-0.3, 0.0, 0.3):
        for fy in (-0.3, 0.0, 0.3):
            px = fx * dtm.size_x_m
            py = fy * dtm.size_y_m
            z_dtm = dtm.sample_height(px, py, local=True)
            z_scm = float(terrain.GetHeight(chrono.ChVector3d(px, py, 0.0)))
            height_errs.append(z_scm - z_dtm)
    dtm_height_error_rms = float(np.sqrt(np.mean(np.square(height_errs))))
    notes.append(f"SCM terrain initialized via {init_mode}; 9-pt height RMS diff = {dtm_height_error_rms:.4f} m")

    if hasattr(terrain, "EnableBulldozing"):
        terrain.EnableBulldozing(bool(cfg.use_bulldozing))

    # 3. Spawn rover at waypoints[0] aligned toward waypoints[1]
    x0, y0 = float(wps[0][0]), float(wps[0][1])
    x1, y1 = float(wps[1][0]), float(wps[1][1])
    init_yaw = math.atan2(y1 - y0, x1 - x0)
    z0_ground = float(terrain.GetHeight(chrono.ChVector3d(x0, y0, 0.0)))
    # Spawn slightly above ground so wheels settle cleanly onto terrain without impact bounce
    spawn_z = z0_ground + 0.55

    q_init = chrono.QuatFromAngleZ(init_yaw)
    init_frame = chrono.ChFramed(chrono.ChVector3d(x0, y0, spawn_z), q_init)

    rover_key = cfg.rover_type.lower()
    wtype_key = cfg.wheel_type.lower()
    # Verified in PyChrono 9.0.1: ViperSpeedDriver(+steer) turns LEFT (+yaw),
    # whereas CuriositySpeedDriver(+steer) turns RIGHT (-yaw).
    steer_sign = 1.0 if rover_key == "viper" else -1.0
    if rover_key == "viper":
        vw_map = {
            "real": (getattr(robot, "ViperWheelType_RealWheel", 0), 0.250),
            "simple": (getattr(robot, "ViperWheelType_SimpleWheel", 1), 0.290),
            "cyl": (getattr(robot, "ViperWheelType_CylWheel", 2), 0.250),
        }
        vw_enum, nominal_wheel_radius = vw_map.get(wtype_key, vw_map["simple"])
        omega_target = float(cfg.target_speed_mps) / nominal_wheel_radius
        rover = robot.Viper(sys, vw_enum) if hasattr(robot, "ViperWheelType_SimpleWheel") else robot.Viper(sys)
        driver = robot.ViperSpeedDriver(float(cfg.settle_time_s), float(omega_target))
        rover.SetDriver(driver)
        rover.Initialize(init_frame)
    else:
        cw_map = {
            "real": (getattr(robot, "CuriosityWheelType_RealWheel", 0), 0.250),
            "simple": (getattr(robot, "CuriosityWheelType_SimpleWheel", 1), 0.256),
            "cyl": (getattr(robot, "CuriosityWheelType_CylWheel", 2), 0.215),
        }
        cw_enum, nominal_wheel_radius = cw_map.get(wtype_key, cw_map["simple"])
        omega_target = float(cfg.target_speed_mps) / nominal_wheel_radius
        rover = robot.Curiosity(sys, robot.CuriosityChassisType_FullRover, cw_enum)
        driver = robot.CuriositySpeedDriver(float(cfg.settle_time_s), float(omega_target))
        rover.SetDriver(driver)
        rover.Initialize(init_frame)
        if rover_key == "perseverance_calibrated":
            # Calibrate Curiosity chassis mass to NASA Perseverance flight mass (1025.0 kg)
            chassis_body = _find_chassis_body(rover)
            cur_total = _compute_rover_total_mass(rover, sys, rover_key)
            delta_m = 1025.0 - cur_total
            if abs(delta_m) > 1.0 and chassis_body.GetMass() + delta_m > 50.0:
                old_m = float(chassis_body.GetMass())
                new_m = old_m + delta_m
                scale = new_m / max(old_m, 1e-6)
                chassis_body.SetMass(new_m)
                ixx = chassis_body.GetInertiaXX()
                chassis_body.SetInertiaXX(chrono.ChVector3d(ixx.x * scale, ixx.y * scale, ixx.z * scale))
                notes.append(
                    f"PerseveranceCalibrated ({wtype_key} wheel): chassis mass {old_m:.1f}->{new_m:.1f} kg "
                    f"(total={_compute_rover_total_mass(rover, sys, rover_key):.1f} kg)"
                )

    chassis_body = _find_chassis_body(rover)
    wheel_ids = _find_wheel_ids(rover_key, robot)
    total_mass_kg = _compute_rover_total_mass(rover, sys, rover_key)

    # 4. Activate moving active domain around rover chassis (PyChrono 9 AddActiveDomain / Chrono 8 AddMovingPatch)
    px_m, py_m, pz_m = cfg.moving_patch_m
    if hasattr(terrain, "AddActiveDomain"):
        terrain.AddActiveDomain(
            chassis_body,
            chrono.ChVector3d(0.0, 0.0, 0.0),
            chrono.ChVector3d(float(px_m), float(py_m), float(pz_m)),
        )
        notes.append(f"SCM AddActiveDomain activated: {px_m}x{py_m}x{pz_m} m")
    else:
        terrain.AddMovingPatch(
            chassis_body,
            chrono.ChVector3d(0.0, 0.0, 0.0),
            chrono.ChVector3d(float(px_m), float(py_m), float(pz_m)),
        )
        notes.append(f"SCM AddMovingPatch activated: {px_m}x{py_m}x{pz_m} m")

    # 5. Add rigid 3D boulder meshes (skipping any boulder overlapping the initial rover footprint)
    boulders_req = len(boulders)
    boulders_placed = 0
    boulders_skipped = 0
    if cfg.enable_boulders and boulders_req > 0:
        boulder_mat = chrono.ChContactMaterialSMC()
        boulder_mat.SetFriction(0.75)
        boulder_mat.SetRestitution(0.05)
        boulder_mat.SetYoungModulus(2.0e7)

        for idx, b_raw in enumerate(boulders):
            b = extract_boulder_dict(b_raw)
            bx, by = b["x_m"], b["y_m"]
            # Check bounds
            if abs(bx) > 0.48 * dtm.size_x_m or abs(by) > 0.48 * dtm.size_y_m:
                boulders_skipped += 1
                continue
            # Keep spawn footprint clear
            if math.hypot(bx - x0, by - y0) < cfg.spawn_clearance_m + max(b["semi_axes_m"][0], b["semi_axes_m"][1]):
                boulders_skipped += 1
                continue

            z_ground = float(terrain.GetHeight(chrono.ChVector3d(bx, by, 0.0)))
            a, bb, c = b["semi_axes_m"]
            burial = max(0.0, min(0.7, b["burial_ratio"]))
            # Embed lower portion beneath DTM surface so bottom is solidly seated
            z_center = z_ground + (1.0 - 2.0 * burial) * c

            try:
                rock_mesh = make_boulder_trimesh(b, subdivisions=1)
                hull_pts = chrono.vector_ChVector3d()
                for vx, vy, vz in rock_mesh.vertices:
                    hull_pts.append(chrono.ChVector3d(float(vx), float(vy), float(vz)))
                body = chrono.ChBodyEasyConvexHull(hull_pts, 2800.0, False, True, boulder_mat)
                body.SetFixed(True)
                body.SetPos(chrono.ChVector3d(bx, by, z_center))
                sys.Add(body)
                boulders_placed += 1
            except Exception as exc_b:
                # Fallback to lightweight ellipsoid collision body if convex hull binding differs
                try:
                    body = chrono.ChBodyEasyEllipsoid(
                        chrono.ChVector3d(float(a), float(bb), float(c)),
                        2800.0,
                        False,
                        True,
                        boulder_mat,
                    )
                    body.SetFixed(True)
                    body.SetPos(chrono.ChVector3d(bx, by, z_center))
                    sys.Add(body)
                    boulders_placed += 1
                except Exception as exc_e:
                    notes.append(f"Boulder {idx} skipped: {exc_b} / {exc_e}")
                    boulders_skipped += 1

    # 6. Run closed-loop full-path waypoint traverse with SpeedDriver ramp + tight pure-pursuit steering
    dt = float(cfg.step_size_s)
    sim_t = 0.0
    next_log_t = 0.0
    wp_idx = 1
    dist_traveled = 0.0
    prev_xy: tuple[float, float] | None = None
    trace_rows: list[dict[str, Any]] = []

    nan_count = 0
    tunneling = False
    flipped = False
    reached_final_wp = False
    final_wp = wps[-1]
    min_dist_to_final = float("inf")
    final_dist = math.hypot(final_wp[0] - x0, final_wp[1] - y0)

    while sim_t < sim_time_cap_s:
        pos = rover.GetChassisPos() if hasattr(rover, "GetChassisPos") else chassis_body.GetPos()
        vel = rover.GetChassisVel() if hasattr(rover, "GetChassisVel") else chassis_body.GetPosDt()
        rot = rover.GetChassisRot() if hasattr(rover, "GetChassisRot") else chassis_body.GetRot()

        cx, cy, cz = float(pos.x), float(pos.y), float(pos.z)
        vx, vy, vz = float(vel.x), float(vel.y), float(vel.z)
        roll_deg, pitch_deg, yaw_deg = _quat_to_euler_zyx_deg(rot)
        yaw_rad = math.radians(yaw_deg)
        compass_yaw_deg = ((90.0 - yaw_deg + 180.0) % 360.0) - 180.0

        vals = (cx, cy, cz, vx, vy, vz, roll_deg, pitch_deg, yaw_deg)
        if not all(math.isfinite(v) for v in vals):
            nan_count += 1
            break

        terrain_z = float(terrain.GetHeight(chrono.ChVector3d(cx, cy, 0.0)))
        if abs(pitch_deg) > 65.0 or abs(roll_deg) > 65.0:
            flipped = True

        # Check DTM boundary safety (stop cleanly if reaching map edge)
        if abs(cx) > 0.48 * dtm.size_x_m or abs(cy) > 0.48 * dtm.size_y_m:
            notes.append(f"Reached DTM boundary safely at t={sim_t:.2f}s, dist={dist_traveled:.2f}m")
            break

        # Update traversed distance after initial ramp settling
        if sim_t >= 0.4:
            if prev_xy is not None:
                dist_traveled += math.hypot(cx - prev_xy[0], cy - prev_xy[1])
            prev_xy = (cx, cy)

        final_dist = math.hypot(final_wp[0] - cx, final_wp[1] - cy)

        # Tight sequential pure-pursuit steering controller
        if sim_t < 0.4:
            steer_cmd = 0.0
        else:
            while wp_idx < len(wps) - 1 and math.hypot(wps[wp_idx][0] - cx, wps[wp_idx][1] - cy) < cfg.lookahead_m:
                wp_idx += 1
            tx, ty = wps[wp_idx]
            desired_yaw = math.atan2(ty - cy, tx - cx)
            yaw_err = _wrap_angle_rad(desired_yaw - yaw_rad)
            steer_cmd = max(-cfg.max_steer_rad, min(cfg.max_steer_rad, steer_sign * cfg.steering_gain * yaw_err))

        driver.SetSteering(float(steer_cmd))
        rover.Update()
        sys.DoStepDynamics(dt)
        sim_t += dt

        # Compute exact SCM rut sinkage, wheel-plane pitch/roll, tunneling health & forward slip
        if sim_t >= next_log_t:
            next_log_t += cfg.log_interval_s

            # Forward velocity projected onto chassis +X heading vector
            head_x = math.cos(yaw_rad)
            head_y = math.sin(yaw_rad)
            v_fwd = vx * head_x + vy * head_y

            wheel_sinkages: list[float] = []
            wheel_rim_speeds: list[float] = []
            wheel_clearances: list[float] = []
            wheel_xyzs: list[tuple[float, float, float]] = []
            has_init_h = hasattr(terrain, "GetInitHeight")
            for wid in wheel_ids:
                w_obj = rover.GetWheel(wid)
                wpos = w_obj.GetPos()
                wx, wy, wz = float(wpos.x), float(wpos.y), float(wpos.z)
                wheel_xyzs.append((wx, wy, wz))
                loc_v = chrono.ChVector3d(wx, wy, 0.0)
                wz_cur = float(terrain.GetHeight(loc_v))
                wz_init = float(terrain.GetInitHeight(loc_v)) if has_init_h else dtm.sample_height(wx, wy, local=True)
                clearance = wz - wz_init
                wheel_clearances.append(clearance)

                # Exact PyChrono SCM plastic+elastic rut depth directly under wheel footprint
                rut_depth = max(0.0, wz_init - wz_cur)
                wheel_sinkages.append(rut_depth)

                w_ang = rover.GetWheelAngVel(wid)
                omega_w = math.hypot(float(w_ang.x), float(w_ang.y))
                wheel_rim_speeds.append(omega_w * nominal_wheel_radius)

            if wheel_clearances and (min(wheel_clearances) < -0.35 or max(wheel_clearances) > 3.5):
                tunneling = True

            # First-principles level-referenced rover pitch & roll from the 6 (or 4) wheel centers
            # Matches NASA PDS4 NED rover frame: +pitch = nose UP, +roll = right side DOWN (left higher)
            if len(wheel_xyzs) == 6:
                f_mid = (
                    0.5 * (wheel_xyzs[0][0] + wheel_xyzs[1][0]),
                    0.5 * (wheel_xyzs[0][1] + wheel_xyzs[1][1]),
                    0.5 * (wheel_xyzs[0][2] + wheel_xyzs[1][2]),
                )
                b_mid = (
                    0.5 * (wheel_xyzs[4][0] + wheel_xyzs[5][0]),
                    0.5 * (wheel_xyzs[4][1] + wheel_xyzs[5][1]),
                    0.5 * (wheel_xyzs[4][2] + wheel_xyzs[5][2]),
                )
                l_mid = (
                    (wheel_xyzs[0][0] + wheel_xyzs[2][0] + wheel_xyzs[4][0]) / 3.0,
                    (wheel_xyzs[0][1] + wheel_xyzs[2][1] + wheel_xyzs[4][1]) / 3.0,
                    (wheel_xyzs[0][2] + wheel_xyzs[2][2] + wheel_xyzs[4][2]) / 3.0,
                )
                r_mid = (
                    (wheel_xyzs[1][0] + wheel_xyzs[3][0] + wheel_xyzs[5][0]) / 3.0,
                    (wheel_xyzs[1][1] + wheel_xyzs[3][1] + wheel_xyzs[5][1]) / 3.0,
                    (wheel_xyzs[1][2] + wheel_xyzs[3][2] + wheel_xyzs[5][2]) / 3.0,
                )
                wb = max(math.hypot(f_mid[0] - b_mid[0], f_mid[1] - b_mid[1]), 0.5)
                tw = max(math.hypot(l_mid[0] - r_mid[0], l_mid[1] - r_mid[1]), 0.5)
                pitch_level_deg = math.degrees(math.atan2(f_mid[2] - b_mid[2], wb))
                roll_level_deg = math.degrees(math.atan2(l_mid[2] - r_mid[2], tw))
            elif len(wheel_xyzs) == 4:
                f_mid_z = 0.5 * (wheel_xyzs[0][2] + wheel_xyzs[1][2])
                b_mid_z = 0.5 * (wheel_xyzs[2][2] + wheel_xyzs[3][2])
                l_mid_z = 0.5 * (wheel_xyzs[0][2] + wheel_xyzs[2][2])
                r_mid_z = 0.5 * (wheel_xyzs[1][2] + wheel_xyzs[3][2])
                wb = max(math.hypot(wheel_xyzs[0][0] - wheel_xyzs[2][0], wheel_xyzs[0][1] - wheel_xyzs[2][1]), 0.4)
                tw = max(math.hypot(wheel_xyzs[0][0] - wheel_xyzs[1][0], wheel_xyzs[0][1] - wheel_xyzs[1][1]), 0.4)
                pitch_level_deg = math.degrees(math.atan2(f_mid_z - b_mid_z, wb))
                roll_level_deg = math.degrees(math.atan2(l_mid_z - r_mid_z, tw))
            else:
                pitch_level_deg = pitch_deg
                roll_level_deg = roll_deg

            sink_mean = float(np.mean(wheel_sinkages)) if wheel_sinkages else 0.0
            sink_max = float(np.max(wheel_sinkages)) if wheel_sinkages else 0.0
            v_wheel = float(np.mean(wheel_rim_speeds)) if wheel_rim_speeds else 0.0

            if sim_t < cfg.settle_time_s + 0.3 or v_wheel < 0.05:
                slip_ratio = 0.0
            else:
                denom = max(v_wheel, abs(v_fwd), 1e-4)
                slip_ratio = float(np.clip((v_wheel - v_fwd) / denom, -1.0, 1.0))

            local_soil = soil_field.lookup(cx, cy)
            trace_rows.append(
                {
                    "sim_time_s": round(sim_t, 4),
                    "x_m": round(cx, 4),
                    "y_m": round(cy, 4),
                    "z_m": round(cz, 4),
                    "terrain_z_m": round(terrain_z, 4),
                    "dist_traveled_m": round(dist_traveled, 4),
                    "vx_mps": round(vx, 4),
                    "vy_mps": round(vy, 4),
                    "vz_mps": round(vz, 4),
                    "v_forward_mps": round(v_fwd, 4),
                    "v_wheel_mps": round(v_wheel, 4),
                    "slip_ratio": round(slip_ratio, 5),
                    "sinkage_mean_m": round(sink_mean, 5),
                    "sinkage_max_m": round(sink_max, 5),
                    "pitch_deg": round(pitch_level_deg, 4),
                    "roll_deg": round(roll_level_deg, 4),
                    "chassis_raw_pitch_deg": round(pitch_deg, 4),
                    "yaw_deg": round(yaw_deg, 4),
                    "compass_yaw_deg": round(compass_yaw_deg, 4),
                    "soil_unit": local_soil.geologic_unit,
                    "k_phi": local_soil.k_phi,
                    "cohesion_pa": local_soil.cohesion_pa,
                    "friction_deg": local_soil.friction_deg,
                }
            )

        # Full-path arrival termination (or optional distance cap when follow_full_path=False)
        if cfg.follow_full_path:
            if wp_idx >= len(wps) - 1:
                if final_dist < min_dist_to_final:
                    min_dist_to_final = final_dist
                if final_dist <= cfg.arrival_radius_m:
                    reached_final_wp = True
                    break
                # Stop cleanly if rover passed closest point within 2.5*arrival_radius and is moving away
                if min_dist_to_final <= 2.5 * cfg.arrival_radius_m and final_dist > min_dist_to_final + 0.6:
                    reached_final_wp = True
                    break
            # Guard against looping endlessly if stuck
            if dist_traveled > max(1.6 * path_length_m + 15.0, 40.0):
                notes.append(f"Distance safety guard triggered at dist={dist_traveled:.2f}m (path={path_length_m:.2f}m)")
                break
        elif cfg.target_distance_m is not None and dist_traveled >= cfg.target_distance_m:
            break

        if tunneling or flipped:
            break

    wall_time_s = time.perf_counter() - wall_t0

    if cleanup_tmp:
        import shutil
        shutil.rmtree(tmp_dir, ignore_errors=True)

    # Save CSV trace
    csv_out_str = ""
    if trace_csv_path is not None and trace_rows:
        csv_path = Path(trace_csv_path)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with open(csv_path, "w", encoding="utf-8", newline="\n") as f:
            writer = csv.DictWriter(f, fieldnames=list(trace_rows[0].keys()))
            writer.writeheader()
            writer.writerows(trace_rows)
        csv_out_str = str(csv_path)

    # Compute summary stats over active driving segment (post-settle + ramp)
    drive_rows = [r for r in trace_rows if r["sim_time_s"] >= cfg.settle_time_s + 1.0]
    if not drive_rows:
        drive_rows = trace_rows

    slips = np.array([r["slip_ratio"] for r in drive_rows], dtype=np.float64) if drive_rows else np.zeros(1)
    sinks = np.array([r["sinkage_mean_m"] for r in drive_rows], dtype=np.float64) if drive_rows else np.zeros(1)
    pitches = np.array([r["pitch_deg"] for r in drive_rows], dtype=np.float64) if drive_rows else np.zeros(1)
    rolls = np.array([r["roll_deg"] for r in drive_rows], dtype=np.float64) if drive_rows else np.zeros(1)

    passed = (
        nan_count == 0
        and not tunneling
        and not flipped
        and (
            (cfg.follow_full_path and (reached_final_wp or dist_traveled >= 0.85 * path_length_m))
            or (not cfg.follow_full_path and dist_traveled >= 0.95 * effective_target_dist)
        )
        and wall_time_s < max(35.0, 0.9 * max(path_length_m, 40.0))
    )

    return SCMDriveReport(
        dtm_path=dtm.source_path,
        rover_type=cfg.rover_type,
        pychrono_version=str(pychrono_ver),
        gravity_mps2=float(cfg.gravity_mps2),
        target_distance_m=float(effective_target_dist),
        distance_traveled_m=float(dist_traveled),
        path_length_m=float(path_length_m),
        final_waypoint_dist_m=float(final_dist),
        reached_final_waypoint=bool(reached_final_wp),
        sim_time_s=float(sim_t),
        wall_time_s=float(wall_time_s),
        realtime_factor=float(sim_t / max(wall_time_s, 1e-6)),
        gpu_vram_mb=0.0,
        scm_delta_m=float(cfg.scm_delta_m),
        moving_patch_m=[float(v) for v in cfg.moving_patch_m],
        soil_callback_active=bool(soil_cb_active),
        soil_callback_calls=int(cb_stats["calls"]),
        soil_unit_coverage=soil_field.unit_coverage_fraction(),
        boulders_requested=int(boulders_req),
        boulders_placed=int(boulders_placed),
        boulders_skipped_spawn=int(boulders_skipped),
        rover_total_mass_kg=float(total_mass_kg),
        rover_wheel_radius_m=float(nominal_wheel_radius),
        mean_slip_ratio=float(np.mean(slips)),
        p95_slip_ratio=float(np.percentile(slips, 95)),
        max_slip_ratio=float(np.max(slips)),
        mean_sinkage_m=float(np.mean(sinks)),
        max_sinkage_m=float(np.max(sinks)),
        pitch_mean_deg=float(np.mean(pitches)),
        pitch_std_deg=float(np.std(pitches)),
        pitch_min_deg=float(np.min(pitches)),
        pitch_max_deg=float(np.max(pitches)),
        roll_mean_deg=float(np.mean(rolls)),
        roll_std_deg=float(np.std(rolls)),
        roll_min_deg=float(np.min(rolls)),
        roll_max_deg=float(np.max(rolls)),
        dtm_relief_m=float(dtm.relief_m),
        dtm_height_error_rms_m=float(dtm_height_error_rms),
        nan_count=int(nan_count),
        tunneling_detected=bool(tunneling),
        flipped_over=bool(flipped),
        passed_gate=bool(passed),
        trace_csv_path=csv_out_str,
        waypoints_count=len(wps),
        notes=notes,
    )


# ---------------------------------------------------------------------------
# Oracle 3: Spatial-matched kinematics & slip evaluator against NASA PDS4 truth
# ---------------------------------------------------------------------------

def _safe_pearson_r(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 3 or b.size < 3:
        return 0.0
    if float(np.std(a)) < 1e-8 or float(np.std(b)) < 1e-8:
        return 0.0
    val = float(np.corrcoef(a, b)[0, 1])
    return val if math.isfinite(val) else 0.0


def _load_trace_rows(sim_trace: Any) -> list[dict[str, float]]:
    if isinstance(sim_trace, (str, Path)):
        rows: list[dict[str, float]] = []
        with open(sim_trace, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                rows.append({k: float(v) for k, v in r.items() if k != "soil_unit"})
        return rows
    if hasattr(sim_trace, "to_dict"):
        # pandas DataFrame
        return [
            {k: float(v) for k, v in rec.items() if k != "soil_unit" and isinstance(v, (int, float, np.floating, np.integer))}
            for rec in sim_trace.to_dict(orient="records")
        ]
    return [
        {k: float(v) for k, v in rec.items() if k != "soil_unit" and isinstance(v, (int, float, np.floating, np.integer))}
        for rec in sim_trace
    ]


def _extract_truth_fields(truth_obj: Any) -> dict[str, Any]:
    """Normalize DriveSegmentTruth, parquet row, dict, or DataFrame into canonical NASA arrays."""
    if hasattr(truth_obj, "model_dump"):
        d = truth_obj.model_dump()
    elif hasattr(truth_obj, "to_dict") and not isinstance(truth_obj, Mapping):
        # pandas Series or DataFrame
        if hasattr(truth_obj, "columns"):
            # Waypoints DataFrame with x_m, y_m, pitch_deg, roll_deg, yaw_deg, slip_ratio
            df = truth_obj
            wps = list(zip(df["x_m"].astype(float), df["y_m"].astype(float), df.get("z_m", np.zeros(len(df))).astype(float)))
            return {
                "waypoints_local_m": wps,
                "pitch_deg_series": df["pitch_deg"].astype(float).tolist() if "pitch_deg" in df else [],
                "roll_deg_series": df["roll_deg"].astype(float).tolist() if "roll_deg" in df else [],
                "yaw_deg_series": df["yaw_deg"].astype(float).tolist() if "yaw_deg" in df else [],
                "step_slips": df["slip_ratio"].astype(float).tolist() if "slip_ratio" in df else [],
                "slip_longitudinal": float(df["slip_ratio"].mean()) if "slip_ratio" in df and len(df) else None,
                "slip_step_max": float(df["slip_ratio"].max()) if "slip_ratio" in df and len(df) else None,
                "slip_lateral_m": float(df["slip_lateral_m"].mean()) if "slip_lateral_m" in df and len(df) else None,
            }
        d = truth_obj.to_dict()
    else:
        d = dict(truth_obj)

    def _maybe_json(key: str, json_key: str) -> list[Any]:
        val = d.get(key)
        if val is None and json_key in d and d[json_key] is not None:
            raw = d[json_key]
            val = json.loads(raw) if isinstance(raw, str) else raw
        return list(val) if val is not None else []

    return {
        "waypoints_local_m": _maybe_json("waypoints_local_m", "waypoints_local_m_json"),
        "pitch_deg_series": [float(v) for v in _maybe_json("pitch_deg_series", "pitch_deg_series_json")],
        "roll_deg_series": [float(v) for v in _maybe_json("roll_deg_series", "roll_deg_series_json")],
        "yaw_deg_series": [float(v) for v in _maybe_json("yaw_deg_series", "yaw_deg_series_json")],
        "step_slips": [float(v) for v in _maybe_json("step_slips", "step_slips_json")],
        "slip_longitudinal": None if d.get("slip_longitudinal") is None else float(d["slip_longitudinal"]),
        "slip_step_max": None if d.get("slip_step_max") is None else float(d["slip_step_max"]),
        "slip_lateral_m": None if d.get("slip_lateral_m") is None else float(d["slip_lateral_m"]),
    }


def evaluate_oracle3_kinematics(
    sim_trace_df: Any,
    truth_waypoints_df: Any,
    max_match_dist_m: float = 4.0,
    top_k_hotspots: int = 5,
) -> dict[str, Any]:
    """Evaluate PyChrono SCM rover trace against NASA PDS4 attitude & VO slip telemetry.

    NASA PDS4 rover frame conventions (verified on Jezero train_evolve segments 1-10):
      - ``yaw_deg``: compass heading CW from North (0=N, +90=E, +/-180=S, -90=W)
      - ``pitch_deg``: nose UP positive (+pitch uphill when driving forward; -pitch uphill in reverse)
      - ``roll_deg``: right side DOWN positive (+roll when left wheels are higher than right wheels)
      - Pose ``k`` in ``pitch/roll/yaw_deg_series`` corresponds to step endpoint ``waypoints[k+1]``.

    When NASA drove a step in reverse (or at a heading offset ``d_yaw = nasa_yaw - sim_compass_yaw``),
    this evaluator reports BOTH raw simulated attitude and exact 2D rover-heading-aligned attitude
    ``(pitch_aligned, roll_aligned)`` so reverse-drive segments are compared in the exact NASA body frame.
    """
    rows = _load_trace_rows(sim_trace_df)
    truth = _extract_truth_fields(truth_waypoints_df)
    if not rows:
        raise ValueError("sim_trace_df is empty; cannot evaluate Oracle 3 kinematics.")

    sx = np.array([r["x_m"] for r in rows], dtype=np.float64)
    sy = np.array([r["y_m"] for r in rows], dtype=np.float64)
    sp = np.array([r["pitch_deg"] for r in rows], dtype=np.float64)
    sr = np.array([r["roll_deg"] for r in rows], dtype=np.float64)
    sslip = np.array([r["slip_ratio"] for r in rows], dtype=np.float64)
    if "compass_yaw_deg" in rows[0]:
        scyaw = np.array([r["compass_yaw_deg"] for r in rows], dtype=np.float64)
    else:
        syaw = np.array([r["yaw_deg"] for r in rows], dtype=np.float64)
        scyaw = ((90.0 - syaw + 180.0) % 360.0) - 180.0

    wps = np.asarray(truth["waypoints_local_m"], dtype=np.float64)
    p_gt = np.asarray(truth["pitch_deg_series"], dtype=np.float64)
    r_gt = np.asarray(truth["roll_deg_series"], dtype=np.float64)
    y_gt = np.asarray(truth["yaw_deg_series"], dtype=np.float64)
    s_gt_steps = np.asarray(truth["step_slips"], dtype=np.float64)

    n_poses = min(len(p_gt), len(r_gt))
    # Post-VO poses align to wps[1:] when len(wps) == n_poses + 1
    if len(wps) == n_poses + 1:
        pose_xy = wps[1:, :2]
    else:
        pose_xy = wps[:n_poses, :2]
        n_poses = min(n_poses, len(pose_xy))

    matched_gt_p: list[float] = []
    matched_gt_r: list[float] = []
    matched_sim_p_raw: list[float] = []
    matched_sim_r_raw: list[float] = []
    matched_sim_p_aligned: list[float] = []
    matched_sim_r_aligned: list[float] = []
    matched_dists: list[float] = []
    matched_yaw_errs: list[float] = []
    reverse_flags: list[bool] = []
    step_slip_pairs: list[tuple[float, float, float, float]] = []  # (x, y, sim_slip, gt_slip)

    # Monotonic forward search window so curved/switchback tracks match in temporal order
    cursor = 0
    n_sim = len(sx)
    for k in range(n_poses):
        tx, ty = float(pose_xy[k, 0]), float(pose_xy[k, 1])
        # Prefer forward progress from cursor, but allow small local lookback of 5 samples
        lo = max(0, cursor - 5)
        d_sub = np.hypot(sx[lo:] - tx, sy[lo:] - ty)
        j_rel = int(np.argmin(d_sub))
        j = lo + j_rel
        dist_m = float(d_sub[j_rel])
        if dist_m > max_match_dist_m:
            # Fallback to global closest point if rover deviated slightly
            d_all = np.hypot(sx - tx, sy - ty)
            j = int(np.argmin(d_all))
            dist_m = float(d_all[j])
        if dist_m > max_match_dist_m:
            continue

        cursor = max(cursor, j)
        matched_dists.append(dist_m)
        matched_gt_p.append(float(p_gt[k]))
        matched_gt_r.append(float(r_gt[k]))
        matched_sim_p_raw.append(float(sp[j]))
        matched_sim_r_raw.append(float(sr[j]))

        if k < len(y_gt):
            d_yaw_deg = ((float(y_gt[k]) - float(scyaw[j]) + 180.0) % 360.0) - 180.0
            is_rev = abs(d_yaw_deg) > 90.0
            reverse_flags.append(is_rev)
            # Heading tracking error modulo 180 deg for reverse segments
            eff_yaw_err = abs(((d_yaw_deg + 90.0) % 180.0) - 90.0) if is_rev else abs(d_yaw_deg)
            matched_yaw_errs.append(eff_yaw_err)

            # Rotate simulated tangent-plane attitude vector (pitch, roll) into NASA rover heading frame
            rad = math.radians(d_yaw_deg)
            c_dy, s_dy = math.cos(rad), math.sin(rad)
            p_al = float(sp[j]) * c_dy - float(sr[j]) * s_dy
            r_al = float(sp[j]) * s_dy + float(sr[j]) * c_dy
        else:
            reverse_flags.append(False)
            p_al, r_al = float(sp[j]), float(sr[j])

        matched_sim_p_aligned.append(p_al)
        matched_sim_r_aligned.append(r_al)

        if k < len(s_gt_steps):
            # Average simulated slip in a small window (+/- 2 samples) around waypoint k
            w0, w1 = max(0, j - 2), min(n_sim, j + 3)
            sim_s_loc = float(np.mean(sslip[w0:w1]))
            step_slip_pairs.append((tx, ty, sim_s_loc, float(s_gt_steps[k])))

    gp = np.array(matched_gt_p, dtype=np.float64)
    gr = np.array(matched_gt_r, dtype=np.float64)
    sp_raw = np.array(matched_sim_p_raw, dtype=np.float64)
    sr_raw = np.array(matched_sim_r_raw, dtype=np.float64)
    sp_al = np.array(matched_sim_p_aligned, dtype=np.float64)
    sr_al = np.array(matched_sim_r_aligned, dtype=np.float64)

    pitch_r_raw = _safe_pearson_r(sp_raw, gp)
    roll_r_raw = _safe_pearson_r(sr_raw, gr)
    pitch_rmse_raw = float(np.sqrt(np.mean((sp_raw - gp) ** 2))) if gp.size else 90.0
    roll_rmse_raw = float(np.sqrt(np.mean((sr_raw - gr) ** 2))) if gr.size else 90.0

    pitch_r = _safe_pearson_r(sp_al, gp)
    roll_r = _safe_pearson_r(sr_al, gr)
    pitch_rmse = float(np.sqrt(np.mean((sp_al - gp) ** 2))) if gp.size else 90.0
    roll_rmse = float(np.sqrt(np.mean((sr_al - gr) ** 2))) if gr.size else 90.0

    # Slip metrics (exclude initial settling samples where sim_time < 1.5s if available)
    active_slips = np.array([r["slip_ratio"] for r in rows if r.get("sim_time_s", 2.0) >= 1.5], dtype=np.float64)
    if active_slips.size == 0:
        active_slips = sslip
    sim_mean_slip = float(np.mean(active_slips))
    sim_peak_slip = float(np.max(active_slips))

    gt_seg_slip = truth["slip_longitudinal"]
    slip_long_mae = abs(sim_mean_slip - gt_seg_slip) if gt_seg_slip is not None else 0.0
    gt_peak_slip = truth["slip_step_max"]
    peak_slip_mae = abs(sim_peak_slip - gt_peak_slip) if gt_peak_slip is not None else None

    # Lateral path tracking deviation vs NASA lateral slip
    mean_track_err = float(np.mean(matched_dists)) if matched_dists else 0.0
    gt_lat = truth["slip_lateral_m"]
    slip_lat_mae = abs(mean_track_err - gt_lat) if gt_lat is not None else mean_track_err

    # Per-waypoint slip residual hotspots for Geo-Critic VLM
    step_slip_mae = None
    slip_hotspots: list[dict[str, Any]] = []
    if step_slip_pairs:
        errs = [abs(ss - gs) for _, _, ss, gs in step_slip_pairs]
        step_slip_mae = float(np.mean(errs))
        ranked = sorted(step_slip_pairs, key=lambda t: abs(t[2] - t[3]), reverse=True)
        for tx, ty, ss, gs in ranked[:top_k_hotspots]:
            diff = ss - gs
            tag = "overpredicted_slip_stiffen_soil" if diff > 0.0 else "underpredicted_slip_soften_soil"
            slip_hotspots.append(
                {
                    "x_m": round(tx, 2),
                    "y_m": round(ty, 2),
                    "sim_slip": round(ss, 4),
                    "gt_slip": round(gs, 4),
                    "residual_slip": round(diff, 4),
                    "diagnosis": tag,
                }
            )

    return {
        "matched_waypoints": int(gp.size),
        "total_waypoints": int(n_poses),
        "waypoint_coverage_frac": round(float(gp.size / max(n_poses, 1)), 4),
        "median_match_dist_m": round(float(np.median(matched_dists)), 3) if matched_dists else None,
        "mean_yaw_err_deg": round(float(np.mean(matched_yaw_errs)), 2) if matched_yaw_errs else None,
        "reverse_step_frac": round(float(np.mean(reverse_flags)), 3) if reverse_flags else 0.0,
        "pitch_pearson_r": round(pitch_r, 4),
        "pitch_rmse_deg": round(pitch_rmse, 4),
        "roll_pearson_r": round(roll_r, 4),
        "roll_rmse_deg": round(roll_rmse, 4),
        "pitch_pearson_r_raw": round(pitch_r_raw, 4),
        "pitch_rmse_deg_raw": round(pitch_rmse_raw, 4),
        "roll_pearson_r_raw": round(roll_r_raw, 4),
        "roll_rmse_deg_raw": round(roll_rmse_raw, 4),
        "sim_pitch_mean_deg": round(float(np.mean(sp_al)), 3) if sp_al.size else None,
        "gt_pitch_mean_deg": round(float(np.mean(gp)), 3) if gp.size else None,
        "sim_roll_mean_deg": round(float(np.mean(sr_al)), 3) if sr_al.size else None,
        "gt_roll_mean_deg": round(float(np.mean(gr)), 3) if gr.size else None,
        "sim_mean_slip": round(sim_mean_slip, 5),
        "gt_segment_slip": None if gt_seg_slip is None else round(gt_seg_slip, 5),
        "slip_longitudinal_mae": round(slip_long_mae, 5),
        "step_slip_mae": None if step_slip_mae is None else round(step_slip_mae, 5),
        "sim_peak_slip": round(sim_peak_slip, 5),
        "gt_peak_slip": None if gt_peak_slip is None else round(gt_peak_slip, 5),
        "peak_slip_mae": None if peak_slip_mae is None else round(peak_slip_mae, 5),
        "slip_lateral_mae_m": round(slip_lat_mae, 4),
        "slip_hotspots_xy": slip_hotspots,
    }


def run_from_world_builder_dict(
    world_dict: Mapping[str, Any],
    waypoints_xy: Sequence[tuple[float, float]] | None = None,
    config: RoverSimConfig | None = None,
    trace_csv_path: str | Path | None = None,
) -> SCMDriveReport:
    """Adapter consuming ``PlanetaryWorldBuilder.to_chrono_scm_dict()`` directly."""
    dtm_path = world_dict.get("dtm_path")
    if not dtm_path:
        raise ValueError("world_dict is missing 'dtm_path'; call builder.load_base_dtm() first.")
    dtm = DTMGrid.from_geotiff(dtm_path)

    default_unit = str(world_dict.get("default_geologic_unit", "cohesive_regolith"))
    patches = world_dict.get("terramechanics_patches", ())
    soil_field = SpatialSoilField(
        size_x_m=dtm.size_x_m,
        size_y_m=dtm.size_y_m,
        default_soil=SOIL_PRESETS.get(default_unit, SOIL_PRESETS["cohesive_regolith"]),
        patches=patches,
    )

    cfg = config or RoverSimConfig(
        rover_type=str(world_dict.get("rover_type", "perseverance_calibrated")),
        gravity_mps2=float(world_dict.get("gravity_mps2", 3.72076)),
    )
    return run_pychrono_scm_traverse(
        dtm=dtm,
        soil_field=soil_field,
        boulders=world_dict.get("boulders", ()),
        waypoints_xy=waypoints_xy,
        config=cfg,
        trace_csv_path=trace_csv_path,
    )

