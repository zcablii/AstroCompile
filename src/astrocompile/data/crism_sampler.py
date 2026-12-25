"""Real pixel-level CRISM MTRDR summary parameter (SR) fetcher and HiRISE-aligned sampler.

Reads ONLY the 6 terramechanics-relevant bands from NASA PDS Geosciences Node CRISM MTRDR
Band-Sequential (BSQ, PC_REAL float32) summary parameter cubes via HTTP Range-Reads:
    OLINDEX3, MIN2295_2480, D2300, BD1900_2, LCPINDEX2, HCPINDEX2

Hard scientific integrity guardrails:
- Masks CRISM MTRDR fill/invalid sentinel values (65535.0 / non-finite / |v| > 1e4) to NaN.
- Maps exact PDS3 IMAGE_MAP_PROJECTION equirectangular coordinates (R=3394839.8133 m,
  lat_ts=15.0 deg, LINE/SAMPLE_PROJECTION_OFFSET, MAP_SCALE) onto each target site's
  local Mars HiRISE DTM grid.
- Priority order: FRT00005C5E (18 m/px) -> FRT000047A3 (18 m/px) -> HRL000040FF (36 m/px).
- If a site has zero valid pixel coverage across all real CRISM cubes, explicitly logs
  crism_product_id=None and coverage_frac=0.0 with NaN arrays — NEVER fabricates mineral values.
"""

from __future__ import annotations

import json
import math
import re
import time
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np

from astrocompile.data.hirise_crism import (
    JEZERO_CRISM_MTRDR_CATALOG,
    MARS_RADIUS_M,
    USER_AGENT,
    fetch_crism_mtrdr_metadata,
)

CRISM_CORE_BANDS: tuple[str, ...] = (
    "OLINDEX3",
    "MIN2295_2480",
    "D2300",
    "BD1900_2",
    "LCPINDEX2",
    "HCPINDEX2",
)

CRISM_PRIORITY_ORDER: tuple[str, ...] = (
    "FRT00005C5E",
    "FRT000047A3",
    "HRL000040FF",
)


@dataclass
class CRISMCubeProjection:
    obs_id: str
    product_id: str
    sr_lbl_url: str
    sr_img_url: str
    lines: int
    samples: int
    bands: int
    a_axis_radius_m: float
    center_lat_deg: float
    center_lon_deg: float
    map_scale_m: float
    line_proj_offset: float
    sample_proj_offset: float
    lat_min_deg: float
    lat_max_deg: float
    lon_min_deg: float
    lon_max_deg: float
    band_index_1based: dict[str, int]


@dataclass
class CRISMSiteSample:
    site_id: str
    crism_product_id: Optional[str]
    obs_id: Optional[str]
    source_img_url: Optional[str]
    source_lbl_url: Optional[str]
    map_scale_m_per_px: Optional[float]
    grid_shape: tuple[int, int]
    coverage_frac: float
    valid_pixels: int
    total_pixels: int
    band_stats: dict[str, dict[str, float]]
    bands: dict[str, np.ndarray]
    valid_mask: np.ndarray


def _http_range_get(
    url: str,
    start_byte: int,
    end_byte: int,
    timeout: int = 45,
    max_attempts: int = 4,
) -> bytes:
    """Fetch an exact inclusive byte range [start_byte, end_byte] with retry."""
    expected = end_byte - start_byte + 1
    last_err: Optional[Exception] = None
    for attempt in range(1, max_attempts + 1):
        try:
            req = urllib.request.Request(
                url,
                headers={
                    "User-Agent": USER_AGENT,
                    "Range": f"bytes={start_byte}-{end_byte}",
                },
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = resp.read()
            if len(data) != expected:
                raise IOError(
                    f"Short Range-Read on {url}: got {len(data)} bytes, expected {expected}"
                )
            return data
        except Exception as exc:
            last_err = exc
            if attempt < max_attempts:
                time.sleep(1.5 * attempt)
    raise RuntimeError(f"Range-Read failed after {max_attempts} attempts for {url}: {last_err}") from last_err


def _parse_float(lbl: str, key: str) -> float:
    m = re.search(rf"^\s*{re.escape(key)}\s*=\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)", lbl, re.M)
    if not m:
        raise ValueError(f"CRISM PDS3 key '{key}' missing from label")
    return float(m.group(1))


def load_crism_cube_projection(obs_id: str, cache_dir: Path) -> CRISMCubeProjection:
    """Load exact PDS3 projection and band index metadata from cached/live CRISM SR label."""
    meta_list = fetch_crism_mtrdr_metadata(obs_ids=[obs_id], cache_dir=cache_dir)
    meta = meta_list[0]
    lbl_path = cache_dir / f"{obs_id}_sr_mtr3.lbl"
    lbl = lbl_path.read_text(encoding="utf-8", errors="replace")

    return CRISMCubeProjection(
        obs_id=obs_id,
        product_id=meta.product_id,
        sr_lbl_url=meta.sr_lbl_url,
        sr_img_url=meta.sr_img_url,
        lines=meta.n_lines,
        samples=meta.n_samples,
        bands=meta.n_bands,
        a_axis_radius_m=_parse_float(lbl, "A_AXIS_RADIUS") * 1000.0,
        center_lat_deg=_parse_float(lbl, "CENTER_LATITUDE"),
        center_lon_deg=_parse_float(lbl, "CENTER_LONGITUDE"),
        map_scale_m=_parse_float(lbl, "MAP_SCALE") * 1000.0,
        line_proj_offset=_parse_float(lbl, "LINE_PROJECTION_OFFSET"),
        sample_proj_offset=_parse_float(lbl, "SAMPLE_PROJECTION_OFFSET"),
        lat_min_deg=meta.lat_min_deg,
        lat_max_deg=meta.lat_max_deg,
        lon_min_deg=meta.lon_min_deg,
        lon_max_deg=meta.lon_max_deg,
        band_index_1based=meta.band_index_1based,
    )


def ensure_crism_core_bands_cached(
    obs_id: str,
    cache_dir: Path,
    bands: tuple[str, ...] = CRISM_CORE_BANDS,
    force_redownload: bool = False,
    lat_window_deg: Optional[tuple[float, float]] = None,
) -> tuple[CRISMCubeProjection, dict[str, np.ndarray]]:
    """Parallel HTTP Range-Read of ONLY the requested 6 mineral BSQ bands (and optional lat corridor)."""
    from concurrent.futures import ThreadPoolExecutor

    cache_dir.mkdir(parents=True, exist_ok=True)
    proj = load_crism_cube_projection(obs_id, cache_dir)
    npz_path = cache_dir / f"{obs_id}_sr_core6.npz"

    if not force_redownload and npz_path.exists() and npz_path.stat().st_size > 1000:
        loaded = np.load(npz_path)
        if all(b in loaded for b in bands):
            return proj, {b: loaded[b].astype(np.float32) for b in bands}

    # Optional corridor row slice in BSQ cube so we transfer only rows covering target latitudes
    r0, r1 = 0, proj.lines
    if lat_window_deg is not None:
        lat_lo, lat_hi = min(lat_window_deg), max(lat_window_deg)
        y_hi = proj.a_axis_radius_m * math.radians(lat_hi)
        y_lo = proj.a_axis_radius_m * math.radians(lat_lo)
        l_top = int(math.floor(proj.line_proj_offset - y_hi / proj.map_scale_m - 1.0)) - 12
        l_bot = int(math.ceil(proj.line_proj_offset - y_lo / proj.map_scale_m - 1.0)) + 12
        r0 = max(0, min(proj.lines - 1, l_top))
        r1 = max(r0 + 1, min(proj.lines, l_bot))

    row_bytes = proj.samples * 4  # PC_REAL float32
    band_bytes = proj.lines * row_bytes

    def _fetch_one(bname: str) -> tuple[str, np.ndarray]:
        if bname not in proj.band_index_1based:
            raise KeyError(f"Band '{bname}' not found in CRISM {obs_id}")
        b_idx0 = proj.band_index_1based[bname] - 1
        start = b_idx0 * band_bytes + r0 * row_bytes
        end = b_idx0 * band_bytes + r1 * row_bytes - 1
        raw = _http_range_get(proj.sr_img_url, start, end, timeout=60, max_attempts=4)
        sub = np.frombuffer(raw, dtype="<f4").reshape((r1 - r0, proj.samples)).copy()
        invalid = (~np.isfinite(sub)) | (sub >= 65534.0) | (np.abs(sub) > 1e4)
        sub[invalid] = np.nan
        full = np.full((proj.lines, proj.samples), np.nan, dtype=np.float32)
        full[r0:r1, :] = sub
        return bname, full

    arrays: dict[str, np.ndarray] = {}
    with ThreadPoolExecutor(max_workers=min(6, len(bands))) as ex:
        for bname, arr in ex.map(_fetch_one, bands):
            arrays[bname] = arr

    np.savez_compressed(npz_path, **arrays)
    return proj, arrays


def _sample_cube_on_site_grid(
    proj: CRISMCubeProjection,
    cube_bands: dict[str, np.ndarray],
    center_lat_deg: float,
    center_lon_deg: float,
    size_xy_m: tuple[float, float],
    grid_shape: tuple[int, int],
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Sample real CRISM BSQ bands onto a local Mars Equirectangular site grid (H, W)."""
    h, w = grid_shape
    sx, sy = float(size_xy_m[0]), float(size_xy_m[1])

    # Pixel-center offsets in local meters: row 0 = north (+sy/2), col 0 = west (-sx/2)
    xs_local = np.linspace(-0.5 * sx + 0.5 * (sx / w), 0.5 * sx - 0.5 * (sx / w), w, dtype=np.float64)
    ys_local = np.linspace(0.5 * sy - 0.5 * (sy / h), -0.5 * sy + 0.5 * (sy / h), h, dtype=np.float64)
    gx, gy = np.meshgrid(xs_local, ys_local)

    # Convert local ground meters -> planetocentric (lat, lon) on Mars sphere R=3396190
    cos_site = math.cos(math.radians(center_lat_deg))
    lat_grid_rad = math.radians(center_lat_deg) + gy / MARS_RADIUS_M
    lon_grid_rad = math.radians(center_lon_deg) + gx / (MARS_RADIUS_M * cos_site)

    # Project onto CRISM PDS3 Equirectangular pixel coordinates (0-based)
    cos_ts = math.cos(math.radians(proj.center_lat_deg))
    x_crism = proj.a_axis_radius_m * cos_ts * (lon_grid_rad - math.radians(proj.center_lon_deg))
    y_crism = proj.a_axis_radius_m * lat_grid_rad
    s0 = (x_crism / proj.map_scale_m) + proj.sample_proj_offset - 1.0
    l0 = proj.line_proj_offset - (y_crism / proj.map_scale_m) - 1.0

    # Nearest-pixel sampling with strict in-bounds check (avoids smearing NaNs across valid boundaries)
    si = np.rint(s0).astype(np.int64)
    li = np.rint(l0).astype(np.int64)
    in_bounds = (si >= 0) & (si < proj.samples) & (li >= 0) & (li < proj.lines)
    si_clip = np.clip(si, 0, proj.samples - 1)
    li_clip = np.clip(li, 0, proj.lines - 1)

    sampled: dict[str, np.ndarray] = {}
    valid_any = np.zeros((h, w), dtype=bool)
    for bname, arr in cube_bands.items():
        out = np.full((h, w), np.nan, dtype=np.float32)
        vals = arr[li_clip, si_clip]
        mask = in_bounds & np.isfinite(vals)
        out[mask] = vals[mask]
        sampled[bname] = out
        valid_any |= mask

    return sampled, valid_any


def sample_crism_for_site(
    site_id: str,
    center_lat_deg: float,
    center_lon_deg: float,
    size_xy_m: tuple[float, float],
    grid_shape: tuple[int, int],
    cache_dir: Path,
    priority_obs: tuple[str, ...] = CRISM_PRIORITY_ORDER,
    bands: tuple[str, ...] = CRISM_CORE_BANDS,
    loaded_cubes: Optional[dict[str, tuple[CRISMCubeProjection, dict[str, np.ndarray]]]] = None,
) -> CRISMSiteSample:
    """Sample real CRISM MTRDR mineral bands aligned to a site DTM, with honest fallback & coverage logging."""
    h, w = grid_shape
    total_px = h * w
    best_sample: Optional[CRISMSiteSample] = None

    for obs_id in priority_obs:
        if obs_id not in JEZERO_CRISM_MTRDR_CATALOG:
            continue
        if loaded_cubes is not None and obs_id in loaded_cubes:
            proj, cube_bands = loaded_cubes[obs_id]
        else:
            proj = load_crism_cube_projection(obs_id, cache_dir)
            # Fast bounding-box pre-check before downloading cube bands
            margin_deg = 0.01
            if not (
                proj.lat_min_deg - margin_deg <= center_lat_deg <= proj.lat_max_deg + margin_deg
                and proj.lon_min_deg - margin_deg <= center_lon_deg <= proj.lon_max_deg + margin_deg
            ):
                continue
            proj, cube_bands = ensure_crism_core_bands_cached(obs_id, cache_dir, bands=bands)
            if loaded_cubes is not None:
                loaded_cubes[obs_id] = (proj, cube_bands)

        sampled, valid_mask = _sample_cube_on_site_grid(
            proj=proj,
            cube_bands=cube_bands,
            center_lat_deg=center_lat_deg,
            center_lon_deg=center_lon_deg,
            size_xy_m=size_xy_m,
            grid_shape=grid_shape,
        )
        n_valid = int(valid_mask.sum())
        cov = n_valid / float(total_px)

        if n_valid > 0:
            bstats: dict[str, dict[str, float]] = {}
            for bname, arr in sampled.items():
                v = arr[np.isfinite(arr)]
                if v.size > 0:
                    p10, p50, p90 = np.percentile(v, [10, 50, 90])
                    bstats[bname] = {
                        "mean": round(float(v.mean()), 6),
                        "std": round(float(v.std()), 6),
                        "p10": round(float(p10), 6),
                        "median": round(float(p50), 6),
                        "p90": round(float(p90), 6),
                        "valid_px": int(v.size),
                    }
            cand = CRISMSiteSample(
                site_id=site_id,
                crism_product_id=proj.product_id,
                obs_id=obs_id,
                source_img_url=proj.sr_img_url,
                source_lbl_url=proj.sr_lbl_url,
                map_scale_m_per_px=round(proj.map_scale_m, 3),
                grid_shape=(h, w),
                coverage_frac=round(cov, 4),
                valid_pixels=n_valid,
                total_pixels=total_px,
                band_stats=bstats,
                bands=sampled,
                valid_mask=valid_mask,
            )
            # Prefer full-coverage high-res FRT; otherwise keep highest-coverage real scene
            if cov >= 0.90:
                return cand
            if best_sample is None or cov > best_sample.coverage_frac:
                best_sample = cand

    if best_sample is not None:
        return best_sample

    # Honest zero-coverage return — NEVER fabricate mineral indices!
    empty_bands = {b: np.full((h, w), np.nan, dtype=np.float32) for b in bands}
    return CRISMSiteSample(
        site_id=site_id,
        crism_product_id=None,
        obs_id=None,
        source_img_url=None,
        source_lbl_url=None,
        map_scale_m_per_px=None,
        grid_shape=(h, w),
        coverage_frac=0.0,
        valid_pixels=0,
        total_pixels=total_px,
        band_stats={},
        bands=empty_bands,
        valid_mask=np.zeros((h, w), dtype=bool),
    )


def save_crism_site_sample(sample: CRISMSiteSample, out_dir: Path) -> tuple[Path, Path]:
    """Save aligned CRISM mineral grids (NPZ) and provenance/summary metadata (JSON)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / "crism_summary.npz"
    json_path = out_dir / "crism_summary.json"

    save_dict: dict[str, np.ndarray] = {
        k: v.astype(np.float32) for k, v in sample.bands.items()
    }
    save_dict["valid_mask"] = sample.valid_mask.astype(np.uint8)
    np.savez_compressed(npz_path, **save_dict)

    meta = {
        "site_id": sample.site_id,
        "crism_product_id": sample.crism_product_id,
        "obs_id": sample.obs_id,
        "source_img_url": sample.source_img_url,
        "source_lbl_url": sample.source_lbl_url,
        "map_scale_m_per_px": sample.map_scale_m_per_px,
        "grid_shape": list(sample.grid_shape),
        "coverage_frac": sample.coverage_frac,
        "valid_pixels": sample.valid_pixels,
        "total_pixels": sample.total_pixels,
        "band_names": list(sample.bands.keys()),
        "band_stats": sample.band_stats,
        "crism_summary_means": {
            k: v["mean"] for k, v in sample.band_stats.items() if "mean" in v
        },
        "npz_path": str(npz_path),
    }
    json_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return npz_path, json_path
