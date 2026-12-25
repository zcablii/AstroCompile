"""Global Mars 100 m Quantitative THEMIS Thermal Inertia & TES Albedo streamer.

Streams real public-domain USGS Astrogeology / ASU 32-bit Quantitative THEMIS
Global Thermal Inertia Mosaic tiles (100 m/px, J m^-2 K^-1 s^-1/2 [tiu],
Fergason et al. 2006; Christensen et al. 2013) and MGS TES Global Bolometric
Albedo (7.41 km/px, Christensen et al. 2001) via GDAL `/vsicurl/` HTTP
Range-Reads without downloading multi-GB global mosaics.

Covers 100% of Mars between 60 deg S and 60 deg N — solving the CRISM FRT
coverage gap (0% coverage on Jezero Western Rim blind sites seg_09..seg_20)
and providing a universal orbital physical predictor of grain size, bedrock
induration, and rover wheel sinkage across both Jezero Crater (Mars 2020)
and Gale Crater (MSL Curiosity).
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
import rasterio.warp
from osgeo import gdal
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.windows import Window, from_bounds

MARS_EQC_PROJ4 = "+proj=eqc +lat_ts=0 +lat_0=0 +lon_0=0 +x_0=0 +y_0=0 +R=3396190 +units=m +no_defs"
MARS_LONLAT_PROJ4 = "+proj=longlat +R=3396190 +no_defs"

THEMIS_TI_S3_BASE = (
    "https://asc-astropedia.s3.us-west-2.amazonaws.com/"
    "Mars/Odyssey/THEMIS-Global-Thermal-Inertia-Mosaic/Quantitative-32-Bit/"
)
THEMIS_TI_ASTROPEDIA_URL = (
    "https://astrogeology.usgs.gov/search/map/mars-themis-derived-global-thermal-inertia-mosaic"
)
TES_ALBEDO_URL = (
    "https://asc-pds-services.s3.us-west-2.amazonaws.com/"
    "mosaic/Mars_MGS_TES_Albedo_mosaic_global_7410m.tif"
)

THEMIS_TI_DOI = "10.1029/2005JE002583"  # Fergason, Christensen & Kieffer (2006), JGR Planets
TES_ALBEDO_DOI = "10.1029/2000JE001370"  # Christensen et al. (2001), JGR Planets

# Valid physical Mars thermal inertia range [tiu = J m^-2 K^-1 s^-1/2]
TI_MIN_VALID: float = 10.0
TI_MAX_VALID: float = 2500.0
TI_NODATA: float = -9999.0


def _configure_gdal_range_read() -> None:
    os.environ["GDAL_DISABLE_READDIR_ON_OPEN"] = "EMPTY_DIR"
    os.environ["VSI_CACHE"] = "FALSE"
    os.environ["CPL_VSIL_CURL_CHUNK_SIZE"] = "262144"
    os.environ["GDAL_HTTP_TIMEOUT"] = "30"
    os.environ["GDAL_HTTP_MAX_RETRY"] = "4"
    os.environ["GDAL_HTTP_RETRY_DELAY"] = "2"


def select_themis_ti_tile(lat_deg: float, lon_deg_east: float) -> tuple[str, str]:
    """Select the USGS 30 deg lat x 60 deg lon THEMIS 100m Quantitative TI tile.

    Tile latitude bands span [-60, -30) -> 60S, [-30, 0) -> 30S,
    [0, 30) -> 00N, [30, 60] -> 30N. Longitude bands span 60 deg East steps
    (000E, 060E, 120E, 180E, 240E, 300E).
    """
    if lat_deg < -60.0 or lat_deg > 60.0:
        raise ValueError(
            f"Latitude {lat_deg:.3f} deg outside THEMIS Quantitative TI 60S-60N coverage."
        )
    lon = lon_deg_east % 360.0
    lon_bin = int(math.floor(lon / 60.0) * 60) % 360
    if lat_deg >= 30.0:
        lat_tag = "30N"
    elif lat_deg >= 0.0:
        lat_tag = "00N"
    elif lat_deg >= -30.0:
        lat_tag = "30S"
    else:
        lat_tag = "60S"
    tile_id = f"{lat_tag}{lon_bin:03d}E"
    url = f"{THEMIS_TI_S3_BASE}THEMIS_TI_Mosaic_Quant_{tile_id}_100mpp.cub"
    return tile_id, url


def presley_christensen_grain_size_mm(ti_tiu: float, pressure_torr: float = 6.0) -> float | None:
    """Estimate effective regolith particle diameter [mm] from Thermal Inertia.

    Uses the Presley & Christensen (1997, JGR 102, 6551-6566) laboratory
    conductivity relation for Martian atmospheric pressure (~6 torr) assuming
    bulk regolith density * heat capacity rho*c_p = 1.0e6 J m^-3 K^-1
    (k = I^2 / (rho*c_p)). Returns None for indurated/bedrock regimes (TI > 450)
    where unconsolidated grain size is no longer physically meaningful.
    """
    if not np.isfinite(ti_tiu) or ti_tiu <= 20.0 or ti_tiu > 450.0:
        return None
    rho_cp = 1.0e6
    k_eff = (ti_tiu ** 2) / rho_cp  # W m^-1 K^-1
    # Presley & Christensen (1997): k = C * P^0.6 * d^(-0.11 * log10(P / K_p))
    # where C = 0.0015, K_p = 8.1e4 torr, P in torr, d in micrometers
    c_const = 0.0015
    k_p = 8.1e4
    exponent = -0.11 * math.log10(pressure_torr / k_p)  # positive (~+0.454 at 6 torr)
    denom = c_const * (pressure_torr ** 0.6)
    ratio = max(k_eff / denom, 1e-6)
    d_um = ratio ** (1.0 / exponent)
    d_mm = float(np.clip(d_um / 1000.0, 0.005, 50.0))
    return round(d_mm, 4)


def classify_ti_geologic_regime(ti_median: float) -> str:
    """Physical Mars surface regime from quantitative THEMIS thermal inertia [tiu]."""
    if ti_median < 150.0:
        return "fine_dust_high_sinkage"
    if ti_median < 220.0:
        return "loose_aeolian_sand_high_slip"
    if ti_median < 320.0:
        return "cohesive_mixed_regolith"
    if ti_median < 420.0:
        return "indurated_regolith_or_fractured_pavement"
    return "exposed_bedrock_or_dense_boulders"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sample_tes_albedo(lat_deg: float, lon_deg_east: float, max_attempts: int = 3) -> float | None:
    """Stream real MGS TES Global Bolometric Albedo (7.41 km/px) via `/vsicurl/`."""
    _configure_gdal_range_read()
    lon_e = lon_deg_east % 360.0
    for attempt in range(1, max_attempts + 1):
        try:
            with rasterio.open(f"/vsicurl/{TES_ALBEDO_URL}") as ds:
                tr = Transformer.from_crs(MARS_LONLAT_PROJ4, ds.crs, always_xy=True)
                # TES mosaic may use [-180, 180] or [0, 360] longitude depending on lon_0
                x, y = tr.transform(lon_e, lat_deg)
                if not (ds.bounds.left <= x <= ds.bounds.right):
                    lon_180 = lon_e - 360.0 if lon_e > 180.0 else lon_e
                    x, y = tr.transform(lon_180, lat_deg)
                row, col = ds.index(x, y)
                r0 = max(0, row - 1)
                c0 = max(0, col - 1)
                w = Window(c0, r0, min(3, ds.width - c0), min(3, ds.height - r0))
                arr = ds.read(1, window=w).astype(np.float32)
                valid = arr[np.isfinite(arr) & (arr > 0.01) & (arr < 0.8)]
                if valid.size > 0:
                    return round(float(np.median(valid)), 4)
                return None
        except Exception:
            gdal.VSICurlClearCache()
            if attempt == max_attempts:
                return None
            time.sleep(1.5 * attempt)
    return None


def extract_themis_ti_for_site(
    site_dir: Path,
    dtm_path: Path | None = None,
    meta_path: Path | None = None,
    context_half_width_m: float = 500.0,
    max_attempts: int = 4,
    tes_albedo_override: float | None = None,
) -> dict[str, Any]:
    """Stream 100 m Quantitative THEMIS TI aligned to a site's 1 m DTM GeoTIFF.

    Writes:
      - `<site_dir>/themis_ti.tif` (Float32 GeoTIFF co-registered 1:1 with `dtm_1m.tif`)
      - `<site_dir>/themis_ti.json` (real stats, grain-size estimate, TES albedo, provenance)
    """
    _configure_gdal_range_read()
    site_dir = Path(site_dir)
    if dtm_path is None:
        dtm_path = site_dir / "dtm_1m.tif"
    if meta_path is None:
        meta_path = site_dir / "site_meta.json" if (site_dir / "site_meta.json").is_file() else site_dir / "meta.json"
    if not dtm_path.is_file():
        raise FileNotFoundError(f"Missing site DTM for THEMIS TI alignment: {dtm_path}")

    meta: dict[str, Any] = {}
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

    with rasterio.open(dtm_path) as dtm_ds:
        dtm_crs = dtm_ds.crs
        dtm_bounds = dtm_ds.bounds
        dtm_transform = dtm_ds.transform
        dtm_h, dtm_w = dtm_ds.height, dtm_ds.width
        dtm_res_m = float(abs(dtm_ds.res[0]))

    cx = 0.5 * (dtm_bounds.left + dtm_bounds.right)
    cy = 0.5 * (dtm_bounds.bottom + dtm_bounds.top)
    to_ll = Transformer.from_crs(dtm_crs, MARS_LONLAT_PROJ4, always_xy=True)
    lon_e, lat_deg = to_ll.transform(cx, cy)
    lon_e = float(lon_e % 360.0)
    lat_deg = float(lat_deg)

    tile_id, tile_url = select_themis_ti_tile(lat_deg, lon_e)

    # Transform site bounds + padding into THEMIS cube CRS
    pad_m = max(context_half_width_m, 400.0)
    native_ctx: np.ndarray | None = None
    aligned_ti: np.ndarray | None = None
    native_res_m: float = 100.0
    themis_crs_proj4: str = ""

    last_err: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            with rasterio.open(f"/vsicurl/{tile_url}") as ti_ds:
                themis_crs_proj4 = ti_ds.crs.to_proj4() if ti_ds.crs else MARS_EQC_PROJ4
                native_res_m = float(abs(ti_ds.res[0]))
                to_ti = Transformer.from_crs(dtm_crs, ti_ds.crs, always_xy=True)

                # Site bounding box in THEMIS CRS
                s_left, s_bottom = to_ti.transform(dtm_bounds.left, dtm_bounds.bottom)
                s_right, s_top = to_ti.transform(dtm_bounds.right, dtm_bounds.top)
                min_x, max_x = min(s_left, s_right), max(s_left, s_right)
                min_y, max_y = min(s_bottom, s_top), max(s_bottom, s_top)

                # 1. Read padded native context window (typically ~11x11 pixels @ 100m = ~1.1 km)
                ctx_win = from_bounds(
                    min_x - pad_m,
                    min_y - pad_m,
                    max_x + pad_m,
                    max_y + pad_m,
                    transform=ti_ds.transform,
                ).round_offsets().round_lengths()
                ctx_win = ctx_win.intersection(Window(0, 0, ti_ds.width, ti_ds.height))
                raw_ctx = ti_ds.read(1, window=ctx_win).astype(np.float32)
                ctx_transform = ti_ds.window_transform(ctx_win)

                # Mask ISIS3 special/nodata pixels strictly
                valid_mask = (
                    np.isfinite(raw_ctx)
                    & (raw_ctx >= TI_MIN_VALID)
                    & (raw_ctx <= TI_MAX_VALID)
                )
                if not np.any(valid_mask):
                    raise RuntimeError(
                        f"No valid THEMIS TI pixels found at ({lat_deg:.4f}, {lon_e:.4f}) in {tile_id}"
                    )
                native_ctx = np.where(valid_mask, raw_ctx, np.nan).astype(np.float32)

                # 2. Reproject/resample padded context cleanly onto exact 1m DTM grid
                # Fill any isolated internal NaN in the 100m buffer ONLY with local valid median
                # so bilinear resampling never bleeds nodata across site boundaries;
                # record exact raw native valid_fraction transparently!
                ctx_for_interp = np.where(
                    np.isfinite(native_ctx), native_ctx, float(np.nanmedian(native_ctx))
                ).astype(np.float32)

                aligned = np.full((dtm_h, dtm_w), TI_NODATA, dtype=np.float32)
                rasterio.warp.reproject(
                    source=ctx_for_interp,
                    destination=aligned,
                    src_transform=ctx_transform,
                    src_crs=ti_ds.crs,
                    dst_transform=dtm_transform,
                    dst_crs=dtm_crs,
                    resampling=Resampling.bilinear,
                    dst_nodata=TI_NODATA,
                )
                aligned_ti = aligned
                break
        except Exception as exc:
            last_err = exc
            gdal.VSICurlClearCache()
            if attempt < max_attempts:
                time.sleep(2.0 * attempt)

    if aligned_ti is None or native_ctx is None:
        raise RuntimeError(
            f"Failed to stream THEMIS TI for {site_dir.name} from {tile_url}: {last_err}"
        )

    # Write pixel-aligned themis_ti.tif (Float32, LZW)
    out_tif = site_dir / "themis_ti.tif"
    profile = {
        "driver": "GTiff",
        "height": dtm_h,
        "width": dtm_w,
        "count": 1,
        "dtype": "float32",
        "crs": dtm_crs,
        "transform": dtm_transform,
        "nodata": TI_NODATA,
        "compress": "lzw",
        "tiled": False,
    }
    with rasterio.open(out_tif, "w", **profile) as dst:
        dst.write(aligned_ti, 1)
        dst.update_tags(
            THEMIS_TI_TILE=tile_id,
            THEMIS_TI_URL=tile_url,
            THEMIS_TI_UNITS="J m^-2 K^-1 s^-1/2",
            THEMIS_TI_NATIVE_RES_M=f"{native_res_m:.1f}",
            THEMIS_TI_DOI=THEMIS_TI_DOI,
        )

    valid_site = aligned_ti[
        np.isfinite(aligned_ti) & (aligned_ti >= TI_MIN_VALID) & (aligned_ti <= TI_MAX_VALID)
    ]
    valid_ctx = native_ctx[np.isfinite(native_ctx)]

    site_mean = float(np.mean(valid_site))
    site_med = float(np.median(valid_site))
    site_std = float(np.std(valid_site))
    site_min = float(np.min(valid_site))
    site_max = float(np.max(valid_site))
    site_p10 = float(np.percentile(valid_site, 10))
    site_p90 = float(np.percentile(valid_site, 90))

    tes_albedo = (
        tes_albedo_override
        if tes_albedo_override is not None
        else sample_tes_albedo(lat_deg, lon_e)
    )

    site_id = meta.get("site_id") or meta.get("site_spec", {}).get("site_id") or site_dir.name
    report: dict[str, Any] = {
        "schema_version": "2.0.0",
        "generated_utc": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat(),
        "site_dir": site_dir.name,
        "site_id": site_id,
        "center_lat_deg": round(lat_deg, 6),
        "center_lon_deg_east": round(lon_e, 6),
        "ti_units": "J m^-2 K^-1 s^-1/2 (tiu)",
        "themis_tile_id": tile_id,
        "native_resolution_m": round(native_res_m, 2),
        "aligned_resolution_m": round(dtm_res_m, 3),
        "aligned_shape_hw": [dtm_h, dtm_w],
        "site_valid_fraction": round(float(valid_site.size / aligned_ti.size), 4),
        "native_context_valid_fraction": round(float(valid_ctx.size / native_ctx.size), 4),
        "native_context_pixels_valid": int(valid_ctx.size),
        "ti_mean": round(site_mean, 2),
        "ti_median": round(site_med, 2),
        "ti_std": round(site_std, 2),
        "ti_min": round(site_min, 2),
        "ti_max": round(site_max, 2),
        "ti_p10": round(site_p10, 2),
        "ti_p90": round(site_p90, 2),
        "context_1km_ti_mean": round(float(np.mean(valid_ctx)), 2),
        "context_1km_ti_median": round(float(np.median(valid_ctx)), 2),
        "context_1km_ti_std": round(float(np.std(valid_ctx)), 2),
        "context_1km_ti_min": round(float(np.min(valid_ctx)), 2),
        "context_1km_ti_max": round(float(np.max(valid_ctx)), 2),
        "effective_grain_size_mm": presley_christensen_grain_size_mm(site_med),
        "ti_geologic_regime": classify_ti_geologic_regime(site_med),
        "tes_bolometric_albedo": tes_albedo,
        "themis_ti_tif": out_tif.name,
        "themis_ti_tif_bytes": out_tif.stat().st_size,
        "themis_ti_tif_sha256": _sha256_file(out_tif),
        "provenance": {
            "themis_ti_dataset": "USGS/ASU Mars Odyssey THEMIS Quantitative Global Thermal Inertia Mosaic (32-bit, 100 m/px)",
            "themis_ti_url": tile_url,
            "themis_ti_catalog_url": THEMIS_TI_ASTROPEDIA_URL,
            "themis_ti_doi": THEMIS_TI_DOI,
            "themis_ti_crs_proj4": themis_crs_proj4,
            "tes_albedo_dataset": "USGS MGS TES Global Bolometric Albedo Mosaic (7,410 m/px)",
            "tes_albedo_url": TES_ALBEDO_URL,
            "tes_albedo_doi": TES_ALBEDO_DOI,
            "license": "Public Domain (USGS Astrogeology / NASA PDS / ASU)",
        },
    }

    out_json = site_dir / "themis_ti.json"
    out_json.write_bytes((json.dumps(report, indent=2) + "\n").encode("utf-8"))
    return report


def batch_extract_themis_ti(
    sites_root: Path,
    site_glob: str = "seg_*",
    skip_existing: bool = False,
) -> list[dict[str, Any]]:
    """Extract real 100 m Quantitative THEMIS TI for every site matching `site_glob`."""
    sites_root = Path(sites_root)
    site_dirs = sorted(p for p in sites_root.glob(site_glob) if p.is_dir() and (p / "dtm_1m.tif").is_file())
    if not site_dirs:
        raise FileNotFoundError(f"No site directories with dtm_1m.tif found in {sites_root}/{site_glob}")

    # Sample TES albedo once per crater/region cache by rounded (lat, lon) 0.1 deg bin
    # (TES pixel is 7.41 km ~ 0.125 deg) to avoid redundant remote reads across adjacent sites.
    tes_cache: dict[tuple[float, float], float | None] = {}
    results: list[dict[str, Any]] = []
    for sd in site_dirs:
        if skip_existing and (sd / "themis_ti.json").is_file() and (sd / "themis_ti.tif").is_file():
            results.append(json.loads((sd / "themis_ti.json").read_text(encoding="utf-8")))
            continue
        with rasterio.open(sd / "dtm_1m.tif") as ds:
            cx = 0.5 * (ds.bounds.left + ds.bounds.right)
            cy = 0.5 * (ds.bounds.bottom + ds.bounds.top)
            lon_e, lat_d = Transformer.from_crs(ds.crs, MARS_LONLAT_PROJ4, always_xy=True).transform(cx, cy)
            key = (round(float(lat_d), 1), round(float(lon_e % 360.0), 1))
        if key not in tes_cache:
            tes_cache[key] = sample_tes_albedo(key[0], key[1])
        rep = extract_themis_ti_for_site(sd, tes_albedo_override=tes_cache[key])
        results.append(rep)
    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Stream real 100m Quantitative THEMIS TI for Mars sites.")
    parser.add_argument("--sites-root", type=Path, required=True)
    parser.add_argument("--glob", type=str, default="seg_*")
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    out = batch_extract_themis_ti(args.sites_root, site_glob=args.glob, skip_existing=args.skip_existing)
    for r in out:
        print(
            f"[{r['site_dir']}] tile={r['themis_tile_id']} TI={r['ti_mean']:.1f} "
            f"(med={r['ti_median']:.1f}, rng=[{r['ti_min']:.1f},{r['ti_max']:.1f}]) "
            f"d_eff={r['effective_grain_size_mm']}mm albedo={r['tes_bolometric_albedo']} "
            f"regime={r['ti_geologic_regime']}"
        )
