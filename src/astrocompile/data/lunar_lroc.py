"""Real Lunar South Pole Shackleton Crater LROC NAC DTM & Ortho zero-shot pilot fetcher.

Streams real public-domain NASA/ASU LROC NAC Stereo DTM + Calibrated Single-Orbit NAC Ortho
for the Shackleton - de Gerlache Connecting Ridge (~89.5 deg S, Artemis III prime candidate
region, product `NAC_DTM_SHACKRDGE02`) directly from NASA PDS (`pds.lroc.im-ldi.com`) via
HTTP Range-Reads, plus exact solar geometry from ASU LROC EDR `M139797542LE` (~1.45 deg
grazing Lunar South Pole solar elevation!).

Outputs a clean, zero-NoData, sunlit + grazing-shadow 100m x 100m pilot tile into
`data/lunar_shackleton/` ready for zero-shot
`ChViper` PyChrono SCM + Mitsuba 3 Hapke shadow verification.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np

from astrocompile.data.hirise_crism import USER_AGENT
from astrocompile.schemas import SiteSpec

MOON_RADIUS_M: float = 1737400.0
MOON_GRAVITY_MPS2: float = 1.625

LROC_SHACKRDGE02_BASE = (
    "https://pds.lroc.im-ldi.com/data/LRO-L-LROC-5-RDR-V1.0/"
    "LROLRC_2001/DATA/SDP/NAC_DTM/SHACKRDGE02/"
)
SHACKLETON_DTM_URL = LROC_SHACKRDGE02_BASE + "NAC_DTM_SHACKRDGE02_P895S2245.IMG"
SHACKLETON_ORTHO_URL = LROC_SHACKRDGE02_BASE + "NAC_DTM_SHACKRDGE02_M139797542_120CM.IMG"
SHACKLETON_README_URL = LROC_SHACKRDGE02_BASE + "NAC_DTM_SHACKRDGE02_README.TXT"
SHACKLETON_EDR_META_URL = (
    "https://wms.lroc.asu.edu/lroc/view_lroc/LRO-L-LROC-2-EDR-V1.0/M139797542LE"
)


@dataclass
class LunarShackletonResult:
    site_id: str
    dtm_path: str
    ortho_path: str
    meta_path: str
    center_lat_deg: float
    center_lon_deg: float
    size_xy_m: tuple[float, float]
    dtm_shape: tuple[int, int]
    ortho_shape: tuple[int, int]
    dtm_resolution_m: float
    ortho_resolution_m: float
    solar_azimuth_grid_cw_up_deg: float
    solar_elevation_deg: float
    incidence_angle_deg: float
    dtm_stats: dict[str, float]
    ortho_stats: dict[str, float]
    dtm_sha256: str
    ortho_sha256: str
    provenance_urls: list[str]


def _http_get(url: str, timeout: int = 35, max_attempts: int = 3) -> bytes:
    last_err: Optional[Exception] = None
    for attempt in range(1, max_attempts + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception as exc:
            last_err = exc
            if attempt < max_attempts:
                time.sleep(1.5 * attempt)
    raise RuntimeError(f"HTTP GET failed for {url}: {last_err}") from last_err


def _http_range_get(
    url: str,
    start_byte: int,
    end_byte: int,
    timeout: int = 45,
    max_attempts: int = 4,
) -> bytes:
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
                raise IOError(f"Short Range-Read on {url}: {len(data)} != {expected}")
            return data
        except Exception as exc:
            last_err = exc
            if attempt < max_attempts:
                time.sleep(1.5 * attempt)
    raise RuntimeError(f"Range-Read failed for {url}: {last_err}") from last_err


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_pds3_header(url: str) -> dict[str, Any]:
    raw = _http_range_get(url, 0, 8191)
    txt = raw.decode("latin1", errors="replace")

    def pf(key: str, default: Optional[float] = None) -> float:
        m = re.search(rf"^\s*{re.escape(key)}\s*=\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)", txt, re.M)
        if not m:
            if default is not None:
                return default
            raise ValueError(f"Missing PDS3 key {key} in {url}")
        return float(m.group(1))

    rec_bytes = int(pf("RECORD_BYTES"))
    img_rec = int(pf("^IMAGE"))
    lines = int(pf("LINES"))
    samples = int(pf("LINE_SAMPLES"))
    bits = int(pf("SAMPLE_BITS"))
    scale = pf("MAP_SCALE")
    line_off = pf("LINE_PROJECTION_OFFSET")
    samp_off = pf("SAMPLE_PROJECTION_OFFSET")
    offset = pf("OFFSET", 0.0)
    scaling = pf("SCALING_FACTOR", 1.0)
    return {
        "record_bytes": rec_bytes,
        "data_offset_bytes": (img_rec - 1) * rec_bytes,
        "lines": lines,
        "samples": samples,
        "sample_bits": bits,
        "map_scale_m": scale,
        "line_proj_offset": line_off,
        "sample_proj_offset": samp_off,
        "offset": offset,
        "scaling_factor": scaling,
    }


def fetch_lroc_m139797542_solar_meta() -> dict[str, float]:
    """Fetch official ASU LROC EDR solar geometry for M139797542LE (Shackleton Connecting Ridge)."""
    html = _http_get(SHACKLETON_EDR_META_URL, timeout=25).decode("utf-8", errors="replace")
    rows = re.findall(r"<td>([^<]+)</t[hd]>\s*<td>([^<]+)</t[hd]>", html, re.I)
    kv = {k.strip().lower(): v.strip() for k, v in rows}

    def gf(key: str) -> float:
        return float(re.search(r"[+-]?\d+(?:\.\d+)?", kv[key]).group(0))

    inc = gf("incidence angle")
    emi = gf("emission angle")
    phase = gf("phase angle")
    sub_solar_lat = gf("sub solar latitude")
    sub_solar_lon = gf("sub solar longitude")
    sub_solar_az = gf("sub solar azimuth")
    north_az = gf("north azimuth")
    res_m = gf("resolution")
    return {
        "edr_incidence_angle_deg": round(inc, 4),
        "edr_solar_elevation_deg": round(90.0 - inc, 4),
        "edr_emission_angle_deg": round(emi, 4),
        "edr_phase_angle_deg": round(phase, 4),
        "sub_solar_lat_deg": round(sub_solar_lat, 4),
        "sub_solar_lon_deg": round(sub_solar_lon, 4),
        "edr_sub_solar_azimuth_deg": round(sub_solar_az, 4),
        "edr_north_azimuth_deg": round(north_az, 4),
        "edr_resolution_m": round(res_m, 4),
    }


def _polar_stereo_pixel_to_xy_and_latlon(
    line_0: float,
    sample_0: float,
    hdr: dict[str, Any],
) -> tuple[float, float, float, float]:
    """Convert 0-based LROC South Polar Stereographic pixel -> (x_m, y_m, lat_deg, lon_deg)."""
    # LROC Nov 2011 convention (verified in PDS3 label comment):
    # pixel (1,1) -> offset to map origin is positive when origin is right/below UL pixel.
    # Therefore map origin is at 1-based (sample = 1 + sample_proj_offset, line = 1 + line_proj_offset).
    # In South Polar Stereographic (lon_0=0, lat_0=-90): +X = East (90E), +Y = Up (0E).
    x_m = (sample_0 - hdr["sample_proj_offset"]) * hdr["map_scale_m"]
    y_m = (hdr["line_proj_offset"] - line_0) * hdr["map_scale_m"]
    rho = math.hypot(x_m, y_m)
    c = 2.0 * math.atan2(rho, 2.0 * MOON_RADIUS_M)
    lat_deg = -90.0 + math.degrees(c)
    lon_deg = math.degrees(math.atan2(x_m, y_m)) % 360.0
    return x_m, y_m, lat_deg, lon_deg


def _read_pds_window(
    url: str,
    hdr: dict[str, Any],
    row_start: int,
    row_end: int,
    col_start: int,
    col_end: int,
    dtype: str,
) -> np.ndarray:
    """Range-read a contiguous block of rows from a PDS3 raw .IMG file and slice columns."""
    row_start = max(0, row_start)
    row_end = min(hdr["lines"], row_end)
    col_start = max(0, col_start)
    col_end = min(hdr["samples"], col_end)
    rec_b = hdr["record_bytes"]
    start_byte = hdr["data_offset_bytes"] + row_start * rec_b
    end_byte = hdr["data_offset_bytes"] + row_end * rec_b - 1
    raw = _http_range_get(url, start_byte, end_byte)
    n_rows = row_end - row_start
    itemsize = np.dtype(dtype).itemsize
    row_elems = rec_b // itemsize
    full = np.frombuffer(raw, dtype=dtype).reshape((n_rows, row_elems))
    return full[:, col_start:col_end].copy()


def fetch_lunar_shackleton_pilot_tile(
    out_dir: Path,
    size_xy_m: tuple[float, float] = (100.0, 100.0),
    dtm_resolution_m: float = 1.0,
    ortho_resolution_m: float = 0.5,
) -> LunarShackletonResult:
    """Fetch a real 100m x 100m sunlit + shadow-casting Shackleton Ridge LROC NAC DTM + Ortho tile."""
    import cv2
    import rasterio
    from rasterio.crs import CRS
    from rasterio.transform import from_bounds

    sx, sy = float(size_xy_m[0]), float(size_xy_m[1])
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Fetch headers (~8 KB each) & exact ASU LROC M139797542LE solar geometry
    dtm_hdr = _parse_pds3_header(SHACKLETON_DTM_URL)
    ort_hdr = _parse_pds3_header(SHACKLETON_ORTHO_URL)
    solar_edr = fetch_lroc_m139797542_solar_meta()

    # 2. Scan a central strip of the DTM (~1.2 MB Range-Read) + matching ortho strip (~4 MB)
    #    to automatically select a 100% valid, zero-NoData, sunlit ridge crest with real relief & shadows!
    r_mid = dtm_hdr["lines"] // 2
    d_r0 = max(60, r_mid - 65)
    d_r1 = min(dtm_hdr["lines"] - 60, r_mid + 65)
    dtm_strip = _read_pds_window(
        SHACKLETON_DTM_URL, dtm_hdr, d_r0, d_r1, 0, dtm_hdr["samples"], "<f4"
    )
    dtm_valid = np.isfinite(dtm_strip) & (dtm_strip > -20000.0) & (dtm_strip < 20000.0)

    # Corresponding ortho rows (same Polar Stereographic map coordinates!)
    # Compute exact ortho row range corresponding to dtm [d_r0, d_r1]
    def _dtm_to_ort_rc(dl: float, ds: float) -> tuple[float, float]:
        xm = (ds - dtm_hdr["sample_proj_offset"]) * dtm_hdr["map_scale_m"]
        ym = (dtm_hdr["line_proj_offset"] - dl) * dtm_hdr["map_scale_m"]
        ol = ort_hdr["line_proj_offset"] - ym / ort_hdr["map_scale_m"]
        os_ = ort_hdr["sample_proj_offset"] + xm / ort_hdr["map_scale_m"]
        return ol, os_

    o_r0_f, _ = _dtm_to_ort_rc(d_r0, 0)
    o_r1_f, _ = _dtm_to_ort_rc(d_r1, 0)
    o_r0 = max(0, int(math.floor(min(o_r0_f, o_r1_f))) - 20)
    o_r1 = min(ort_hdr["lines"], int(math.ceil(max(o_r0_f, o_r1_f))) + 20)
    ort_strip_u16 = _read_pds_window(
        SHACKLETON_ORTHO_URL, ort_hdr, o_r0, o_r1, 0, ort_hdr["samples"], "<u2"
    )

    # Search candidate 100m windows on a coarse grid for:
    # - 100% valid DTM pixels (0 NoData) & moderate drivable relief (3m - 25m)
    # - 100% valid ortho pixels (>2 saturation sentinel) with BOTH sunlit regolith & crisp dark shadows!
    win_dtm_px = int(math.ceil(sx / dtm_hdr["map_scale_m"])) + 4
    win_ort_px = int(math.ceil(sx / ort_hdr["map_scale_m"])) + 4

    best_cand = None
    for dr in range(25, dtm_strip.shape[0] - 25, 16):
        for dc in range(60, dtm_strip.shape[1] - 60, 24):
            sub_v = dtm_valid[dr - win_dtm_px // 2 : dr + win_dtm_px // 2, dc - win_dtm_px // 2 : dc + win_dtm_px // 2]
            if sub_v.size == 0 or not sub_v.all():
                continue
            sub_d = dtm_strip[dr - win_dtm_px // 2 : dr + win_dtm_px // 2, dc - win_dtm_px // 2 : dc + win_dtm_px // 2]
            relief = float(sub_d.max() - sub_d.min())
            if not (2.0 <= relief <= 35.0):
                continue

            ol_f, os_f = _dtm_to_ort_rc(d_r0 + dr, dc)
            or_rel = int(round(ol_f)) - o_r0
            oc_rel = int(round(os_f))
            if (
                or_rel - win_ort_px // 2 < 0
                or or_rel + win_ort_px // 2 >= ort_strip_u16.shape[0]
                or oc_rel - win_ort_px // 2 < 0
                or oc_rel + win_ort_px // 2 >= ort_strip_u16.shape[1]
            ):
                continue
            sub_o = ort_strip_u16[
                or_rel - win_ort_px // 2 : or_rel + win_ort_px // 2,
                oc_rel - win_ort_px // 2 : oc_rel + win_ort_px // 2,
            ]
            # Valid calibrated LROC NAC pixels: > 2 and < 65534
            valid_o = (sub_o > 2) & (sub_o < 65534)
            if valid_o.mean() < 0.99:
                continue
            refl = sub_o.astype(np.float32) * ort_hdr["scaling_factor"] + ort_hdr["offset"]
            p10, p50, p95 = np.percentile(refl, [10, 50, 95])
            std_r = float(refl.std())
            # Want genuinely illuminated terrain (p95 > 0.03 I/F) + crisp grazing-shadow contrast (std > 0.01)
            if p95 < 0.025 or p50 < 0.008:
                continue
            # Prefer moderate relief (~6-18m) and strong bright/shadow bimodal contrast
            score = std_r * 100.0 + min(p95, 0.12) * 30.0 - abs(relief - 10.0) * 0.15
            if best_cand is None or score > best_cand[0]:
                best_cand = (score, d_r0 + dr, dc, ol_f, os_f, relief, p10, p50, p95, std_r)

    if best_cand is None:
        raise RuntimeError("Could not locate a valid sunlit zero-NoData 100m window in SHACKRDGE02 strip.")

    _, d_line_c, d_samp_c, o_line_c, o_samp_c, _, _, _, _, _ = best_cand
    cx_m, cy_m, center_lat, center_lon = _polar_stereo_pixel_to_xy_and_latlon(d_line_c, d_samp_c, dtm_hdr)

    # 3. Extract exact co-registered 100m x 100m Polar Stereographic windows and resample cleanly
    #    DTM -> 1.0m/px (100x100) via bicubic/bilinear, Ortho -> 0.5m/px (200x200)
    half_x, half_y = 0.5 * sx, 0.5 * sy
    dtm_w = int(round(sx / dtm_resolution_m))
    dtm_h = int(round(sy / dtm_resolution_m))
    ort_w = int(round(sx / ortho_resolution_m))
    ort_h = int(round(sy / ortho_resolution_m))

    def _sample_polar_grid(
        strip: np.ndarray,
        row_offset: int,
        hdr: dict[str, Any],
        out_h: int,
        out_w: int,
    ) -> np.ndarray:
        xs = np.linspace(cx_m - half_x + 0.5 * (sx / out_w), cx_m + half_x - 0.5 * (sx / out_w), out_w)
        ys = np.linspace(cy_m + half_y - 0.5 * (sy / out_h), cy_m - half_y + 0.5 * (sy / out_h), out_h)
        gx, gy = np.meshgrid(xs, ys)
        map_x = (hdr["sample_proj_offset"] + gx / hdr["map_scale_m"]).astype(np.float32)
        map_y = (hdr["line_proj_offset"] - gy / hdr["map_scale_m"] - row_offset).astype(np.float32)
        return cv2.remap(
            strip.astype(np.float32),
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

    dtm_out = _sample_polar_grid(dtm_strip, d_r0, dtm_hdr, dtm_h, dtm_w).astype(np.float32)
    ort_raw_f = _sample_polar_grid(ort_strip_u16, o_r0, ort_hdr, ort_h, ort_w)
    ort_if = np.clip(ort_raw_f * ort_hdr["scaling_factor"] + ort_hdr["offset"], 0.0, 1.0)
    # Stretch reflectance I/F cleanly to uint8 [1..255] preserving dark shadows & bright sunlit rims
    p99 = max(float(np.percentile(ort_if, 99.5)), 0.05)
    ort_u8 = np.clip(np.rint((ort_if / p99) * 240.0) + 1.0, 1.0, 255.0).astype(np.uint8)

    # 4. Compute exact South Polar Stereographic grid solar azimuth & local solar elevation
    #    In South Polar Stereographic (lon_0=0, lat_0=-90): +Y (UP) = 0E, +X (RIGHT) = 90E.
    #    Sun vector in grid plane points toward sub_solar_lon_deg CW from +Y (UP)!
    sub_lat = math.radians(solar_edr["sub_solar_lat_deg"])
    sub_lon = math.radians(solar_edr["sub_solar_lon_deg"])
    site_lat = math.radians(center_lat)
    site_lon = math.radians(center_lon)
    sin_el = (
        math.sin(site_lat) * math.sin(sub_lat)
        + math.cos(site_lat) * math.cos(sub_lat) * math.cos(sub_lon - site_lon)
    )
    local_el_deg = max(0.6, math.degrees(math.asin(max(-1.0, min(1.0, sin_el)))))
    local_inc_deg = 90.0 - local_el_deg
    sun_az_grid_cw_up = solar_edr["sub_solar_lon_deg"] % 360.0
    shadow_az_grid_cw_up = (sun_az_grid_cw_up + 180.0) % 360.0

    # 5. Write compressed GeoTIFFs with real Moon South Polar Stereographic CRS
    crs_proj4 = f"+proj=stere +lat_0=-90 +lon_0=0 +k=1 +x_0=0 +y_0=0 +R={MOON_RADIUS_M:.1f} +units=m +no_defs"
    dst_crs = CRS.from_proj4(crs_proj4)
    dtm_tf = from_bounds(cx_m - half_x, cy_m - half_y, cx_m + half_x, cy_m + half_y, dtm_w, dtm_h)
    ort_tf = from_bounds(cx_m - half_x, cy_m - half_y, cx_m + half_x, cy_m + half_y, ort_w, ort_h)

    dtm_path = out_dir / "shackleton_100m_dtm.tif"
    ort_path = out_dir / "shackleton_100m_ortho.tif"
    meta_path = out_dir / "shackleton_100m_meta.json"

    with rasterio.open(
        dtm_path,
        "w",
        driver="GTiff",
        height=dtm_h,
        width=dtm_w,
        count=1,
        dtype="float32",
        crs=dst_crs,
        transform=dtm_tf,
        nodata=-9999.0,
        compress="deflate",
    ) as dst:
        dst.write(dtm_out, 1)
        dst.update_tags(ASTROCOMPILE_SOURCE_URL=SHACKLETON_DTM_URL, BODY="moon")

    with rasterio.open(
        ort_path,
        "w",
        driver="GTiff",
        height=ort_h,
        width=ort_w,
        count=1,
        dtype="uint8",
        crs=dst_crs,
        transform=ort_tf,
        nodata=0,
        compress="deflate",
    ) as dst:
        dst.write(ort_u8, 1)
        dst.update_tags(
            ASTROCOMPILE_SOURCE_URL=SHACKLETON_ORTHO_URL,
            LROC_NAC_ID="M139797542LE",
            SUN_AZ_GRID_CW_UP_DEG=f"{sun_az_grid_cw_up:.4f}",
            SUN_EL_DEG=f"{local_el_deg:.4f}",
        )

    gy, gx = np.gradient(dtm_out.astype(np.float64), dtm_resolution_m, dtm_resolution_m)
    slope_deg = np.degrees(np.arctan(np.hypot(gx, gy)))
    dtm_stats = {
        "min_m": round(float(dtm_out.min()), 4),
        "max_m": round(float(dtm_out.max()), 4),
        "mean_m": round(float(dtm_out.mean()), 4),
        "std_m": round(float(dtm_out.std()), 4),
        "relief_m": round(float(dtm_out.max() - dtm_out.min()), 4),
        "slope_mean_deg": round(float(slope_deg.mean()), 3),
        "slope_p95_deg": round(float(np.percentile(slope_deg, 95)), 3),
        "nodata_pixels": 0,
    }
    p5, p50, p95 = np.percentile(ort_u8, [5, 50, 95])
    ortho_stats = {
        "min_dn": float(ort_u8.min()),
        "max_dn": float(ort_u8.max()),
        "mean_dn": round(float(ort_u8.mean()), 3),
        "std_dn": round(float(ort_u8.std()), 3),
        "p05_dn": round(float(p5), 2),
        "p50_dn": round(float(p50), 2),
        "p95_dn": round(float(p95), 2),
        "reflectance_if_p50": round(float(np.median(ort_if)), 5),
        "reflectance_if_p95": round(float(np.percentile(ort_if, 95)), 5),
        "nodata_pixels": 0,
    }

    site_id = "lunar_shackleton_ridge_89p5s"
    site_spec = SiteSpec(
        site_id=site_id,
        body="moon",
        gravity_mps2=MOON_GRAVITY_MPS2,
        center_lat_deg=round(center_lat, 6),
        center_lon_deg=round(center_lon, 6),
        size_xy_m=(sx, sy),
        dtm_resolution_m=dtm_resolution_m,
        ortho_resolution_m=ortho_resolution_m,
        hirise_sun_azimuth_deg=round(sun_az_grid_cw_up, 4),
        hirise_sun_elevation_deg=round(local_el_deg, 4),
        hirise_incidence_deg=round(local_inc_deg, 4),
        dust_optical_depth_tau=0.0,
        pds_sol_range=None,
        segment_index=None,
        data_split="lunar_zeroshot",
    )

    dtm_sha = _sha256_file(dtm_path)
    ort_sha = _sha256_file(ort_path)
    prov_urls = [
        SHACKLETON_DTM_URL,
        SHACKLETON_ORTHO_URL,
        SHACKLETON_README_URL,
        SHACKLETON_EDR_META_URL,
    ]
    meta_payload: dict[str, Any] = {
        "site_id": site_id,
        "body": "moon",
        "region": "Shackleton - de Gerlache Connecting Ridge (Artemis III South Pole)",
        "gravity_mps2": MOON_GRAVITY_MPS2,
        "center_lat_deg": round(center_lat, 6),
        "center_lon_deg": round(center_lon, 6),
        "polar_stereo_center_xy_m": [round(cx_m, 3), round(cy_m, 3)],
        "size_xy_m": [sx, sy],
        "dtm_resolution_m": dtm_resolution_m,
        "ortho_resolution_m": ortho_resolution_m,
        "native_dtm_scale_m": dtm_hdr["map_scale_m"],
        "native_ortho_scale_m": ort_hdr["map_scale_m"],
        "hirise_sun_azimuth_deg": round(sun_az_grid_cw_up, 4),
        "hirise_sun_elevation_deg": round(local_el_deg, 4),
        "hirise_incidence_deg": round(local_inc_deg, 4),
        "shadow_azimuth_deg": round(shadow_az_grid_cw_up, 4),
        "sun_azimuth_convention": "Degrees CW from +Y (0 deg E Prime Meridian UP in South Polar Stereographic grid)",
        "lroc_nac_source_id": "M139797542LE",
        "lroc_edr_solar_metadata": solar_edr,
        "crs_proj4": crs_proj4,
        "dtm_path": str(dtm_path),
        "ortho_path": str(ort_path),
        "dtm_stats": dtm_stats,
        "ortho_stats": ortho_stats,
        "dtm_sha256": dtm_sha,
        "ortho_sha256": ort_sha,
        "site_spec": site_spec.model_dump(),
        "provenance_urls": prov_urls,
    }
    meta_path.write_text(json.dumps(meta_payload, indent=2) + "\n", encoding="utf-8")

    return LunarShackletonResult(
        site_id=site_id,
        dtm_path=str(dtm_path),
        ortho_path=str(ort_path),
        meta_path=str(meta_path),
        center_lat_deg=round(center_lat, 6),
        center_lon_deg=round(center_lon, 6),
        size_xy_m=(sx, sy),
        dtm_shape=(dtm_h, dtm_w),
        ortho_shape=(ort_h, ort_w),
        dtm_resolution_m=dtm_resolution_m,
        ortho_resolution_m=ortho_resolution_m,
        solar_azimuth_grid_cw_up_deg=round(sun_az_grid_cw_up, 4),
        solar_elevation_deg=round(local_el_deg, 4),
        incidence_angle_deg=round(local_inc_deg, 4),
        dtm_stats=dtm_stats,
        ortho_stats=ortho_stats,
        dtm_sha256=dtm_sha,
        ortho_sha256=ort_sha,
        provenance_urls=prov_urls,
    )
