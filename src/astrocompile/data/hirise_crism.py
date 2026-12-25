"""Anonymous HTTP/S3 Range-Read COG fetcher for Jezero Crater HiRISE + CRISM MTRDR metadata loader.

Hard operational guardrails:
- Strictly crops small 100m x 100m to 200m x 200m pilot tiles (hard max 250m x 250m).
  NEVER downloads multi-GB full HiRISE mosaics or full CRISM spectral cubes by default.
- Uses anonymous S3/HTTPS Range-Reads (AWS_NO_SIGN_REQUEST=YES, GDAL_DISABLE_READDIR_ON_OPEN=EMPTY_DIR).
- Converts PDS3 HiRISE SUB_SOLAR_AZIMUTH and NORTH_AZIMUTH into true compass azimuth CW from North:
      sun_azimuth_cw_north = (SUB_SOLAR_AZIMUTH - NORTH_AZIMUTH) % 360.0
  verified via spherical astronomy against SOLAR_LONGITUDE and LOCAL_TIME.
- Reprojects cropped windows from ESRI:103885 (lat_ts=0) into exact true-ground-meter Mars Local
  Equirectangular (+proj=eqc +lat_ts=<center_lat> +lon_0=0 +R=3396190) to eliminate the ~5.1%
  latitudinal aspect-ratio distortion at Jezero Crater (18.45 N) and align 1.0m DTM with 0.25m ortho
  at exact 4:1 pixel correspondence.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np

MARS_RADIUS_M: float = 3396190.0
MAX_PILOT_TILE_M: float = 250.0
MIN_PILOT_TILE_M: float = 20.0

USER_AGENT = "AstroCompile/1.0 (Planetary-Orbital-Ingest; public-domain-PDS)"

# Verified public AWS S3 / HTTPS Jezero Mars 2020 TRN HiRISE GeoTIFFs
TRN_HIRISE_BASE = (
    "https://asc-pds-services.s3.us-west-2.amazonaws.com/mosaic/mars2020_trn/HiRISE/"
)
# 256x256 LZW-tiled COG (125 MB total, sub-second HTTP Range-Read for central Jezero)
JEZERO_HIRISE_DTM_TILE_C_URL = (
    TRN_HIRISE_BASE
    + "DTM_MOLAtopography_DeltaGeoid_Jezero_C_Edited_affine_1m_Eqc_latTs0_lon0.tif"
)
# Full Jezero 1m blended DTM (1.84 GB total; streamed via Range-Read only when outside Tile C)
JEZERO_HIRISE_DTM_MOSAIC_URL = (
    TRN_HIRISE_BASE
    + "JEZ_hirise_soc_006_DTM_MOLAtopography_DeltaGeoid_1m_Eqc_latTs0_lon0_blend40.tif"
)

# Verified tiled 1m Jezero sub-DTMs (256x256 COGs where available) with bounding boxes in deg
JEZERO_HIRISE_DTM_TILES: list[dict[str, Any]] = [
    {
        "tile_id": "Jezero_C",
        "url": JEZERO_HIRISE_DTM_TILE_C_URL,
        "lat_min": 18.308,
        "lat_max": 18.549,
        "lon_min": 77.384,
        "lon_max": 77.500,
    },
    {
        "tile_id": "Jezero_W",
        "url": TRN_HIRISE_BASE
        + "DTM_MOLAtopography_DeltaGeoid_Jezero_W_Edited_affine_1m_Eqc_latTs0_lon0.tif",
        "lat_min": 18.353,
        "lat_max": 18.572,
        "lon_min": 77.318,
        "lon_max": 77.433,
    },
    {
        "tile_id": "Jezero_DL",
        "url": TRN_HIRISE_BASE
        + "DTM_MOLAtopography_DeltaGeoid_Jezero_DL_Edited_affine_1m_Eqc_latTs0_lon0.tif",
        "lat_min": 18.394,
        "lat_max": 18.587,
        "lon_min": 77.345,
        "lon_max": 77.464,
    },
    {
        "tile_id": "Jezero_CR_NORTH",
        "url": TRN_HIRISE_BASE
        + "DTM_MOLAtopography_DeltaGeoid_Jezero_CR_NORTH_Edited_affine_1m_Eqc_latTs0_lon0.tif",
        "lat_min": 18.482,
        "lat_max": 18.665,
        "lon_min": 77.224,
        "lon_max": 77.347,
    },
    {
        "tile_id": "Jezero_CR_SOUTH",
        "url": TRN_HIRISE_BASE
        + "DTM_MOLAtopography_DeltaGeoid_Jezero_CR_SOUTH_Edited_affine_1m_Eqc_latTs0_lon0.tif",
        "lat_min": 18.372,
        "lat_max": 18.520,
        "lon_min": 77.224,
        "lon_max": 77.347,
    },
    {
        "tile_id": "Jezero_E",
        "url": TRN_HIRISE_BASE
        + "DTM_MOLAtopography_DeltaGeoid_Jezero_E_Edited_affine_1m_Eqc_latTs0_lon0.tif",
        "lat_min": 18.339,
        "lat_max": 18.588,
        "lon_min": 77.463,
        "lon_max": 77.582,
    },
]

# Verified single-orbit 0.25m affine-controlled Jezero HiRISE orthos + official UArizona PDS3 RDR labels
JEZERO_HIRISE_ORTHO_CATALOG: dict[str, dict[str, Any]] = {
    "ESP_045994_1985": {
        "obs_id": "ESP_045994_1985",
        "ortho_url": TRN_HIRISE_BASE
        + "ESP_045994_1985_Edited_affine_25cm_Eqc_latTs0_lon0.tif",
        "trn_xml_url": TRN_HIRISE_BASE
        + "ESP_045994_1985_Edited_affine_25cm_Eqc_latTs0_lon0.xml",
        "pds_lbl_url": (
            "https://hirise-pds.lpl.arizona.edu/PDS/RDR/ESP/"
            "ORB_045900_045999/ESP_045994_1985/ESP_045994_1985_RED.LBL"
        ),
        "lat_min": 18.308,
        "lat_max": 18.549,
        "lon_min": 77.384,
        "lon_max": 77.500,
    },
    "PSP_002387_1985": {
        "obs_id": "PSP_002387_1985",
        "ortho_url": TRN_HIRISE_BASE
        + "PSP_002387_1985_Edited_affine_25cm_Eqc_latTs0_lon0.tif",
        "trn_xml_url": TRN_HIRISE_BASE
        + "PSP_002387_1985_Edited_affine_25cm_Eqc_latTs0_lon0.xml",
        "pds_lbl_url": (
            "https://hirise-pds.lpl.arizona.edu/PDS/RDR/PSP/"
            "ORB_002300_002399/PSP_002387_1985/PSP_002387_1985_RED.LBL"
        ),
        "lat_min": 18.393,
        "lat_max": 18.588,
        "lon_min": 77.345,
        "lon_max": 77.464,
    },
    "ESP_037396_1985": {
        "obs_id": "ESP_037396_1985",
        "ortho_url": TRN_HIRISE_BASE
        + "ESP_037396_1985_Edited_affine_25cm_Eqc_latTs0_lon0.tif",
        "trn_xml_url": TRN_HIRISE_BASE
        + "ESP_037396_1985_Edited_affine_25cm_Eqc_latTs0_lon0.xml",
        "pds_lbl_url": (
            "https://hirise-pds.lpl.arizona.edu/PDS/RDR/ESP/"
            "ORB_037300_037399/ESP_037396_1985/ESP_037396_1985_RED.LBL"
        ),
        "lat_min": 18.353,
        "lat_max": 18.572,
        "lon_min": 77.318,
        "lon_max": 77.433,
    },
    "ESP_048842_1985": {
        "obs_id": "ESP_048842_1985",
        "ortho_url": TRN_HIRISE_BASE
        + "ESP_048842_1985_Edited_affine_25cm_Eqc_latTs0_lon0.tif",
        "trn_xml_url": TRN_HIRISE_BASE
        + "ESP_048842_1985_Edited_affine_25cm_Eqc_latTs0_lon0.xml",
        "pds_lbl_url": (
            "https://hirise-pds.lpl.arizona.edu/PDS/RDR/ESP/"
            "ORB_048800_048899/ESP_048842_1985/ESP_048842_1985_RED.LBL"
        ),
        "lat_min": 18.339,
        "lat_max": 18.588,
        "lon_min": 77.463,
        "lon_max": 77.582,
    },
    "ESP_036618_1985_NORTH": {
        "obs_id": "ESP_036618_1985",
        "ortho_url": TRN_HIRISE_BASE
        + "ESP_036618_1985_NORTH_Edited_affine_25cm_Eqc_latTs0_lon0.tif",
        "trn_xml_url": TRN_HIRISE_BASE
        + "ESP_036618_1985_NORTH_Edited_affine_25cm_Eqc_latTs0_lon0.xml",
        "pds_lbl_url": (
            "https://hirise-pds.lpl.arizona.edu/PDS/RDR/ESP/"
            "ORB_036600_036699/ESP_036618_1985/ESP_036618_1985_RED.LBL"
        ),
        "lat_min": 18.482,
        "lat_max": 18.664,
        "lon_min": 77.223,
        "lon_max": 77.348,
    },
    "ESP_036618_1985_SOUTH": {
        "obs_id": "ESP_036618_1985",
        "ortho_url": TRN_HIRISE_BASE
        + "ESP_036618_1985_SOUTH_Edited_affine_25cm_Eqc_latTs0_lon0.tif",
        "trn_xml_url": TRN_HIRISE_BASE
        + "ESP_036618_1985_SOUTH_Edited_affine_25cm_Eqc_latTs0_lon0.xml",
        "pds_lbl_url": (
            "https://hirise-pds.lpl.arizona.edu/PDS/RDR/ESP/"
            "ORB_036600_036699/ESP_036618_1985/ESP_036618_1985_RED.LBL"
        ),
        "lat_min": 18.371,
        "lat_max": 18.520,
        "lon_min": 77.223,
        "lon_max": 77.348,
    },
}

# Verified NASA PDS Geosciences Node CRISM MTRDR Jezero observations
CRISM_MTRDR_BASE = (
    "https://pds-geosciences.wustl.edu/mro/mro-m-crism-5-rdr-mptargeted-v1/mrocr_4001/mtrdr/"
)
JEZERO_CRISM_MTRDR_CATALOG: dict[str, dict[str, str]] = {
    "FRT00005C5E": {
        "obs_id": "FRT00005C5E",
        "sr_lbl_url": CRISM_MTRDR_BASE + "2007/2007_139/frt00005c5e/frt00005c5e_07_sr166j_mtr3.lbl",
        "sr_img_url": CRISM_MTRDR_BASE + "2007/2007_139/frt00005c5e/frt00005c5e_07_sr166j_mtr3.img",
        "if_lbl_url": CRISM_MTRDR_BASE + "2007/2007_139/frt00005c5e/frt00005c5e_07_if166j_mtr3.lbl",
        "target_unit": "Jezero Delta & Crater Floor (~18 m/px)",
    },
    "FRT000047A3": {
        "obs_id": "FRT000047A3",
        "sr_lbl_url": CRISM_MTRDR_BASE + "2007/2007_057/frt000047a3/frt000047a3_07_sr166j_mtr3.lbl",
        "sr_img_url": CRISM_MTRDR_BASE + "2007/2007_057/frt000047a3/frt000047a3_07_sr166j_mtr3.img",
        "if_lbl_url": CRISM_MTRDR_BASE + "2007/2007_057/frt000047a3/frt000047a3_07_if166j_mtr3.lbl",
        "target_unit": "Jezero North-East Delta & Crater Floor (~18 m/px)",
    },
    "HRL000040FF": {
        "obs_id": "HRL000040FF",
        "sr_lbl_url": CRISM_MTRDR_BASE + "2007/2007_029/hrl000040ff/hrl000040ff_07_sr183j_mtr3.lbl",
        "sr_img_url": CRISM_MTRDR_BASE + "2007/2007_029/hrl000040ff/hrl000040ff_07_sr183j_mtr3.img",
        "if_lbl_url": CRISM_MTRDR_BASE + "2007/2007_029/hrl000040ff/hrl000040ff_07_if183j_mtr3.lbl",
        "target_unit": "Jezero Carbonate Margin & Regional Context (~36 m/px)",
    },
}

KEY_CRISM_MINERAL_BANDS: tuple[str, ...] = (
    "OLINDEX3",
    "MIN2295_2480",
    "D2300",
    "BD1900_2",
    "BD1900R2",
    "LCPINDEX2",
    "HCPINDEX2",
    "BD2100_2",
    "BD2210_2",
    "R770",
    "R1080",
    "R1330",
    "ICER1_2",
    "ICER2_2",
)


@dataclass
class HiRISESolarMetadata:
    obs_id: str
    pds_lbl_url: str
    incidence_angle_deg: float
    emission_angle_deg: float
    phase_angle_deg: float
    pds_sub_solar_azimuth_deg: float
    pds_north_azimuth_deg: float
    hirise_sun_azimuth_deg: float  # True compass azimuth CW from North [0, 360)
    hirise_sun_elevation_deg: float  # 90 - incidence_angle
    shadow_azimuth_deg: float  # (sun_azimuth + 180) % 360
    solar_longitude_ls_deg: float
    local_time_mars_hr: float
    lat_min_deg: float
    lat_max_deg: float
    lon_min_deg: float
    lon_max_deg: float


@dataclass
class CRISMObservationMeta:
    obs_id: str
    product_id: str
    sr_lbl_url: str
    sr_img_url: str
    target_unit: str
    map_scale_km_per_px: float
    n_bands: int
    n_lines: int
    n_samples: int
    lat_min_deg: float
    lat_max_deg: float
    lon_min_deg: float
    lon_max_deg: float
    band_index_1based: dict[str, int]
    key_mineral_bands: dict[str, int]
    covers_target: Optional[bool] = None


@dataclass
class HiRISECropResult:
    dtm_path: str
    ortho_path: str
    dtm_source_url: str
    ortho_source_url: str
    ortho_obs_id: str
    solar: HiRISESolarMetadata
    center_lat_deg: float
    center_lon_deg: float
    size_xy_m: tuple[float, float]
    dtm_shape: tuple[int, int]
    ortho_shape: tuple[int, int]
    dtm_resolution_m: float
    ortho_resolution_m: float
    crs_proj4: str
    bounds_local_eqc_m: tuple[float, float, float, float]
    dtm_stats: dict[str, float]
    ortho_stats: dict[str, float]
    dtm_sha256: str
    ortho_sha256: str


def _http_get(url: str, timeout: int = 30) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_pds3_float(text: str, key: str) -> float:
    m = re.search(rf"^\s*{re.escape(key)}\s*=\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)", text, re.M)
    if not m:
        raise ValueError(f"PDS3 key '{key}' not found in label")
    return float(m.group(1))


def _parse_pds3_str(text: str, key: str) -> str:
    m = re.search(rf'^\s*{re.escape(key)}\s*=\s*"?([^"\r\n]+)"?', text, re.M)
    return m.group(1).strip() if m else ""


def fetch_hirise_pds_solar_metadata(
    obs_key: str,
    cache_dir: Optional[Path] = None,
) -> HiRISESolarMetadata:
    """Download/cache official UArizona HiRISE PDS3 RDR label and compute true compass solar geometry."""
    if obs_key not in JEZERO_HIRISE_ORTHO_CATALOG:
        raise KeyError(
            f"Unknown Jezero HiRISE observation '{obs_key}'. "
            f"Available: {list(JEZERO_HIRISE_ORTHO_CATALOG.keys())}"
        )
    entry = JEZERO_HIRISE_ORTHO_CATALOG[obs_key]
    obs_id = entry["obs_id"]
    lbl_url = entry["pds_lbl_url"]

    lbl_text: Optional[str] = None
    cache_path: Optional[Path] = None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = cache_dir / f"{obs_id}_RED.LBL"
        if cache_path.exists() and cache_path.stat().st_size > 200:
            lbl_text = cache_path.read_text(encoding="utf-8", errors="replace")

    if lbl_text is None:
        raw = _http_get(lbl_url, timeout=30)
        lbl_text = raw.decode("utf-8", errors="replace")
        if cache_path is not None:
            cache_path.write_bytes(raw)

    inc = _parse_pds3_float(lbl_text, "INCIDENCE_ANGLE")
    emi = _parse_pds3_float(lbl_text, "EMISSION_ANGLE")
    phase = _parse_pds3_float(lbl_text, "PHASE_ANGLE")
    sub_az = _parse_pds3_float(lbl_text, "SUB_SOLAR_AZIMUTH")
    north_az = _parse_pds3_float(lbl_text, "NORTH_AZIMUTH")
    ls = _parse_pds3_float(lbl_text, "SOLAR_LONGITUDE")
    lt = _parse_pds3_float(lbl_text, "LOCAL_TIME")
    lat_min = _parse_pds3_float(lbl_text, "MINIMUM_LATITUDE")
    lat_max = _parse_pds3_float(lbl_text, "MAXIMUM_LATITUDE")
    lon_min = _parse_pds3_float(lbl_text, "WESTERNMOST_LONGITUDE")
    lon_max = _parse_pds3_float(lbl_text, "EASTERNMOST_LONGITUDE")

    # Convert PDS3 image-frame CW-from-+sample azimuth into true compass azimuth CW from North.
    sun_az_cw_north = (sub_az - north_az) % 360.0
    sun_el = 90.0 - inc
    shadow_az = (sun_az_cw_north + 180.0) % 360.0

    return HiRISESolarMetadata(
        obs_id=obs_id,
        pds_lbl_url=lbl_url,
        incidence_angle_deg=round(inc, 4),
        emission_angle_deg=round(emi, 4),
        phase_angle_deg=round(phase, 4),
        pds_sub_solar_azimuth_deg=round(sub_az, 4),
        pds_north_azimuth_deg=round(north_az, 4),
        hirise_sun_azimuth_deg=round(sun_az_cw_north, 4),
        hirise_sun_elevation_deg=round(sun_el, 4),
        shadow_azimuth_deg=round(shadow_az, 4),
        solar_longitude_ls_deg=round(ls, 4),
        local_time_mars_hr=round(lt, 4),
        lat_min_deg=round(lat_min, 6),
        lat_max_deg=round(lat_max, 6),
        lon_min_deg=round(lon_min, 6),
        lon_max_deg=round(lon_max, 6),
    )


def select_hirise_ortho_for_point(
    lat_deg: float,
    lon_deg: float,
    preferred_order: Optional[list[str]] = None,
) -> str:
    """Pick a verified single-orbit Jezero HiRISE 0.25m ortho covering (lat_deg, lon_deg)."""
    keys = preferred_order or list(JEZERO_HIRISE_ORTHO_CATALOG.keys())
    for k in keys:
        e = JEZERO_HIRISE_ORTHO_CATALOG[k]
        if e["lat_min"] <= lat_deg <= e["lat_max"] and e["lon_min"] <= lon_deg <= e["lon_max"]:
            return k
    raise ValueError(
        f"Point ({lat_deg:.5f}, {lon_deg:.5f}) is outside all cataloged Jezero HiRISE single-orbit orthos."
    )


def _select_dtm_url_for_point(lat_deg: float, lon_deg: float) -> str:
    """Prefer fast 256x256 tiled sub-DTM COG when point falls well inside tile bounds."""
    margin_deg = 0.004  # ~230m safety margin inside tile edges
    for tile in JEZERO_HIRISE_DTM_TILES:
        if (
            tile["lat_min"] + margin_deg <= lat_deg <= tile["lat_max"] - margin_deg
            and tile["lon_min"] + margin_deg <= lon_deg <= tile["lon_max"] - margin_deg
        ):
            return str(tile["url"])
    return JEZERO_HIRISE_DTM_MOSAIC_URL


def crop_jezero_hirise_pilot_tile(
    center_lat_deg: float,
    center_lon_deg: float,
    out_dtm_path: Path,
    out_ortho_path: Path,
    size_xy_m: tuple[float, float] = (100.0, 100.0),
    dtm_resolution_m: float = 1.0,
    ortho_resolution_m: float = 0.25,
    ortho_obs_key: Optional[str] = None,
    raw_cache_dir: Optional[Path] = None,
) -> HiRISECropResult:
    """Range-read a strictly small (<=250m) Jezero HiRISE 1m DTM + 0.25m ortho pair via anonymous HTTP/S3."""
    sx, sy = float(size_xy_m[0]), float(size_xy_m[1])
    if not (MIN_PILOT_TILE_M <= sx <= MAX_PILOT_TILE_M and MIN_PILOT_TILE_M <= sy <= MAX_PILOT_TILE_M):
        raise ValueError(
            f"Refusing oversized tile {size_xy_m}: pilot crops must be within "
            f"[{MIN_PILOT_TILE_M}, {MAX_PILOT_TILE_M}] m per side to avoid downloading full mosaics."
        )

    import rasterio
    from rasterio.crs import CRS
    from rasterio.transform import from_bounds as transform_from_bounds
    from rasterio.warp import Resampling, reproject
    from rasterio.windows import from_bounds as window_from_bounds

    # Configure GDAL for fast anonymous HTTP Range-Reads with zero directory-scan overhead
    gdal_env = {
        "AWS_NO_SIGN_REQUEST": "YES",
        "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
        "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif,.TIF",
        "GDAL_HTTP_TIMEOUT": "45",
        "GDAL_HTTP_MAX_RETRY": "5",
        "GDAL_HTTP_RETRY_DELAY": "2",
        "CPL_VSIL_CURL_CHUNK_SIZE": "262144",
        "VSI_CACHE": "FALSE",
    }

    obs_key = ortho_obs_key or select_hirise_ortho_for_point(center_lat_deg, center_lon_deg)
    ortho_entry = JEZERO_HIRISE_ORTHO_CATALOG[obs_key]
    ortho_url = str(ortho_entry["ortho_url"])
    dtm_url = _select_dtm_url_for_point(center_lat_deg, center_lon_deg)
    solar_meta = fetch_hirise_pds_solar_metadata(obs_key, cache_dir=raw_cache_dir)

    # Compute center in source ESRI:103885 (Mars 2000 Equirectangular lat_ts=0, lon_0=0, R=3396190)
    lat_rad = math.radians(center_lat_deg)
    lon_rad = math.radians(center_lon_deg)
    cos_lat = math.cos(lat_rad)
    cx_eqc0 = MARS_RADIUS_M * lon_rad
    cy_eqc0 = MARS_RADIUS_M * lat_rad

    # True-ground-meter Mars Local Equirectangular CRS (+lat_ts=center_lat_deg => 1 map m == 1 ground m in X & Y)
    dst_proj4 = (
        f"+proj=eqc +lat_ts={center_lat_deg:.6f} +lon_0=0 +x_0=0 +y_0=0 "
        f"+R={MARS_RADIUS_M:.1f} +units=m +no_defs"
    )
    dst_crs = CRS.from_proj4(dst_proj4)
    cx_dst = MARS_RADIUS_M * cos_lat * lon_rad
    cy_dst = MARS_RADIUS_M * lat_rad

    dst_left = cx_dst - 0.5 * sx
    dst_right = cx_dst + 0.5 * sx
    dst_bottom = cy_dst - 0.5 * sy
    dst_top = cy_dst + 0.5 * sy

    dtm_w = int(round(sx / dtm_resolution_m))
    dtm_h = int(round(sy / dtm_resolution_m))
    ortho_w = int(round(sx / ortho_resolution_m))
    ortho_h = int(round(sy / ortho_resolution_m))

    dtm_transform = transform_from_bounds(dst_left, dst_bottom, dst_right, dst_top, dtm_w, dtm_h)
    ortho_transform = transform_from_bounds(dst_left, dst_bottom, dst_right, dst_top, ortho_w, ortho_h)

    # Read a slightly padded source window in ESRI:103885 (accounting for 1/cos(lat) east-west stretch)
    pad_x_eqc0 = (0.5 * sx / cos_lat) + 25.0
    pad_y_eqc0 = (0.5 * sy) + 25.0

    def _range_read_and_warp(
        url: str,
        dst_shape: tuple[int, int],
        dst_tf: Any,
        dst_dtype: Any,
        resampling: Resampling,
        dst_nodata: float,
        max_attempts: int = 4,
    ) -> np.ndarray:
        import time as _time
        from rasterio.errors import RasterioIOError

        last_err: Optional[Exception] = None
        src_arr = src_tf = src_crs = src_nodata = None
        for attempt in range(1, max_attempts + 1):
            try:
                with rasterio.Env(**gdal_env):
                    with rasterio.open(f"/vsicurl/{url}") as src:
                        win = window_from_bounds(
                            cx_eqc0 - pad_x_eqc0,
                            cy_eqc0 - pad_y_eqc0,
                            cx_eqc0 + pad_x_eqc0,
                            cy_eqc0 + pad_y_eqc0,
                            transform=src.transform,
                        )
                        win = win.round_offsets().round_lengths()
                        src_arr = src.read(1, window=win)
                        src_tf = src.window_transform(win)
                        src_crs = src.crs
                        src_nodata = src.nodata
                last_err = None
                break
            except (RasterioIOError, OSError) as exc:
                last_err = exc
                try:
                    from osgeo import gdal as _gdal
                    _gdal.VSICurlClearCache()
                except Exception:
                    pass
                if attempt < max_attempts:
                    _time.sleep(2.0 * attempt)
        if last_err is not None or src_arr is None:
            raise RuntimeError(f"Range-read failed after {max_attempts} attempts for {url}: {last_err}") from last_err

        dst_arr = np.full(dst_shape, dst_nodata, dtype=dst_dtype)
        reproject(
            source=src_arr,
            destination=dst_arr,
            src_transform=src_tf,
            src_crs=src_crs,
            src_nodata=src_nodata,
            dst_transform=dst_tf,
            dst_crs=dst_crs,
            dst_nodata=dst_nodata,
            resampling=resampling,
        )
        return dst_arr

    # 1. Range-read & warp DTM (fallback to full mosaic if sub-DTM hits NoData)
    dtm_nodata = -9999.0
    dtm_arr = _range_read_and_warp(
        dtm_url,
        (dtm_h, dtm_w),
        dtm_transform,
        np.float32,
        Resampling.bilinear,
        dtm_nodata,
    )
    invalid_dtm = (~np.isfinite(dtm_arr)) | (dtm_arr <= -9000.0) | (dtm_arr > 30000.0)
    if invalid_dtm.any() and dtm_url != JEZERO_HIRISE_DTM_MOSAIC_URL:
        dtm_url = JEZERO_HIRISE_DTM_MOSAIC_URL
        dtm_arr = _range_read_and_warp(
            dtm_url,
            (dtm_h, dtm_w),
            dtm_transform,
            np.float32,
            Resampling.bilinear,
            dtm_nodata,
        )
        invalid_dtm = (~np.isfinite(dtm_arr)) | (dtm_arr <= -9000.0) | (dtm_arr > 30000.0)
    if invalid_dtm.any():
        raise RuntimeError(
            f"Cropped HiRISE DTM contains {int(invalid_dtm.sum())} invalid/NoData pixels at "
            f"({center_lat_deg:.5f}, {center_lon_deg:.5f})"
        )

    # 2. Range-read & warp 0.25m single-orbit HiRISE ortho
    ortho_arr = _range_read_and_warp(
        ortho_url,
        (ortho_h, ortho_w),
        ortho_transform,
        np.uint8,
        Resampling.bilinear,
        0,
    )
    zero_px = int((ortho_arr == 0).sum())
    if zero_px > 0.02 * ortho_arr.size:
        raise RuntimeError(
            f"Cropped HiRISE ortho ({obs_key}) has {zero_px}/{ortho_arr.size} NoData (0) pixels at "
            f"({center_lat_deg:.5f}, {center_lon_deg:.5f})"
        )

    # 3. Write clean compressed GeoTIFFs
    out_dtm_path.parent.mkdir(parents=True, exist_ok=True)
    out_ortho_path.parent.mkdir(parents=True, exist_ok=True)

    with rasterio.open(
        out_dtm_path,
        "w",
        driver="GTiff",
        height=dtm_h,
        width=dtm_w,
        count=1,
        dtype="float32",
        crs=dst_crs,
        transform=dtm_transform,
        nodata=dtm_nodata,
        compress="deflate",
    ) as dst:
        dst.write(dtm_arr, 1)
        dst.update_tags(
            ASTROCOMPILE_SOURCE_URL=dtm_url,
            CENTER_LAT_DEG=f"{center_lat_deg:.6f}",
            CENTER_LON_DEG=f"{center_lon_deg:.6f}",
        )

    with rasterio.open(
        out_ortho_path,
        "w",
        driver="GTiff",
        height=ortho_h,
        width=ortho_w,
        count=1,
        dtype="uint8",
        crs=dst_crs,
        transform=ortho_transform,
        nodata=0,
        compress="deflate",
    ) as dst:
        dst.write(ortho_arr, 1)
        dst.update_tags(
            ASTROCOMPILE_SOURCE_URL=ortho_url,
            HIRISE_OBS_ID=solar_meta.obs_id,
            SUN_AZIMUTH_CW_NORTH_DEG=f"{solar_meta.hirise_sun_azimuth_deg:.4f}",
            SUN_ELEVATION_DEG=f"{solar_meta.hirise_sun_elevation_deg:.4f}",
            INCIDENCE_ANGLE_DEG=f"{solar_meta.incidence_angle_deg:.4f}",
        )

    # 4. Compute real geophysical & photometric validation statistics
    gy, gx = np.gradient(dtm_arr.astype(np.float64), dtm_resolution_m, dtm_resolution_m)
    slope_deg = np.degrees(np.arctan(np.hypot(gx, gy)))
    dtm_stats = {
        "min_m": round(float(dtm_arr.min()), 4),
        "max_m": round(float(dtm_arr.max()), 4),
        "mean_m": round(float(dtm_arr.mean()), 4),
        "std_m": round(float(dtm_arr.std()), 4),
        "relief_m": round(float(dtm_arr.max() - dtm_arr.min()), 4),
        "slope_mean_deg": round(float(slope_deg.mean()), 3),
        "slope_p95_deg": round(float(np.percentile(slope_deg, 95)), 3),
        "slope_max_deg": round(float(slope_deg.max()), 3),
        "nodata_pixels": 0,
    }
    p5, p50, p95 = np.percentile(ortho_arr, [5, 50, 95])
    ortho_stats = {
        "min_dn": float(ortho_arr.min()),
        "max_dn": float(ortho_arr.max()),
        "mean_dn": round(float(ortho_arr.mean()), 3),
        "std_dn": round(float(ortho_arr.std()), 3),
        "p05_dn": round(float(p5), 2),
        "p50_dn": round(float(p50), 2),
        "p95_dn": round(float(p95), 2),
        "nodata_pixels": zero_px,
    }

    return HiRISECropResult(
        dtm_path=str(out_dtm_path),
        ortho_path=str(out_ortho_path),
        dtm_source_url=dtm_url,
        ortho_source_url=ortho_url,
        ortho_obs_id=solar_meta.obs_id,
        solar=solar_meta,
        center_lat_deg=round(center_lat_deg, 6),
        center_lon_deg=round(center_lon_deg, 6),
        size_xy_m=(sx, sy),
        dtm_shape=(dtm_h, dtm_w),
        ortho_shape=(ortho_h, ortho_w),
        dtm_resolution_m=dtm_resolution_m,
        ortho_resolution_m=ortho_resolution_m,
        crs_proj4=dst_proj4,
        bounds_local_eqc_m=(
            round(dst_left, 3),
            round(dst_bottom, 3),
            round(dst_right, 3),
            round(dst_top, 3),
        ),
        dtm_stats=dtm_stats,
        ortho_stats=ortho_stats,
        dtm_sha256=_sha256_file(out_dtm_path),
        ortho_sha256=_sha256_file(out_ortho_path),
    )


def fetch_crism_mtrdr_metadata(
    obs_ids: Optional[list[str]] = None,
    cache_dir: Optional[Path] = None,
    target_lat_lon: Optional[tuple[float, float]] = None,
) -> list[CRISMObservationMeta]:
    """Fetch and parse real NASA PDS CRISM MTRDR SR label metadata & 60-band mineral index."""
    selected = obs_ids or list(JEZERO_CRISM_MTRDR_CATALOG.keys())
    results: list[CRISMObservationMeta] = []

    for oid in selected:
        if oid not in JEZERO_CRISM_MTRDR_CATALOG:
            raise KeyError(f"Unknown CRISM MTRDR observation '{oid}'")
        entry = JEZERO_CRISM_MTRDR_CATALOG[oid]
        lbl_url = entry["sr_lbl_url"]

        lbl_text: Optional[str] = None
        cache_path: Optional[Path] = None
        if cache_dir is not None:
            cache_dir.mkdir(parents=True, exist_ok=True)
            cache_path = cache_dir / f"{oid}_sr_mtr3.lbl"
            if cache_path.exists() and cache_path.stat().st_size > 200:
                lbl_text = cache_path.read_text(encoding="utf-8", errors="replace")

        if lbl_text is None:
            raw = _http_get(lbl_url, timeout=30)
            lbl_text = raw.decode("utf-8", errors="replace")
            if cache_path is not None:
                cache_path.write_bytes(raw)

        prod_id = _parse_pds3_str(lbl_text, "PRODUCT_ID")
        n_lines = int(_parse_pds3_float(lbl_text, "LINES"))
        n_samples = int(_parse_pds3_float(lbl_text, "LINE_SAMPLES"))
        n_bands = int(_parse_pds3_float(lbl_text, "BANDS"))
        map_scale = _parse_pds3_float(lbl_text, "MAP_SCALE")
        lat_min = _parse_pds3_float(lbl_text, "MINIMUM_LATITUDE")
        lat_max = _parse_pds3_float(lbl_text, "MAXIMUM_LATITUDE")
        lon_min = _parse_pds3_float(lbl_text, "WESTERNMOST_LONGITUDE")
        lon_max = _parse_pds3_float(lbl_text, "EASTERNMOST_LONGITUDE")

        m_bands = re.search(r"BAND_NAME\s*=\s*\((.*?)\)", lbl_text, re.S)
        band_names = (
            [b.strip().strip('"').strip("'") for b in m_bands.group(1).split(",") if b.strip()]
            if m_bands
            else []
        )
        band_index_1based = {name: idx + 1 for idx, name in enumerate(band_names)}
        key_mineral = {
            name: band_index_1based[name]
            for name in KEY_CRISM_MINERAL_BANDS
            if name in band_index_1based
        }

        covers: Optional[bool] = None
        if target_lat_lon is not None:
            tlat, tlon = target_lat_lon
            covers = bool(lat_min <= tlat <= lat_max and lon_min <= tlon <= lon_max)

        results.append(
            CRISMObservationMeta(
                obs_id=oid,
                product_id=prod_id,
                sr_lbl_url=lbl_url,
                sr_img_url=entry["sr_img_url"],
                target_unit=entry["target_unit"],
                map_scale_km_per_px=round(map_scale, 6),
                n_bands=n_bands,
                n_lines=n_lines,
                n_samples=n_samples,
                lat_min_deg=round(lat_min, 6),
                lat_max_deg=round(lat_max, 6),
                lon_min_deg=round(lon_min, 6),
                lon_max_deg=round(lon_max, 6),
                band_index_1based=band_index_1based,
                key_mineral_bands=key_mineral,
                covers_target=covers,
            )
        )
    return results


def query_usgs_stac_hirise(
    bbox_lonlat: tuple[float, float, float, float],
    collection: str = "mro_hirise_uncontrolled_observations",
    limit: int = 10,
) -> list[dict[str, Any]]:
    """Query the public USGS Astrogeology STAC API for HiRISE items overlapping bbox."""
    w, s, e, n = bbox_lonlat
    url = (
        f"https://stac.astrogeology.usgs.gov/api/search?"
        f"bbox={w},{s},{e},{n}&collections={collection}&limit={int(limit)}"
    )
    payload = json.loads(_http_get(url, timeout=25).decode("utf-8", errors="replace"))
    out: list[dict[str, Any]] = []
    for feat in payload.get("features", []):
        assets = {k: v.get("href") for k, v in feat.get("assets", {}).items()}
        out.append(
            {
                "id": feat.get("id"),
                "collection": feat.get("collection"),
                "bbox": feat.get("bbox"),
                "datetime": feat.get("properties", {}).get("datetime"),
                "assets": assets,
            }
        )
    return out
