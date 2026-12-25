"""Real NASA Mars 2020 Perseverance Navcam RDR/EDR + CAHVOR/CAHVORE + Horizon Skyline extractor.

Queries NASA's official Mars 2020 Raw Images JSON API (backed by JPL's PDS/IDS pipeline),
selects real forward/horizon-visible Navcam frames matched to each train_evolve drive segment,
parses the exact CAHVOR/CAHVORE camera vectors (C, A, H, V, O, R, [E]) and rover pose/attitude,
saves clean RGB/grayscale PNGs, and extracts a deterministic observed sky-ground horizon mask
and skyline profile for Oracle 2 Navcam verification.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import time
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

from astrocompile.data.hirise_crism import MARS_RADIUS_M, USER_AGENT

M20_RAW_IMAGES_API = "https://mars.nasa.gov/rss/api/"


@dataclass
class NavcamCAHVORRecord:
    segment_id: str
    segment_index: int
    image_id: str
    instrument: str
    sol: int
    site: int
    drive: int
    sclk: Optional[float]
    model_type: str
    image_width_px: int
    image_height_px: int
    # Exact CAHVOR / CAHVORE vectors in NASA Rover frame (+X forward, +Y right, +Z down)
    C: list[float]
    A: list[float]
    H: list[float]
    V: list[float]
    O: list[float]
    R: list[float]
    E: Optional[list[float]]
    # Derived pinhole intrinsics for Mitsuba 3 perspective / CAHVOR rendering
    intrinsics: dict[str, float]
    # Attitude & pointing
    attitude_quat_wxyz: list[float]
    rover_roll_deg: float
    rover_pitch_deg: float
    rover_yaw_deg: float
    mast_az_deg: float
    mast_el_deg: float
    # Rover location in segment Local Level Frame (+X East, +Y North, +Z Up [m])
    rover_pos_local_m: list[float]
    camera_pos_local_m: list[float]
    camera_forward_local_enu: list[float]
    camera_right_local_enu: list[float]
    camera_up_local_enu: list[float]
    # Horizon skyline metrics
    sky_fraction: float
    horizon_row_mean_px: float
    horizon_row_std_px: float
    horizon_confidence: float
    # File paths & provenance
    source_image_url: str
    source_api_url: str
    real_png_path: str
    gray_png_path: str
    horizon_mask_path: str
    horizon_preview_path: str
    horizon_profile_path: str
    cahvor_json_path: str
    image_sha256: str


def _http_get(url: str, timeout: int = 30, max_attempts: int = 3) -> bytes:
    last_err: Optional[Exception] = None
    for attempt in range(1, max_attempts + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception as exc:
            last_err = exc
            if attempt < max_attempts:
                time.sleep(1.2 * attempt)
    raise RuntimeError(f"HTTP GET failed for {url}: {last_err}") from last_err


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_tuple_floats(s: str) -> list[float]:
    nums = re.findall(r"[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", s)
    return [float(x) for x in nums]


def parse_cahvor_component_list(comp_str: str) -> dict[str, list[float]]:
    """Parse NASA semicolon-delimited CAHVOR/CAHVORE vector string into C, A, H, V, O, R, [E]."""
    groups = [g.strip() for g in comp_str.split(";") if g.strip()]
    vecs = [_parse_tuple_floats(g) for g in groups]
    if len(vecs) < 6 or any(len(v) != 3 for v in vecs[:6]):
        raise ValueError(f"Invalid CAHVOR component list (got {len(vecs)} vectors): {comp_str[:120]}")
    out: dict[str, list[float]] = {
        "C": vecs[0],
        "A": vecs[1],
        "H": vecs[2],
        "V": vecs[3],
        "O": vecs[4],
        "R": vecs[5],
    }
    if len(vecs) >= 7 and len(vecs[6]) == 3:
        out["E"] = vecs[6]
    return out


def derive_cahvor_intrinsics(
    C: list[float],
    A: list[float],
    H: list[float],
    V: list[float],
    width_px: int,
    height_px: int,
    scale_factor: float = 1.0,
) -> dict[str, float]:
    """Compute exact linearized pinhole intrinsics (fx, fy, cx, cy, FOVs) from CAHV vectors.

    Standard JPL CAHV projection formulas (Yakimovsky & Cunningham 1978 / Gennery 2006):
        hc = H . A
        vc = V . A
        hs = ||H x A||
        vs = ||V x A||
    When the downloaded browse image is scaled by `scale_factor` relative to full sensor coords,
    adjust pixel scale cleanly so intrinsics match the saved PNG dimensions.
    """
    a = np.asarray(A, dtype=np.float64)
    a_norm = float(np.linalg.norm(a))
    if a_norm < 1e-9:
        raise ValueError("Degenerate CAHVOR optical axis A")
    a = a / a_norm
    h = np.asarray(H, dtype=np.float64)
    v = np.asarray(V, dtype=np.float64)

    hc = float(np.dot(h, a))
    vc = float(np.dot(v, a))
    hs = float(np.linalg.norm(np.cross(h, a)))
    vs = float(np.linalg.norm(np.cross(v, a)))

    # Scale if image width differs from native CAHV principal point scale
    cx = hc / max(scale_factor, 1e-6)
    cy = vc / max(scale_factor, 1e-6)
    fx = hs / max(scale_factor, 1e-6)
    fy = vs / max(scale_factor, 1e-6)

    # Guard against subframe/binning mismatch where hc >> width_px
    if cx > width_px * 1.15 or cx < -0.15 * width_px:
        ratio = width_px / max(2.0 * abs(hc), 1.0)
        cx = hc * ratio
        cy = vc * ratio
        fx = hs * ratio
        fy = vs * ratio

    hfov_deg = 2.0 * math.degrees(math.atan2(0.5 * width_px, max(fx, 1.0)))
    vfov_deg = 2.0 * math.degrees(math.atan2(0.5 * height_px, max(fy, 1.0)))
    return {
        "fx_px": round(fx, 3),
        "fy_px": round(fy, 3),
        "cx_px": round(cx, 3),
        "cy_px": round(cy, 3),
        "hfov_deg": round(hfov_deg, 3),
        "vfov_deg": round(vfov_deg, 3),
        "native_hc": round(hc, 3),
        "native_vc": round(vc, 3),
        "native_hs": round(hs, 3),
        "native_vs": round(vs, 3),
    }


def _quat_to_rotmat_ned(q_wxyz: list[float]) -> np.ndarray:
    """Convert NASA rover-to-site NED quaternion (w, x, y, z) to 3x3 rotation matrix."""
    w, x, y, z = q_wxyz
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-9:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _rotmat_ned_to_rpy_deg(R: np.ndarray) -> tuple[float, float, float]:
    """Extract (roll, pitch, yaw) in degrees from NED rover-to-site rotation matrix."""
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, -R[2, 0]))))
    roll = math.degrees(math.atan2(R[2, 1], R[2, 2]))
    yaw = math.degrees(math.atan2(R[1, 0], R[0, 0]))
    return round(roll, 3), round(pitch, 3), round(yaw, 3)


def _ned_vec_to_enu(v_ned: np.ndarray) -> np.ndarray:
    """Map NASA Site NED (+X North, +Y East, +Z Down) -> AstroCompile Local ENU (+X East, +Y North, +Z Up)."""
    return np.array([v_ned[1], v_ned[0], -v_ned[2]], dtype=np.float64)


def extract_observed_horizon_skyline(
    gray_u8: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Deterministic multi-cue sky-ground horizon skyline extractor for Martian Navcam imagery.

    Uses bright-sky top prior + signed vertical Sobel gradient (bright sky above darker regolith)
    solved via globally optimal dynamic programming (smooth contiguous 1D skyline curve across x)
    so horizon extraction never fragments on boulders or clouds.
    """
    h, w = gray_u8.shape
    img = gray_u8.astype(np.float32) / 255.0
    smooth = cv2.GaussianBlur(img, (9, 9), 2.0)

    # Vertical gradient: positive when intensity drops going downward (bright sky -> darker Mars ground)
    dy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=5)
    sky_to_ground_edge = np.maximum(-dy, 0.0)
    if sky_to_ground_edge.max() > 1e-6:
        sky_to_ground_edge = sky_to_ground_edge / (np.percentile(sky_to_ground_edge, 99.5) + 1e-6)
        sky_to_ground_edge = np.clip(sky_to_ground_edge, 0.0, 2.0)

    # Cumulative mean contrast: sky above row y should be brighter & smoother than ground below row y
    col_cumsum = np.cumsum(smooth, axis=0)
    rows = np.arange(1, h + 1, dtype=np.float32)[:, None]
    mean_above = col_cumsum / rows
    mean_below = (col_cumsum[-1:, :] - col_cumsum) / np.maximum(h - rows, 1.0)
    bright_contrast = np.clip(mean_above - mean_below, -0.5, 1.0)

    # Local texture (sky has lower high-frequency texture than rocky ground)
    lap = np.abs(cv2.Laplacian(smooth, cv2.CV_32F, ksize=3))
    lap_cs = np.cumsum(lap, axis=0)
    tex_above = lap_cs / rows
    tex_below = (lap_cs[-1:, :] - lap_cs) / np.maximum(h - rows, 1.0)
    tex_contrast = np.clip((tex_below - tex_above) * 8.0, -0.5, 1.0)

    # Per-pixel horizon score (higher = stronger sky/ground boundary at row y)
    score = 0.50 * sky_to_ground_edge + 0.35 * bright_contrast + 0.15 * tex_contrast

    # Restrict search band to realistic Navcam horizon rows [3% .. 82% of height]
    y_min = max(4, int(0.03 * h))
    y_max = min(h - 6, int(0.82 * h))
    band = score[y_min:y_max, :]
    bh, bw = band.shape

    # Dynamic programming for globally smooth skyline (max step +-3 px/col, small smoothness penalty)
    dp = np.full((bh, bw), -1e9, dtype=np.float32)
    back = np.zeros((bh, bw), dtype=np.int16)
    dp[:, 0] = band[:, 0]
    max_step = 3
    step_pen = 0.035

    for x in range(1, bw):
        prev = dp[:, x - 1]
        best_val = np.full(bh, -1e9, dtype=np.float32)
        best_idx = np.arange(bh, dtype=np.int16)
        for d in range(-max_step, max_step + 1):
            pen = step_pen * abs(d)
            if d == 0:
                cand = prev - pen
                src_idx = np.arange(bh, dtype=np.int16)
                mask = cand > best_val
                best_val[mask] = cand[mask]
                best_idx[mask] = src_idx[mask]
            elif d > 0:
                cand = prev[:-d] - pen
                mask = cand > best_val[d:]
                best_val[d:][mask] = cand[mask]
                best_idx[d:][mask] = np.arange(bh - d, dtype=np.int16)[mask]
            else:
                k = -d
                cand = prev[k:] - pen
                mask = cand > best_val[:-k]
                best_val[:-k][mask] = cand[mask]
                best_idx[:-k][mask] = np.arange(k, bh, dtype=np.int16)[mask]
        dp[:, x] = band[:, x] + best_val
        back[:, x] = best_idx

    path = np.zeros(bw, dtype=np.int32)
    path[-1] = int(np.argmax(dp[:, -1]))
    for x in range(bw - 2, -1, -1):
        path[x] = int(back[path[x + 1], x + 1])

    horizon_y = path + y_min
    # Mild median smoothing to suppress 1-2px sensor noise spikes
    ksize = max(5, (w // 40) | 1)
    from scipy.ndimage import median_filter
    horizon_y = median_filter(horizon_y.astype(np.float32), size=ksize)
    horizon_y = np.clip(np.rint(horizon_y), 0, h - 1).astype(np.int32)

    yy = np.arange(h, dtype=np.int32)[:, None]
    sky_mask = (yy < horizon_y[None, :]).astype(np.uint8) * 255

    sky_frac = float(sky_mask.mean() / 255.0)
    sky_vals = smooth[sky_mask > 0]
    gnd_vals = smooth[sky_mask == 0]
    contrast_gap = float(sky_vals.mean() - gnd_vals.mean()) if (sky_vals.size and gnd_vals.size) else 0.0
    edge_strength = float(np.mean(sky_to_ground_edge[horizon_y, np.arange(w)]))
    confidence = float(np.clip(0.5 * edge_strength + 1.5 * max(contrast_gap, 0.0), 0.0, 1.0))

    stats = {
        "sky_fraction": round(sky_frac, 4),
        "horizon_row_mean_px": round(float(horizon_y.mean()), 2),
        "horizon_row_std_px": round(float(horizon_y.std()), 2),
        "sky_minus_ground_intensity": round(contrast_gap, 4),
        "horizon_edge_strength": round(edge_strength, 4),
        "horizon_confidence": round(confidence, 4),
    }
    return sky_mask, horizon_y, stats


def _load_places_lookup(places_dir: Path) -> dict[tuple[int, int], dict[str, float]]:
    """Build (site, drive) -> (lat, lon, elev, roll, pitch, yaw) from cached M20 best_interp.csv."""
    lookup: dict[tuple[int, int], dict[str, float]] = {}
    csv_path = places_dir / "best_interp.csv"
    if not csv_path.exists():
        return lookup
    with open(csv_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("frame") != "ROVER":
                continue
            key = (int(row["site"]), int(row["drive"]))
            lookup[key] = {
                "lat": float(row["planetocentric_latitude"]),
                "lon": float(row["longitude"]),
                "elev": float(row["elevation"]),
                "roll": float(row["roll"]),
                "pitch": float(row["pitch"]),
                "yaw": float(row["yaw"]),
            }
    return lookup


def _query_navcam_candidates(
    sol_start: int,
    sol_end: int,
    site: int,
    drive_start: int,
    drive_end: int,
    max_pages: int = 3,
) -> tuple[list[dict[str, Any]], str]:
    """Query NASA Mars 2020 Raw Images JSON API for horizon-visible Navcam frames."""
    all_imgs: list[dict[str, Any]] = []
    first_url = ""
    for page in range(max_pages):
        url = (
            f"{M20_RAW_IMAGES_API}?feed=raw_images&category=mars2020&feedtype=json"
            f"&num=100&page={page}&condition_2={sol_start}:sol:gte&condition_3={sol_end}:sol:lte"
            f"&search=NAVCAM_LEFT"
        )
        if page == 0:
            first_url = url
        payload = json.loads(_http_get(url, timeout=25).decode("utf-8", errors="replace"))
        imgs = payload.get("images", [])
        if not imgs:
            break
        all_imgs.extend(imgs)
        if len(imgs) < 100:
            break

    scored: list[tuple[float, dict[str, Any]]] = []
    for im in all_imgs:
        cam = im.get("camera", {})
        ext = im.get("extended", {})
        files = im.get("image_files", {})
        comp = cam.get("camera_model_component_list")
        if not comp or "NAV" not in str(cam.get("instrument", "")).upper():
            continue
        img_url = files.get("large") or files.get("full_res") or files.get("medium")
        if not img_url:
            continue
        dim_m = re.match(r"\((\d+),(\d+)\)", str(ext.get("dimension", "")))
        w, h = (int(dim_m.group(1)), int(dim_m.group(2))) if dim_m else (0, 0)
        if h < 480:
            continue
        try:
            mast_el = float(ext.get("mastEl", -999.0))
        except Exception:
            continue
        if not (-25.0 <= mast_el <= 12.0):
            continue

        im_site = int(im.get("site", -1))
        im_drive = int(im.get("drive", -1))
        # Prefer exact site & drive inside segment, full 4:3 (1288x968), horizon-friendly mastEl (~-10 deg)
        site_pen = 0.0 if im_site == site else 80.0
        if im_site == site:
            if drive_start <= im_drive <= drive_end:
                drv_pen = 0.0
            else:
                drv_pen = min(abs(im_drive - drive_start), abs(im_drive - drive_end)) * 0.05
        else:
            drv_pen = 40.0
        aspect_pen = 0.0 if h >= 900 else 18.0
        # Prefer "_01_" primary mosaic/eye over duplicate compression "_04_" thumbnails
        id_s = str(im.get("imageid", ""))
        dup_pen = 0.0 if "_01_" in id_s else 3.0
        el_pen = abs(mast_el - (-10.0))
        total_score = site_pen + drv_pen + aspect_pen + dup_pen + el_pen
        scored.append((total_score, im))

    scored.sort(key=lambda x: x[0])
    return [im for _, im in scored], first_url


def fetch_navcam_for_segment(
    segment_record: dict[str, Any],
    out_dir: Path,
    places_dir: Optional[Path] = None,
    places_lookup: Optional[dict[tuple[int, int], dict[str, float]]] = None,
) -> Optional[NavcamCAHVORRecord]:
    """Fetch 1 verified real Mars 2020 Navcam frame + CAHVOR + horizon skyline for a train_evolve segment."""
    seg_id = str(segment_record["segment_id"])
    seg_idx = int(segment_record["segment_index"])
    sol0 = int(segment_record["sol_start"])
    sol1 = int(segment_record["sol_end"])
    site = int(segment_record["site"])
    d0 = int(str(segment_record["rmc_start"]).split("_")[1])
    d1 = int(str(segment_record["rmc_end"]).split("_")[1])
    center_lat = float(segment_record["center_lat_deg"])
    center_lon = float(segment_record["center_lon_deg"])

    cands, api_url = _query_navcam_candidates(sol0, sol1, site, d0, d1)
    if not cands:
        # Expand search by +-1 sol only if segment sol window had zero full-frame horizon Navcams
        cands, api_url = _query_navcam_candidates(max(1, sol0 - 1), sol1 + 1, site, d0, d1)
    if not cands:
        return None

    if places_lookup is None and places_dir is not None:
        places_lookup = _load_places_lookup(places_dir)
    places_lookup = places_lookup or {}

    # Try top candidates until one yields a valid non-corrupt image with plausible horizon sky
    chosen = None
    chosen_bgr = None
    chosen_url = ""
    chosen_horizon = None
    for cand in cands[:6]:
        files = cand.get("image_files", {})
        img_url = files.get("large") or files.get("full_res") or files.get("medium")
        if not img_url:
            continue
        try:
            raw_bytes = _http_get(img_url, timeout=35)
            arr = np.frombuffer(raw_bytes, dtype=np.uint8)
            bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if bgr is None or bgr.shape[0] < 300 or bgr.shape[1] < 400:
                continue
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            sky_mask, horizon_y, hstats = extract_observed_horizon_skyline(gray)
            # Accept candidate if non-flat and has visible sky + ground
            if gray.std() > 10.0 and 0.03 <= hstats["sky_fraction"] <= 0.80:
                chosen = cand
                chosen_bgr = bgr
                chosen_url = img_url
                chosen_horizon = (gray, sky_mask, horizon_y, hstats)
                break
        except Exception:
            continue

    if chosen is None or chosen_bgr is None or chosen_horizon is None:
        return None

    gray, sky_mask, horizon_y, hstats = chosen_horizon
    img_h, img_w = gray.shape

    cam = chosen.get("camera", {})
    ext = chosen.get("extended", {})
    cahvor = parse_cahvor_component_list(str(cam["camera_model_component_list"]))
    dim_m = re.match(r"\((\d+),(\d+)\)", str(ext.get("dimension", "")))
    native_w = int(dim_m.group(1)) if dim_m else img_w
    scale_fac = float(native_w) / float(img_w)
    intrinsics = derive_cahvor_intrinsics(
        cahvor["C"], cahvor["A"], cahvor["H"], cahvor["V"], img_w, img_h, scale_factor=scale_fac
    )

    att_q = _parse_tuple_floats(str(chosen.get("attitude", "(1,0,0,0)")))
    if len(att_q) != 4:
        att_q = [1.0, 0.0, 0.0, 0.0]
    R_r2s = _quat_to_rotmat_ned(att_q)
    roll_deg, pitch_deg, yaw_deg = _rotmat_ned_to_rpy_deg(R_r2s)

    mast_az = float(ext.get("mastAz", 0.0) or 0.0)
    mast_el = float(ext.get("mastEl", 0.0) or 0.0)
    sclk_val = float(ext["sclk"]) if ext.get("sclk") else None

    im_site = int(chosen.get("site", site))
    im_drive = int(chosen.get("drive", d1))

    # Match rover position in local tile meters using PLACES best_interp (or nearest segment waypoint)
    pl = places_lookup.get((im_site, im_drive))
    if pl is not None:
        cos_c = math.cos(math.radians(center_lat))
        rx = MARS_RADIUS_M * cos_c * math.radians(pl["lon"] - center_lon)
        ry = MARS_RADIUS_M * math.radians(pl["lat"] - center_lat)
        rz = float(pl["elev"])
    else:
        wps = segment_record.get("waypoints_local_m") or [(0.0, 0.0, 0.0)]
        # Match nearest endpoint by drive proximity
        wp = wps[-1] if abs(im_drive - d1) <= abs(im_drive - d0) else wps[0]
        rx, ry, rz = float(wp[0]), float(wp[1]), float(wp[2])

    # Transform CAHVOR vectors from NASA Rover frame -> Site NED -> AstroCompile Local ENU (+X East, +Y North, +Z Up)
    c_rover = np.asarray(cahvor["C"], dtype=np.float64)
    a_rover = np.asarray(cahvor["A"], dtype=np.float64)
    a_rover = a_rover / (np.linalg.norm(a_rover) + 1e-12)
    h_rover = np.asarray(cahvor["H"], dtype=np.float64)
    v_rover = np.asarray(cahvor["V"], dtype=np.float64)
    # Unit image-right and image-down vectors orthogonal to optical axis A
    h_unit = h_rover - np.dot(h_rover, a_rover) * a_rover
    h_unit = h_unit / (np.linalg.norm(h_unit) + 1e-12)
    v_unit = v_rover - np.dot(v_rover, a_rover) * a_rover
    v_unit = v_unit / (np.linalg.norm(v_unit) + 1e-12)

    c_enu_offset = _ned_vec_to_enu(R_r2s @ c_rover)
    fwd_enu = _ned_vec_to_enu(R_r2s @ a_rover)
    right_enu = _ned_vec_to_enu(R_r2s @ h_unit)
    up_enu = _ned_vec_to_enu(R_r2s @ (-v_unit))  # -V points upward in image

    # Re-orthonormalize camera basis
    fwd_enu = fwd_enu / (np.linalg.norm(fwd_enu) + 1e-12)
    right_enu = right_enu / (np.linalg.norm(right_enu) + 1e-12)
    up_enu = up_enu / (np.linalg.norm(up_enu) + 1e-12)

    cam_pos_local = [
        round(rx + float(c_enu_offset[0]), 4),
        round(ry + float(c_enu_offset[1]), 4),
        round(rz + float(c_enu_offset[2]), 4),
    ]

    # Save real PNGs, horizon mask, horizon preview, horizon profile JSON, and CAHVOR JSON
    out_dir.mkdir(parents=True, exist_ok=True)
    real_png = out_dir / "navcam_real.png"
    gray_png = out_dir / "navcam_gray.png"
    mask_png = out_dir / "horizon_mask.png"
    prev_png = out_dir / "navcam_horizon_preview.png"
    prof_json = out_dir / "horizon_profile.json"
    cahvor_json = out_dir / "cahvor.json"

    cv2.imwrite(str(real_png), chosen_bgr)
    cv2.imwrite(str(gray_png), gray)
    cv2.imwrite(str(mask_png), sky_mask)

    preview = chosen_bgr.copy()
    pts = np.stack([np.arange(img_w, dtype=np.int32), horizon_y], axis=1).reshape((-1, 1, 2))
    cv2.polylines(preview, [pts], isClosed=False, color=(0, 255, 255), thickness=2)
    cv2.putText(
        preview,
        f"{seg_id} | {chosen.get('imageid', '')[:28]} | sky={hstats['sky_fraction']*100:.1f}%",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 255),
        2,
    )
    cv2.imwrite(str(prev_png), preview)

    prof_payload = {
        "segment_id": seg_id,
        "image_id": str(chosen.get("imageid", "")),
        "width_px": img_w,
        "height_px": img_h,
        "stats": hstats,
        "horizon_row_px": [int(y) for y in horizon_y.tolist()],
        "horizon_frac": [round(float(y) / float(img_h), 5) for y in horizon_y.tolist()],
    }
    prof_json.write_text(json.dumps(prof_payload, indent=2) + "\n", encoding="utf-8")

    rec = NavcamCAHVORRecord(
        segment_id=seg_id,
        segment_index=seg_idx,
        image_id=str(chosen.get("imageid", "")),
        instrument=str(cam.get("instrument", "NAVCAM_LEFT")),
        sol=int(chosen.get("sol", sol0)),
        site=im_site,
        drive=im_drive,
        sclk=sclk_val,
        model_type=str(cam.get("camera_model_type", "CAHVORE")),
        image_width_px=img_w,
        image_height_px=img_h,
        C=[round(v, 6) for v in cahvor["C"]],
        A=[round(v, 6) for v in cahvor["A"]],
        H=[round(v, 6) for v in cahvor["H"]],
        V=[round(v, 6) for v in cahvor["V"]],
        O=[round(v, 6) for v in cahvor["O"]],
        R=[round(v, 6) for v in cahvor["R"]],
        E=[round(v, 6) for v in cahvor["E"]] if "E" in cahvor else None,
        intrinsics=intrinsics,
        attitude_quat_wxyz=[round(v, 6) for v in att_q],
        rover_roll_deg=roll_deg,
        rover_pitch_deg=pitch_deg,
        rover_yaw_deg=yaw_deg,
        mast_az_deg=round(mast_az, 3),
        mast_el_deg=round(mast_el, 3),
        rover_pos_local_m=[round(rx, 4), round(ry, 4), round(rz, 4)],
        camera_pos_local_m=cam_pos_local,
        camera_forward_local_enu=[round(float(x), 6) for x in fwd_enu],
        camera_right_local_enu=[round(float(x), 6) for x in right_enu],
        camera_up_local_enu=[round(float(x), 6) for x in up_enu],
        sky_fraction=hstats["sky_fraction"],
        horizon_row_mean_px=hstats["horizon_row_mean_px"],
        horizon_row_std_px=hstats["horizon_row_std_px"],
        horizon_confidence=hstats["horizon_confidence"],
        source_image_url=chosen_url,
        source_api_url=api_url,
        real_png_path=str(real_png),
        gray_png_path=str(gray_png),
        horizon_mask_path=str(mask_png),
        horizon_preview_path=str(prev_png),
        horizon_profile_path=str(prof_json),
        cahvor_json_path=str(cahvor_json),
        image_sha256=_sha256_file(real_png),
    )
    cahvor_json.write_text(json.dumps(asdict(rec), indent=2) + "\n", encoding="utf-8")
    return rec
