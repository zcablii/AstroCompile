"""Slope-corrected solar shadow boulder height inversion, 2D FFT TAR ripple masking, and Golombek SFD."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull

from astrocompile.schemas import BoulderCatalog, BoulderMorphology, BoulderSpec


@dataclass(frozen=True)
class ShadowInversionResult:
    """Analytical result of slope-corrected shadow-to-height inversion."""

    h_exposed_m: float
    h_total_m: float
    z_base_m: float
    z_tip_m: float
    dz_slope_m: float
    local_slope_deg: float
    x_tip_m: float
    y_tip_m: float
    shadow_az_deg: float


@dataclass
class TarSegmentationResult:
    """2D windowed FFT segmentation result for periodic Transverse Aeolian Ridges (TARs)."""

    tar_mask: np.ndarray
    tar_score_map: np.ndarray
    tar_fraction: float
    dominant_wavelength_m: Optional[float]
    dominant_orientation_deg: Optional[float]
    tar_polygons_local_m: list[list[tuple[float, float]]]


def shadow_azimuth_deg(sun_az_deg: float) -> float:
    """Return azimuth toward which shadows are cast (CW from North, degrees)."""
    return (sun_az_deg + 180.0) % 360.0


def shadow_direction_xy(sun_az_deg: float) -> tuple[float, float]:
    """Unit vector (ux_east, uy_north) pointing from boulder toward shadow tip."""
    rad = math.radians(shadow_azimuth_deg(sun_az_deg))
    return (math.sin(rad), math.cos(rad))


def _xy_to_rowcol(
    x_m: float,
    y_m: float,
    n_rows: int,
    pixel_size_m: float,
    x_origin_m: float = 0.0,
    y_origin_m: float = 0.0,
) -> tuple[float, float]:
    """Map Local Level Frame (+X East, +Y North) to raster (row, col) with row=0 at North top."""
    col = (x_m - x_origin_m) / pixel_size_m - 0.5
    row = n_rows - (y_m - y_origin_m) / pixel_size_m - 0.5
    return row, col


def _rowcol_to_xy(
    row: float,
    col: float,
    n_rows: int,
    pixel_size_m: float,
    x_origin_m: float = 0.0,
    y_origin_m: float = 0.0,
) -> tuple[float, float]:
    """Inverse of _xy_to_rowcol returning pixel center (x_m, y_m) in Local Level Frame."""
    x_m = x_origin_m + (col + 0.5) * pixel_size_m
    y_m = y_origin_m + (n_rows - (row + 0.5)) * pixel_size_m
    return x_m, y_m


def sample_dtm_bilinear(
    dtm: np.ndarray,
    x_m: float,
    y_m: float,
    pixel_size_m: float = 1.0,
    x_origin_m: float = 0.0,
    y_origin_m: float = 0.0,
) -> float:
    """Bilinearly sample elevation [m] from a North-up 2D DTM array."""
    if dtm.ndim != 2:
        raise ValueError(f"Expected 2D DTM array, got shape {dtm.shape}")
    n_rows, n_cols = dtm.shape
    row, col = _xy_to_rowcol(x_m, y_m, n_rows, pixel_size_m, x_origin_m, y_origin_m)
    row = float(np.clip(row, 0.0, n_rows - 1.0))
    col = float(np.clip(col, 0.0, n_cols - 1.0))

    r0 = int(math.floor(row))
    c0 = int(math.floor(col))
    r1 = min(r0 + 1, n_rows - 1)
    c1 = min(c0 + 1, n_cols - 1)
    dr = row - r0
    dc = col - c0

    v00 = float(dtm[r0, c0])
    v01 = float(dtm[r0, c1])
    v10 = float(dtm[r1, c0])
    v11 = float(dtm[r1, c1])
    return (
        v00 * (1.0 - dr) * (1.0 - dc)
        + v01 * (1.0 - dr) * dc
        + v10 * dr * (1.0 - dc)
        + v11 * dr * dc
    )


def compute_local_slope_deg(
    dtm: np.ndarray,
    x_m: float,
    y_m: float,
    pixel_size_m: float = 1.0,
    x_origin_m: float = 0.0,
    y_origin_m: float = 0.0,
) -> float:
    """Compute local terrain slope magnitude [deg] via central differences on the DTM."""
    h = max(0.5 * pixel_size_m, 0.25)
    z_xp = sample_dtm_bilinear(dtm, x_m + h, y_m, pixel_size_m, x_origin_m, y_origin_m)
    z_xm = sample_dtm_bilinear(dtm, x_m - h, y_m, pixel_size_m, x_origin_m, y_origin_m)
    z_yp = sample_dtm_bilinear(dtm, x_m, y_m + h, pixel_size_m, x_origin_m, y_origin_m)
    z_ym = sample_dtm_bilinear(dtm, x_m, y_m - h, pixel_size_m, x_origin_m, y_origin_m)
    dz_dx = (z_xp - z_xm) / (2.0 * h)
    dz_dy = (z_yp - z_ym) / (2.0 * h)
    return math.degrees(math.atan(math.hypot(dz_dx, dz_dy)))


def invert_boulder_height_from_shadow(
    x_m: float,
    y_m: float,
    shadow_len_m: float,
    sun_az_deg: float,
    sun_el_deg: float,
    dtm: Optional[np.ndarray] = None,
    dtm_pixel_size_m: float = 1.0,
    x_origin_m: float = 0.0,
    y_origin_m: float = 0.0,
    burial_ratio: float = 0.25,
    min_exposed_m: float = 0.10,
) -> ShadowInversionResult:
    """Invert boulder height from orthorectified horizontal shadow length with DTM slope correction."""
    if shadow_len_m < 0.0:
        raise ValueError(f"shadow_len_m must be non-negative, got {shadow_len_m}")
    if not (0.5 < sun_el_deg <= 90.0):
        raise ValueError(f"sun_el_deg must be in (0.5, 90], got {sun_el_deg}")
    if not (0.0 <= burial_ratio <= 0.7):
        raise ValueError(f"burial_ratio must be in [0.0, 0.7], got {burial_ratio}")

    sh_az = shadow_azimuth_deg(sun_az_deg)
    ux, uy = shadow_direction_xy(sun_az_deg)
    x_tip = x_m + shadow_len_m * ux
    y_tip = y_m + shadow_len_m * uy

    if dtm is not None:
        z_base = sample_dtm_bilinear(dtm, x_m, y_m, dtm_pixel_size_m, x_origin_m, y_origin_m)
        z_tip = sample_dtm_bilinear(dtm, x_tip, y_tip, dtm_pixel_size_m, x_origin_m, y_origin_m)
        slope_deg = compute_local_slope_deg(dtm, x_m, y_m, dtm_pixel_size_m, x_origin_m, y_origin_m)
    else:
        z_base = 0.0
        z_tip = 0.0
        slope_deg = 0.0

    dz_slope = z_tip - z_base
    raw_exposed = shadow_len_m * math.tan(math.radians(sun_el_deg)) + dz_slope
    h_exposed = max(min_exposed_m, raw_exposed)
    h_total = h_exposed / (1.0 - burial_ratio)

    return ShadowInversionResult(
        h_exposed_m=h_exposed,
        h_total_m=h_total,
        z_base_m=z_base,
        z_tip_m=z_tip,
        dz_slope_m=dz_slope,
        local_slope_deg=slope_deg,
        x_tip_m=x_tip,
        y_tip_m=y_tip,
        shadow_az_deg=sh_az,
    )


def _extract_mask_polygons_local_m(
    mask: np.ndarray,
    pixel_size_m: float,
    x_origin_m: float,
    y_origin_m: float,
    min_area_m2: float = 64.0,
) -> list[list[tuple[float, float]]]:
    """Extract clean convex-hull polygons in Local Level Frame for each connected region of `mask`."""
    labeled, n_zones = ndimage.label(mask)
    if n_zones == 0:
        return []
    n_rows = mask.shape[0]
    px_area = pixel_size_m * pixel_size_m
    min_px = max(9, int(math.ceil(min_area_m2 / max(px_area, 1e-6))))
    polygons: list[list[tuple[float, float]]] = []

    for slc_idx, slc in enumerate(ndimage.find_objects(labeled), start=1):
        if slc is None:
            continue
        sub = labeled[slc] == slc_idx
        if int(sub.sum()) < min_px:
            continue
        # Boundary pixels only for fast convex hull
        eroded = ndimage.binary_erosion(sub)
        border = sub & (~eroded)
        br, bc = np.nonzero(border)
        if len(br) < 3:
            br, bc = np.nonzero(sub)
        rows = br.astype(np.float64) + slc[0].start
        cols = bc.astype(np.float64) + slc[1].start
        xs = x_origin_m + (cols + 0.5) * pixel_size_m
        ys = y_origin_m + (n_rows - (rows + 0.5)) * pixel_size_m
        pts = np.column_stack([xs, ys])
        try:
            hull = ConvexHull(pts)
            poly = [(round(float(pts[v, 0]), 3), round(float(pts[v, 1]), 3)) for v in hull.vertices]
            if len(poly) >= 3:
                polygons.append(poly)
        except Exception:
            # Degenerate collinear fallback -> padded bbox
            xmin, xmax = float(xs.min()), float(xs.max())
            ymin, ymax = float(ys.min()), float(ys.max())
            if xmax > xmin and ymax > ymin:
                polygons.append(
                    [
                        (round(xmin, 3), round(ymin, 3)),
                        (round(xmax, 3), round(ymin, 3)),
                        (round(xmax, 3), round(ymax, 3)),
                        (round(xmin, 3), round(ymax, 3)),
                    ]
                )
    return polygons


def segment_tar_megaripples_fft(
    ortho: np.ndarray,
    ortho_res_m: float = 0.25,
    x_origin_m: float = 0.0,
    y_origin_m: float = 0.0,
    wavelength_range_m: tuple[float, float] = (1.5, 8.0),
    window_size_m: float = 16.0,
    stride_m: float = 4.0,
    score_thresh: float = 0.20,
    min_zone_area_m2: float = 64.0,
) -> TarSegmentationResult:
    """Detect periodic eolian TAR megaripple fields via 2D windowed FFT directional coherence.

    For each overlapping Hann-windowed tile, evaluates three physical periodicity criteria in the
    TAR spatial-frequency annulus [1/wl_max, 1/wl_min]:
      1. Directional coherence R2 = |sum(P * exp(i*2*theta))| / sum(P) in [0, 1]
         (isolated boulders & isotropic noise yield R2 < 0.25; aligned TARs yield R2 ~ 0.5-0.95).
      2. Narrowband spectral peak concentration around (+/- k_peak, theta_peak).
      3. Fraction of high-pass terrain variance residing in the TAR wavelength band.

    Returns boolean `tar_mask`, continuous `tar_score_map`, dominant ripple wavelength [m],
    dominant ridge strike orientation [deg CW from North, 0..180), and Local Level polygons.
    """
    if ortho.ndim != 2:
        raise ValueError(f"Expected 2D grayscale HiRISE ortho array, got shape {ortho.shape}")
    wl_min, wl_max = wavelength_range_m
    if not (0.5 <= wl_min < wl_max <= 25.0):
        raise ValueError(f"Invalid wavelength_range_m: {wavelength_range_m}")

    img = np.asarray(ortho, dtype=np.float64)
    valid = np.isfinite(img)
    h_px, w_px = img.shape
    if not np.any(valid):
        empty_mask = np.zeros((h_px, w_px), dtype=bool)
        return TarSegmentationResult(
            tar_mask=empty_mask,
            tar_score_map=np.zeros((h_px, w_px), dtype=np.float64),
            tar_fraction=0.0,
            dominant_wavelength_m=None,
            dominant_orientation_deg=None,
            tar_polygons_local_m=[],
        )

    fill_val = float(np.median(img[valid]))
    img_clean = np.where(valid, img, fill_val)

    sigma_bg = max(8.0, (wl_max / max(ortho_res_m, 1e-3)) * 0.75)
    bg = ndimage.gaussian_filter(img_clean, sigma=sigma_bg, mode="nearest")
    hp = img_clean - bg
    global_var = float(np.var(hp[valid])) + 1e-12

    win = int(round(window_size_m / max(ortho_res_m, 1e-3)))
    win = max(16, min(win, h_px, w_px))
    if win % 2 == 1:
        win -= 1
    stride = max(4, int(round(stride_m / max(ortho_res_m, 1e-3))))

    hann = np.outer(np.hanning(win), np.hanning(win))
    freqs = np.fft.fftfreq(win, d=ortho_res_m)
    fx, fy = np.meshgrid(freqs, freqs)
    fr = np.hypot(fx, fy)
    # Wavevector azimuth CW from North: East = +fx, North = -fy
    theta = np.arctan2(fx, -fy)

    tar_band = (fr >= 1.0 / wl_max) & (fr <= 1.0 / wl_min)
    hf_band = (fr >= 1.0 / (wl_max * 1.5)) & (fr <= 1.0 / max(ortho_res_m * 2.5, 0.5))

    score_accum = np.zeros((h_px, w_px), dtype=np.float64)
    weight_accum = np.zeros((h_px, w_px), dtype=np.float64)
    wl_accum = np.zeros((h_px, w_px), dtype=np.float64)
    cos2_accum = np.zeros((h_px, w_px), dtype=np.float64)
    sin2_accum = np.zeros((h_px, w_px), dtype=np.float64)

    r_starts = list(range(0, max(1, h_px - win + 1), stride))
    if r_starts[-1] != h_px - win:
        r_starts.append(h_px - win)
    c_starts = list(range(0, max(1, w_px - win + 1), stride))
    if c_starts[-1] != w_px - win:
        c_starts.append(w_px - win)

    if np.any(tar_band):
        exp_2theta_band = np.exp(1j * 2.0 * theta[tar_band])
        for r0 in r_starts:
            for c0 in c_starts:
                patch = hp[r0 : r0 + win, c0 : c0 + win]
                p_var = float(np.var(patch))
                if p_var <= 0.15 * global_var:
                    weight_accum[r0 : r0 + win, c0 : c0 + win] += hann
                    continue

                p_win = (patch - float(np.mean(patch))) * hann
                power = np.abs(np.fft.fft2(p_win)) ** 2
                p_band = power[tar_band]
                e_band = float(p_band.sum()) + 1e-12
                e_all = float(power[hf_band].sum()) + 1e-12
                band_frac = e_band / e_all

                # Directional coherence R2 in [0, 1]
                r2_coh = float(np.abs(np.sum(p_band * exp_2theta_band)) / e_band)

                # Dominant wavevector peak inside TAR annulus
                idx_max = int(np.argmax(np.where(tar_band, power, -1.0)))
                kr, kc = divmod(idx_max, win)
                k0 = float(fr[kr, kc])
                th0 = float(theta[kr, kc])

                # Narrow 2D spectral peak concentration around (+/- k0, th0)
                ang_diff = 0.5 * np.abs(np.angle(np.exp(1j * 2.0 * (theta - th0))))
                near_peak = tar_band & (np.abs(fr - k0) <= 0.35 * k0) & (ang_diff <= math.radians(22.5))
                pk_conc = float(power[near_peak].sum()) / e_band

                tar_score = r2_coh * pk_conc * min(1.0, band_frac / 0.35)
                wl_m = 1.0 / max(k0, 1e-6)
                # Ridge crest strike is perpendicular to wavevector azimuth (modulo 180 deg)
                ridge_rad = (th0 + 0.5 * math.pi) % math.pi

                score_accum[r0 : r0 + win, c0 : c0 + win] += tar_score * hann
                weight_accum[r0 : r0 + win, c0 : c0 + win] += hann
                wl_accum[r0 : r0 + win, c0 : c0 + win] += tar_score * wl_m * hann
                cos2_accum[r0 : r0 + win, c0 : c0 + win] += tar_score * math.cos(2.0 * ridge_rad) * hann
                sin2_accum[r0 : r0 + win, c0 : c0 + win] += tar_score * math.sin(2.0 * ridge_rad) * hann

    tar_score_map = score_accum / np.maximum(weight_accum, 1e-12)
    raw_mask = valid & (tar_score_map >= score_thresh)

    # Clean isolated speckles & bridge tiny gaps within contiguous ripple sheets
    if np.any(raw_mask):
        clean_mask = ndimage.binary_closing(raw_mask, iterations=2)
        clean_mask = ndimage.binary_opening(clean_mask, iterations=1)
        # Drop sub-threshold tiny connected islands (< min_zone_area_m2)
        min_px = max(9, int(math.ceil(min_zone_area_m2 / max(ortho_res_m * ortho_res_m, 1e-6))))
        lbl, _ = ndimage.label(clean_mask)
        final_mask = np.zeros_like(clean_mask)
        for zid, slc in enumerate(ndimage.find_objects(lbl), start=1):
            if slc is None:
                continue
            sub = lbl[slc] == zid
            if int(sub.sum()) >= min_px:
                final_mask[slc] |= sub
    else:
        final_mask = raw_mask

    tar_fraction = float(final_mask.mean())
    if np.any(final_mask):
        w_sum = float(score_accum[final_mask].sum())
        dom_wl: Optional[float] = round(float(wl_accum[final_mask].sum() / max(w_sum, 1e-12)), 3)
        dom_orient: Optional[float] = round(
            (0.5 * math.degrees(math.atan2(float(sin2_accum[final_mask].sum()), float(cos2_accum[final_mask].sum()))))
            % 180.0,
            2,
        )
        polygons = _extract_mask_polygons_local_m(
            final_mask,
            pixel_size_m=ortho_res_m,
            x_origin_m=x_origin_m,
            y_origin_m=y_origin_m,
            min_area_m2=min_zone_area_m2,
        )
    else:
        dom_wl = None
        dom_orient = None
        polygons = []

    return TarSegmentationResult(
        tar_mask=final_mask,
        tar_score_map=tar_score_map,
        tar_fraction=round(tar_fraction, 5),
        dominant_wavelength_m=dom_wl,
        dominant_orientation_deg=dom_orient,
        tar_polygons_local_m=polygons,
    )


def _angular_diff_mod180(a_deg: float, b_deg: float) -> float:
    """Smallest undirected angle difference [0, 90] between two axial orientations mod 180 deg."""
    diff = abs((a_deg - b_deg) % 180.0)
    return min(diff, 180.0 - diff)


def detect_boulders_from_hirise_ortho(
    ortho: np.ndarray,
    sun_az_deg: float,
    sun_el_deg: float,
    site_id: str,
    ortho_res_m: float = 0.25,
    dtm: Optional[np.ndarray] = None,
    dtm_res_m: float = 1.0,
    x_origin_m: float = 0.0,
    y_origin_m: float = 0.0,
    sigma_bg_px: float = 12.0,
    shadow_z_thresh: float = 2.5,
    min_shadow_contrast: float = 0.12,
    min_shadow_px: int = 6,
    max_shadow_px: int = 4000,
    min_diameter_m: float = 0.50,
    max_height_m: float = 12.0,
    burial_ratio: float = 0.25,
    reject_craters: bool = True,
    morphology: BoulderMorphology = "angular_basalt",
    tar_mask: Optional[np.ndarray] = None,
    filter_ripples: bool = False,
    ripple_orientation_deg: Optional[float] = None,
    tar_overlap_thresh: float = 0.35,
    max_blob_aspect_ratio: float = 2.6,
) -> BoulderCatalog:
    """Vectorized shadow-blob detector converting a HiRISE ortho (+ optional DTM) to 3D boulders.

    When `filter_ripples=True` (or when an explicit `tar_mask` is supplied), suppresses false
    mega-boulders generated by linear TAR megaripple troughs via:
      1. Automatic 2D FFT `segment_tar_megaripples_fft()` mask overlap filtering (`>= tar_overlap_thresh`).
      2. Principal-axis elongation filtering (rejecting linear troughs with PCA aspect ratio
         `>= max_blob_aspect_ratio` and major axis `>= 2.5 m`, or ripple-strike-aligned troughs
         with aspect ratio `>= 1.8` and major axis `>= 3.0 m`).
    """
    if ortho.ndim != 2:
        raise ValueError(f"Expected 2D grayscale HiRISE ortho array, got shape {ortho.shape}")
    img = np.asarray(ortho, dtype=np.float64)
    valid = np.isfinite(img)
    if not np.any(valid):
        area_m2 = ortho.shape[0] * ortho.shape[1] * (ortho_res_m**2)
        return BoulderCatalog.from_boulders(site_id=site_id, boulders=[], area_m2=area_m2)

    fill_val = float(np.median(img[valid]))
    img_clean = np.where(valid, img, fill_val)

    active_tar_mask: Optional[np.ndarray] = None
    active_ripple_orient: Optional[float] = ripple_orientation_deg
    if filter_ripples:
        if tar_mask is not None:
            active_tar_mask = np.asarray(tar_mask, dtype=bool)
        else:
            tar_res = segment_tar_megaripples_fft(
                ortho=img_clean,
                ortho_res_m=ortho_res_m,
                x_origin_m=x_origin_m,
                y_origin_m=y_origin_m,
            )
            active_tar_mask = tar_res.tar_mask
            if active_ripple_orient is None:
                active_ripple_orient = tar_res.dominant_orientation_deg
    elif tar_mask is not None:
        active_tar_mask = np.asarray(tar_mask, dtype=bool)

    if active_tar_mask is not None and active_tar_mask.shape != img.shape:
        raise ValueError(
            f"tar_mask shape {active_tar_mask.shape} does not match ortho shape {img.shape}"
        )

    bg = ndimage.gaussian_filter(img_clean, sigma=sigma_bg_px, mode="nearest")
    resid = img_clean - bg
    med_r = float(np.median(resid[valid]))
    mad = float(np.median(np.abs(resid[valid] - med_r)))
    robust_std = max(1.4826 * mad, float(np.std(resid[valid])) * 0.25, 1e-6)

    shadow_mask = valid & (resid < (med_r - shadow_z_thresh * robust_std))
    labeled, _ = ndimage.label(shadow_mask)
    slices = ndimage.find_objects(labeled)

    n_rows, n_cols = img.shape
    ux, uy = shadow_direction_xy(sun_az_deg)
    sh_dcol, sh_drow = ux, -uy
    perp_dcol, perp_drow = -sh_drow, sh_dcol

    boulders: list[BoulderSpec] = []
    boulder_idx = 0

    for label_id, slc in enumerate(slices, start=1):
        if slc is None:
            continue
        sub = labeled[slc] == label_id
        n_px = int(sub.sum())
        if n_px < min_shadow_px or n_px > max_shadow_px:
            continue

        local_r, local_c = np.nonzero(sub)
        rows = local_r.astype(np.float64) + slc[0].start
        cols = local_c.astype(np.float64) + slc[1].start
        r_idx = rows.astype(int)
        c_idx = cols.astype(int)

        # TAR megaripple mask overlap check
        if active_tar_mask is not None:
            tar_overlap = float(active_tar_mask[r_idx, c_idx].mean())
            if tar_overlap >= tar_overlap_thresh:
                continue

        # Project blob pixels onto shadow axis and cross-shadow axis
        proj_sh = cols * sh_dcol + rows * sh_drow
        proj_perp = cols * perp_dcol + rows * perp_drow

        p_min, p_max = float(proj_sh.min()), float(proj_sh.max())
        q_min, q_max = float(proj_perp.min()), float(proj_perp.max())

        shadow_len_px = (p_max - p_min) + 1.0
        width_px = (q_max - q_min) + 1.0
        shadow_len_m = shadow_len_px * ortho_res_m
        width_m = width_px * ortho_res_m

        if width_m < min_diameter_m:
            continue

        # Per-blob linear trough / ridge-elongation filter when TAR filtering is enabled
        if filter_ripples and n_px >= 10:
            pts = np.column_stack([cols - float(cols.mean()), -(rows - float(rows.mean()))])
            cov = np.cov(pts.T)
            evals, evecs = np.linalg.eigh(cov)
            pca_aspect = math.sqrt(max(float(evals[1]), 1e-6) / max(float(evals[0]), 1e-6))
            v_maj = evecs[:, 1]
            maj_az_deg = math.degrees(math.atan2(float(v_maj[0]), float(v_maj[1]))) % 180.0
            major_extent_m = max(shadow_len_m, width_m)

            # Reject elongated linear ripple troughs (e.g. 6-16m wide ridges with aspect >> 2.6)
            if pca_aspect >= max_blob_aspect_ratio and major_extent_m >= 2.5:
                continue
            # Reject moderately elongated ridges aligned with the detected dominant TAR strike
            if (
                active_ripple_orient is not None
                and major_extent_m >= 3.0
                and pca_aspect >= 1.75
                and _angular_diff_mod180(maj_az_deg, active_ripple_orient) <= 28.0
            ):
                continue

        # Exact sunward boundary (p_min) and anti-sunward tip (p_max) in raster coordinates
        q_center = float(np.mean(proj_perp))
        edge_sun_col = p_min * sh_dcol + q_center * perp_dcol
        edge_sun_row = p_min * sh_drow + q_center * perp_drow
        edge_tip_col = p_max * sh_dcol + q_center * perp_dcol
        edge_tip_row = p_max * sh_drow + q_center * perp_drow

        boulder_row = edge_sun_row - 0.4 * width_px * sh_drow
        boulder_col = edge_sun_col - 0.4 * width_px * sh_dcol

        # Physical shadow darkness filter: reject low-contrast Gaussian background speckle
        mean_shadow_resid = float(np.mean(resid[r_idx, c_idx]))
        mean_shadow_val = float(np.mean(img_clean[r_idx, c_idx]))
        local_bg_val = float(np.mean(bg[r_idx, c_idx]))
        rel_contrast = (local_bg_val - mean_shadow_val) / max(abs(local_bg_val), 1e-6)
        if rel_contrast < min_shadow_contrast:
            continue

        # Crater rejection via sunward vs. anti-sunward illumination polarity strictly OUTSIDE shadow
        probe_step = 2.0
        sun_r = int(np.clip(round(edge_sun_row - probe_step * sh_drow), 0, n_rows - 1))
        sun_c = int(np.clip(round(edge_sun_col - probe_step * sh_dcol), 0, n_cols - 1))
        anti_r = int(np.clip(round(edge_tip_row + probe_step * sh_drow), 0, n_rows - 1))
        anti_c = int(np.clip(round(edge_tip_col + probe_step * sh_dcol), 0, n_cols - 1))

        def _patch_median(rc: int, cc: int) -> float:
            r0, r1 = max(0, rc - 1), min(n_rows, rc + 2)
            c0, c1 = max(0, cc - 1), min(n_cols, cc + 2)
            return float(np.median(img_clean[r0:r1, c0:c1]))

        sunward_val = _patch_median(sun_r, sun_c)
        antisun_val = _patch_median(anti_r, anti_c)

        polarity_thresh = max(2.0 * robust_std, 0.08 * max(abs(local_bg_val), 1e-6))
        if reject_craters and (antisun_val - sunward_val) > polarity_thresh:
            continue

        x_m, y_m = _rowcol_to_xy(boulder_row, boulder_col, n_rows, ortho_res_m, x_origin_m, y_origin_m)
        inv = invert_boulder_height_from_shadow(
            x_m=x_m,
            y_m=y_m,
            shadow_len_m=shadow_len_m,
            sun_az_deg=sun_az_deg,
            sun_el_deg=sun_el_deg,
            dtm=dtm,
            dtm_pixel_size_m=dtm_res_m,
            x_origin_m=x_origin_m,
            y_origin_m=y_origin_m,
            burial_ratio=burial_ratio,
        )

        if inv.h_total_m > max_height_m:
            continue

        shadow_snr = min(1.0, abs(mean_shadow_resid) / (4.0 * robust_std))
        polarity_bonus = 0.2 if sunward_val > antisun_val else 0.0
        confidence = float(np.clip(0.35 + 0.45 * shadow_snr + polarity_bonus, 0.1, 0.99))

        a_semi = max(0.25, 0.5 * width_m)
        b_semi = max(0.20, 0.42 * width_m)
        c_semi = max(0.05, 0.5 * inv.h_total_m)

        boulder_idx += 1
        boulders.append(
            BoulderSpec(
                boulder_id=f"{site_id}_b{boulder_idx:04d}",
                x_m=round(x_m, 4),
                y_m=round(y_m, 4),
                z_base_m=round(inv.z_base_m, 4),
                height_m=round(inv.h_total_m, 4),
                semi_axes_m=(round(a_semi, 4), round(b_semi, 4), round(c_semi, 4)),
                yaw_deg=round((shadow_azimuth_deg(sun_az_deg) + 90.0) % 360.0, 2),
                burial_ratio=burial_ratio,
                morphology=morphology,
                shadow_length_m=round(shadow_len_m, 4),
                local_slope_deg=round(inv.local_slope_deg, 2),
                confidence=round(confidence, 4),
                source="hirise_shadow",
            )
        )

    area_m2 = n_rows * n_cols * (ortho_res_m**2)
    return BoulderCatalog.from_boulders(site_id=site_id, boulders=boulders, area_m2=area_m2)


def _points_in_polygon(xs: np.ndarray, ys: np.ndarray, polygon: list[tuple[float, float]]) -> np.ndarray:
    """Vectorized ray-casting point-in-polygon check."""
    inside = np.zeros(xs.shape, dtype=bool)
    n = len(polygon)
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        intersect = ((yi > ys) != (yj > ys)) & (
            xs < (xj - xi) * (ys - yi) / ((yj - yi) + 1e-15) + xi
        )
        inside ^= intersect
        j = i
    return inside


def _polygon_area(polygon: list[tuple[float, float]]) -> float:
    x = np.array([p[0] for p in polygon], dtype=np.float64)
    y = np.array([p[1] for p in polygon], dtype=np.float64)
    return 0.5 * float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def generate_subresolution_clasts(
    site_id: str,
    region_polygon_m: list[tuple[float, float]],
    cfa_percent: float,
    d_range_m: tuple[float, float] = (0.08, 0.25),
    dtm: Optional[np.ndarray] = None,
    dtm_res_m: float = 1.0,
    x_origin_m: float = 0.0,
    y_origin_m: float = 0.0,
    seed: int = 42,
    max_clasts: int = 1500,
    burial_ratio: float = 0.35,
    morphology: BoulderMorphology = "subrounded_sedimentary",
) -> list[BoulderSpec]:
    """Generate deterministic Golombek & Rapp (1997) sub-resolution clasts inside a polygon."""
    if len(region_polygon_m) < 3:
        raise ValueError("region_polygon_m must contain at least 3 vertices")
    d_min, d_max = d_range_m
    if not (0.02 <= d_min < d_max <= 1.0):
        raise ValueError(f"Invalid sub-resolution diameter range: {d_range_m}")
    if cfa_percent <= 0.0:
        return []

    area_m2 = _polygon_area(region_polygon_m)
    if area_m2 <= 0.0:
        return []

    k = float(np.clip(cfa_percent / 100.0, 0.005, 0.40))
    q = 1.79 + 0.152 / k
    target_frac_area = k * (math.exp(-q * d_min) - math.exp(-q * d_max))
    target_clast_area_m2 = target_frac_area * area_m2

    rng = np.random.default_rng(seed)
    poly_arr = np.asarray(region_polygon_m, dtype=np.float64)
    xmin, ymin = float(poly_arr[:, 0].min()), float(poly_arr[:, 1].min())
    xmax, ymax = float(poly_arr[:, 0].max()), float(poly_arr[:, 1].max())

    e_min = math.exp(-q * d_min)
    e_max = math.exp(-q * d_max)

    clasts: list[BoulderSpec] = []
    acc_area = 0.0
    attempts = 0
    max_attempts = max_clasts * 20

    while acc_area < target_clast_area_m2 and len(clasts) < max_clasts and attempts < max_attempts:
        batch = min(256, max_clasts - len(clasts) + 32)
        xs = rng.uniform(xmin, xmax, size=batch)
        ys = rng.uniform(ymin, ymax, size=batch)
        attempts += batch
        mask = _points_in_polygon(xs, ys, region_polygon_m)
        for x_val, y_val in zip(xs[mask], ys[mask]):
            u = float(rng.random())
            diam = -math.log(e_min - u * (e_min - e_max)) / q
            aspect = float(rng.uniform(0.65, 1.0))
            a_semi = 0.5 * diam
            b_semi = 0.5 * diam * aspect
            h_exposed = diam * float(rng.uniform(0.35, 0.60))
            h_total = h_exposed / (1.0 - burial_ratio)
            z_base = (
                sample_dtm_bilinear(dtm, float(x_val), float(y_val), dtm_res_m, x_origin_m, y_origin_m)
                if dtm is not None
                else 0.0
            )
            slope_deg = (
                compute_local_slope_deg(dtm, float(x_val), float(y_val), dtm_res_m, x_origin_m, y_origin_m)
                if dtm is not None
                else 0.0
            )
            clasts.append(
                BoulderSpec(
                    boulder_id=f"{site_id}_clast{len(clasts) + 1:04d}",
                    x_m=round(float(x_val), 4),
                    y_m=round(float(y_val), 4),
                    z_base_m=round(z_base, 4),
                    height_m=round(h_total, 4),
                    semi_axes_m=(round(a_semi, 4), round(b_semi, 4), round(0.5 * h_total, 4)),
                    yaw_deg=round(float(rng.uniform(0.0, 360.0)), 2),
                    burial_ratio=burial_ratio,
                    morphology=morphology,
                    shadow_length_m=0.0,
                    local_slope_deg=round(slope_deg, 2),
                    confidence=0.5,
                    source="procedural_subres",
                )
            )
            acc_area += math.pi * a_semi * b_semi
            if acc_area >= target_clast_area_m2 or len(clasts) >= max_clasts:
                break

    return clasts
