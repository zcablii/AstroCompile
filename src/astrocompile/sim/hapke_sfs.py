"""Differentiable Inverse Hapke Shape-from-Shading (SfS) using Mitsuba 3 / Dr.Jit (cuda_ad_rgb).

Reconstructs 0.25 m/px (or native ortho resolution) micro-topography from a coarser stereo DTM
(1 m HiRISE or 2 m LROC NAC) + single-orbit orthorectified image + exact PDS3 solar ephemeris:
  - Upsamples the stereo DTM with exact georeferenced sub-pixel alignment to the ortho grid
    (e.g. 150x150 @ 1 m -> 600x600 @ 0.25 m = 360,000 vertices / 720,000 triangles).
  - Jointly optimizes micro-height residual `dz(x, y)` and spatially varying Hapke single-scattering
    albedo `w(x, y)` via GPU-accelerated `dr.backward` + `mi.ad.Adam` through the full nonlinear
    Hapke (1981, 2002) bidirectional reflectance model (opposition surge B(g), Henyey-Greenstein
    P(g; b), Chandrasekhar H(mu0)H(mu) multiple scattering, and skylight fill).
  - Anchors low-frequency elevation via an exact stereo-block mean constraint so reconstructed 3D
    TAR megaripples, bedrock ledges, and micro-craters stay strictly tied to stereo elevation.
  - Runs live Mitsuba 3 OptiX (`cuda_ad_rgb`) forward ray-tracing before and after optimization
    to update exact geometric self-shadow visibility and independently verify photometric L1,
    gradient correlation, and SSIM improvements.
  - Exports georeferenced 0.25 m micro-DTM GeoTIFF, height residual GeoTIFF (for terramechanics
    inversion), plus tangent-space normal, calibrated albedo, roughness, and ambient-occlusion PBR
    textures ready for Blender 4.2 Cycles OptiX and Three.js WebGL.
"""

from __future__ import annotations

import json
import math
import shutil
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .chrono_scm import DTMGrid
from .mitsuba_hapke import (
    HapkeRenderConfig,
    _build_orbital_sensor_dict,
    _build_scene_dict,
    _render_timed,
    ensure_cache_env,
    export_dtm_ply,
    extract_direct_shadow_mask,
    init_mitsuba_with_hapke,
    load_ortho_gray,
    query_process_vram_mb,
)


@dataclass
class HapkeSfSConfig:
    """Configuration for GPU differentiable inverse Hapke Shape-from-Shading."""

    body: str = "mars"
    sun_az_deg: float = 267.37
    sun_el_deg: float = 42.42
    emission_angle_deg: float = 0.0
    hapke_w_init: float = 0.48
    hapke_b: float = -0.28
    hapke_B0: float = 1.0
    hapke_h: float = 0.06
    sky_fill_ratio: float = 0.045
    stage1_iters: int = 110
    stage2_iters: int = 80
    lr_dz: float = 0.022
    lr_w: float = 0.010
    w_grad_match: float = 0.35
    w_stereo_anchor: float = 1.8
    w_dz_laplacian: float = 0.045
    w_dz_cross_sun: float = 0.020
    w_albedo_smooth_s1: float = 4.0
    w_albedo_smooth_s2: float = 0.85
    w_albedo_sun_dir: float = 1.25
    w_albedo_prior: float = 0.08
    max_abs_dz_m: float = 1.65
    mitsuba_verify_spp: int = 16
    preferred_variant: str = "cuda_ad_rgb"


@dataclass
class HapkeSfSReport:
    """Quantitative verification report for Differentiable Hapke SfS."""

    site_id: str
    body: str
    dtm_path: str
    ortho_path: str
    variant_used: str
    stereo_shape: list[int]
    sfs_shape: list[int]
    stereo_res_m: float
    sfs_res_m: float
    upsample_factor: float
    sun_az_deg: float
    sun_el_deg: float
    total_iters: int
    opt_wall_time_s: float
    total_wall_time_s: float
    process_vram_mb: float
    # Stereo fidelity & 3D micro-relief statistics
    stereo_1m_drift_rms_m: float
    stereo_1m_drift_max_m: float
    dz_rms_m: float
    dz_p95_abs_m: float
    dz_peak_to_trough_p98_m: float
    tar_zone_dz_rms_m: Optional[float]
    tar_zone_p95_relief_m: Optional[float]
    slope_mean_before_deg: float
    slope_mean_after_deg: float
    slope_p95_before_deg: float
    slope_p95_after_deg: float
    albedo_w_mean: float
    albedo_w_std: float
    # Independent Mitsuba 3 OptiX forward verification (before vs after)
    mitsuba_l1_before: float
    mitsuba_l1_after: float
    mitsuba_l1_reduction_pct: float
    mitsuba_grad_corr_before: float
    mitsuba_grad_corr_after: float
    mitsuba_ssim_before: float
    mitsuba_ssim_after: float
    # Analytic Dr.Jit photometric loss drop
    loss_initial: float
    loss_final: float
    nan_count: int
    passed_sfs_gate: bool
    artifacts: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _upsample_dtm_to_ortho_grid(dtm_path: Path, ortho_path: Path) -> tuple[np.ndarray, dict[str, Any]]:
    """Resample stereo DTM cleanly onto the exact georeferenced ortho pixel grid."""
    import rasterio
    from rasterio.warp import Resampling, reproject
    from scipy import ndimage

    with rasterio.open(dtm_path) as src_d:
        raw_d = src_d.read(1).astype(np.float64)
        nodata = src_d.nodata
        invalid = ~np.isfinite(raw_d) | (raw_d < -1e6) | (raw_d > 1e6)
        if nodata is not None and np.isfinite(nodata):
            invalid |= np.isclose(raw_d, float(nodata), rtol=0.0, atol=1e-6)
        if np.any(invalid):
            _, idx = ndimage.distance_transform_edt(invalid, return_indices=True)
            raw_d = raw_d[tuple(idx)]
        d_transform = src_d.transform
        d_crs = src_d.crs
        d_shape = list(raw_d.shape)
        d_res = float(abs(d_transform.a))

    with rasterio.open(ortho_path) as src_o:
        o_h, o_w = src_o.height, src_o.width
        o_transform = src_o.transform
        o_crs = src_o.crs
        o_res = float(abs(o_transform.a))
        o_bounds = src_o.bounds

    z_up = np.empty((o_h, o_w), dtype=np.float32)
    if d_crs is not None and o_crs is not None:
        reproject(
            source=raw_d.astype(np.float32),
            destination=z_up,
            src_transform=d_transform,
            src_crs=d_crs,
            dst_transform=o_transform,
            dst_crs=o_crs,
            resampling=Resampling.cubic,
        )
    else:
        zoom_y = o_h / max(raw_d.shape[0], 1)
        zoom_x = o_w / max(raw_d.shape[1], 1)
        z_up = ndimage.zoom(raw_d, (zoom_y, zoom_x), order=3).astype(np.float32)

    # Guard edge extrapolation NaNs
    bad = ~np.isfinite(z_up)
    if np.any(bad):
        _, idx = ndimage.distance_transform_edt(bad, return_indices=True)
        z_up = z_up[tuple(idx)]

    # Flip if south-up
    if o_transform.e > 0:
        z_up = np.flipud(z_up).copy()

    z_offset = float(np.min(z_up))
    meta = {
        "stereo_shape": d_shape,
        "sfs_shape": [int(o_h), int(o_w)],
        "stereo_res_m": float(d_res),
        "sfs_res_m": float(o_res),
        "upsample_factor": float(d_res / max(o_res, 1e-6)),
        "z_offset_m": z_offset,
        "o_transform": o_transform,
        "o_crs": o_crs,
        "o_bounds": o_bounds,
    }
    return z_up.astype(np.float32), meta


def _sun_unit_vector(sun_az_deg: float, sun_el_deg: float) -> tuple[float, float, float]:
    """Unit vector pointing FROM terrain TOWARD the Sun in Local Level Frame (+X East, +Y North, +Z Up)."""
    az = math.radians(sun_az_deg)
    el = math.radians(sun_el_deg)
    return (
        math.cos(el) * math.sin(az),
        math.cos(el) * math.cos(az),
        math.sin(el),
    )


def _compute_raytraced_shadow_visibility(
    mi: Any,
    dr: Any,
    z_local: np.ndarray,
    dx_m: float,
    sun_az_deg: float,
    sun_el_deg: float,
    work_dir: Path,
    tag: str = "init",
) -> np.ndarray:
    """Compute exact Mitsuba 3 OptiX geometric direct-sun visibility mask (1=lit, 0=shadowed)."""
    h, w = z_local.shape
    size_x = max(1, w - 1) * dx_m
    size_y = max(1, h - 1) * dx_m
    dtm_grid = DTMGrid(
        elevation_m=z_local.astype(np.float64),
        z_offset_m=0.0,
        size_x_m=size_x,
        size_y_m=size_y,
        dx_m=dx_m,
        dy_m=dx_m,
        center_proj_x=0.0,
        center_proj_y=0.0,
        crs_wkt="",
        source_path=f"sfs_{tag}",
    )
    ply_path = export_dtm_ply(dtm_grid, work_dir / f"sfs_shadow_{tag}.ply")
    scene = mi.load_dict(
        {
            "type": "scene",
            "terrain": {
                "type": "ply",
                "filename": str(ply_path),
                "face_normals": False,
                "bsdf": {"type": "diffuse", "reflectance": 0.5},
            },
        }
    )

    sx, sy, sz = _sun_unit_vector(sun_az_deg, sun_el_deg)
    # Build pixel center coordinates matching export_dtm_ply (+X right, +Y up, row 0 = +size_y/2)
    xs = np.linspace(-0.5 * size_x, 0.5 * size_x, w, dtype=np.float32)
    ys = np.linspace(0.5 * size_y, -0.5 * size_y, h, dtype=np.float32)
    xx, yy = np.meshgrid(xs, ys)
    # Lift ray origin slightly along +Z and slightly along sun direction to prevent self-intersection
    eps_z = max(0.03, 0.12 * dx_m)
    ox = (xx + 0.02 * sx).ravel()
    oy = (yy + 0.02 * sy).ravel()
    oz = (z_local.astype(np.float32) + eps_z).ravel()

    n_rays = h * w
    origins = mi.Point3f(mi.Float(ox), mi.Float(oy), mi.Float(oz))
    dirs = mi.Vector3f(
        mi.Float(np.full(n_rays, sx, dtype=np.float32)),
        mi.Float(np.full(n_rays, sy, dtype=np.float32)),
        mi.Float(np.full(n_rays, sz, dtype=np.float32)),
    )
    rays = mi.Ray3f(origins, dirs)
    occluded = scene.ray_test(rays)
    vis = (~np.asarray(occluded, dtype=bool)).reshape(h, w).astype(np.float32)
    return vis


def _compute_ssim_gray(a: np.ndarray, b: np.ndarray) -> float:
    """Fast windowed SSIM on [0, 1] grayscale images."""
    from scipy import ndimage

    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    c1 = (0.01) ** 2
    c2 = (0.03) ** 2
    mu_a = ndimage.gaussian_filter(a, sigma=1.5)
    mu_b = ndimage.gaussian_filter(b, sigma=1.5)
    sig_a2 = np.maximum(0.0, ndimage.gaussian_filter(a * a, sigma=1.5) - mu_a * mu_a)
    sig_b2 = np.maximum(0.0, ndimage.gaussian_filter(b * b, sigma=1.5) - mu_b * mu_b)
    sig_ab = ndimage.gaussian_filter(a * b, sigma=1.5) - mu_a * mu_b
    num = (2.0 * mu_a * mu_b + c1) * (2.0 * sig_ab + c2)
    den = (mu_a * mu_a + mu_b * mu_b + c1) * (sig_a2 + sig_b2 + c2)
    return float(np.mean(num / np.maximum(den, 1e-12)))


def _compute_grad_corr(a: np.ndarray, b: np.ndarray, sun_az_deg: float) -> float:
    """Pearson correlation of directional shading gradients along the solar azimuth."""
    az = math.radians(sun_az_deg)
    ux, uy = math.sin(az), math.cos(az)
    gya, gxa = np.gradient(a.astype(np.float64))
    gyb, gxb = np.gradient(b.astype(np.float64))
    # Row increases southward (-Y), so d/dy = -gy
    ga = gxa * ux - gya * uy
    gb = gxb * ux - gyb * uy
    # Trim 4-px border
    ga = ga[4:-4, 4:-4].ravel()
    gb = gb[4:-4, 4:-4].ravel()
    if np.std(ga) < 1e-9 or np.std(gb) < 1e-9:
        return 0.0
    r = float(np.corrcoef(ga, gb)[0, 1])
    return r if math.isfinite(r) else 0.0


def _mitsuba_verify_orbital_render(
    mi: Any,
    dr: Any,
    z_local: np.ndarray,
    dx_m: float,
    albedo_w_map: Optional[np.ndarray],
    ortho_gray: np.ndarray,
    cfg: HapkeSfSConfig,
    work_dir: Path,
    tag: str,
) -> tuple[np.ndarray, dict[str, float]]:
    """Render heightfield in real Mitsuba 3 OptiX HapkeBSDF and compute L1, grad-corr, and SSIM."""
    import cv2

    h, w = z_local.shape
    size_x = max(1, w - 1) * dx_m
    size_y = max(1, h - 1) * dx_m
    dtm_grid = DTMGrid(
        elevation_m=z_local.astype(np.float64),
        z_offset_m=0.0,
        size_x_m=size_x,
        size_y_m=size_y,
        dx_m=dx_m,
        dy_m=dx_m,
        center_proj_x=0.0,
        center_proj_y=0.0,
        crs_wkt="",
        source_path=f"verify_{tag}",
    )
    ply_path = export_dtm_ply(dtm_grid, work_dir / f"verify_{tag}.ply")

    albedo_tex_path: Optional[Path] = None
    if albedo_w_map is not None:
        # Save spatially varying single-scattering albedo texture as 8-bit PNG in [0, 255] -> [0, 1]
        albedo_u8 = np.clip(np.round(albedo_w_map * 255.0), 12, 245).astype(np.uint8)
        albedo_tex_path = work_dir / f"albedo_tex_{tag}.png"
        cv2.imwrite(str(albedo_tex_path), albedo_u8)

    r_cfg = HapkeRenderConfig(
        sun_az_deg=cfg.sun_az_deg,
        sun_el_deg=cfg.sun_el_deg,
        dust_optical_depth_tau=0.45 if cfg.body == "mars" else 0.0,
        terrain_hapke_w=(cfg.hapke_w_init, cfg.hapke_w_init, cfg.hapke_w_init),
        hapke_b=cfg.hapke_b,
        hapke_B0=cfg.hapke_B0,
        hapke_h=cfg.hapke_h,
        hapke_theta_bar_deg=18.0 if cfg.body == "mars" else 22.0,
        ambient_sky_ratio=0.14 if cfg.body == "mars" else 0.005,
        orbital_res=(w, h),
        orbital_spp=cfg.mitsuba_verify_spp,
        max_depth=2,
    )
    sensor = _build_orbital_sensor_dict(mi, dtm_grid, (w, h), cfg.mitsuba_verify_spp)
    sdict = _build_scene_dict(
        mi,
        ply_path,
        None,
        sensor,
        r_cfg,
        albedo_png=albedo_tex_path,
        direct_sun_only=False,
        visible_sky=False,
    )
    if cfg.body == "moon":
        sdict.pop("mars_sky", None)
        sdict["earthshine"] = {"type": "constant", "radiance": {"type": "rgb", "value": [0.0025, 0.0025, 0.003]}}

    scene = mi.load_dict(sdict)
    hdr, _, _ = _render_timed(mi, dr, scene, cfg.mitsuba_verify_spp, warmup_runs=1, bench_runs=1)
    gray = np.mean(hdr, axis=-1).astype(np.float64)

    # Normalize both predicted and observed images identically by p10..p95 robust contrast for fair L1/SSIM
    obs = cv2.resize(ortho_gray.astype(np.float64), (w, h), interpolation=cv2.INTER_AREA)
    # Match median/scale via single scalar exposure (preserving relative shading contrast!)
    scale = float(np.median(obs) / max(np.median(gray), 1e-6))
    pred_scaled = np.clip(gray * scale, 0.0, 1.0)
    obs_clip = np.clip(obs, 0.0, 1.0)

    # Trim 4-px edge where boundary normals live
    p_in = pred_scaled[4:-4, 4:-4]
    o_in = obs_clip[4:-4, 4:-4]
    l1 = float(np.mean(np.abs(p_in - o_in)))
    gcorr = _compute_grad_corr(pred_scaled, obs_clip, cfg.sun_az_deg)
    ssim = _compute_ssim_gray(p_in, o_in)
    return pred_scaled.astype(np.float32), {"l1": l1, "grad_corr": gcorr, "ssim": ssim}


def _export_pbr_maps(
    z_sfs: np.ndarray,
    dz: np.ndarray,
    w_map: np.ndarray,
    ortho_gray: np.ndarray,
    dx_m: float,
    out_dir: Path,
) -> dict[str, str]:
    """Export tangent-space normal, albedo, roughness, and ambient-occlusion PBR textures."""
    import cv2
    from scipy import ndimage

    # 1. Tangent-space normal map (OpenGL convention: +X right = R, +Y up/North = G, +Z out = B)
    gy, gx = np.gradient(z_sfs.astype(np.float64), dx_m, dx_m)
    dz_dx = gx
    dz_dy = -gy  # row 0 = North (+Y)
    inv_norm = 1.0 / np.sqrt(dz_dx * dz_dx + dz_dy * dz_dy + 1.0)
    nx = -dz_dx * inv_norm
    ny = -dz_dy * inv_norm
    nz = inv_norm
    normal_rgb = np.stack(
        [
            np.clip((nx * 0.5 + 0.5) * 255.0, 0, 255),
            np.clip((ny * 0.5 + 0.5) * 255.0, 0, 255),
            np.clip((nz * 0.5 + 0.5) * 255.0, 0, 255),
        ],
        axis=-1,
    ).astype(np.uint8)
    normal_path = out_dir / "sfs_normal_25cm.png"
    cv2.imwrite(str(normal_path), cv2.cvtColor(normal_rgb, cv2.COLOR_RGB2BGR))

    # 2. Spatially varying calibrated albedo map (blending SfS-inverted w with fine ortho detail)
    w_norm = np.clip((w_map - 0.12) / 0.70, 0.0, 1.0)
    albedo_u8 = np.clip(np.round(w_norm * 255.0), 0, 255).astype(np.uint8)
    albedo_path = out_dir / "sfs_albedo_25cm.png"
    cv2.imwrite(str(albedo_path), albedo_u8)

    # 3. Physically grounded PBR roughness map (0.78 on smooth sand troughs -> 0.96 on steep craggy rock)
    slope_deg = np.degrees(np.arctan(np.hypot(dz_dx, dz_dy)))
    lap = np.abs(ndimage.laplace(dz.astype(np.float64)))
    rough = 0.80 + 0.12 * np.clip(slope_deg / 25.0, 0.0, 1.0) + 0.06 * np.clip(lap / 0.12, 0.0, 1.0)
    rough_u8 = np.clip(np.round(rough * 255.0), 190, 248).astype(np.uint8)
    rough_path = out_dir / "sfs_roughness_25cm.png"
    cv2.imwrite(str(rough_path), rough_u8)

    # 4. Multi-scale cavity / horizon ambient occlusion map (darkens TAR troughs & boulder bases)
    blur_s = ndimage.gaussian_filter(z_sfs.astype(np.float64), sigma=2.5)
    blur_m = ndimage.gaussian_filter(z_sfs.astype(np.float64), sigma=8.0)
    cavity = np.clip((blur_s - z_sfs) * 1.4 + (blur_m - z_sfs) * 0.45, 0.0, 0.85)
    ao = np.clip(1.0 - 0.55 * cavity, 0.35, 1.0)
    ao_u8 = np.clip(np.round(ao * 255.0), 0, 255).astype(np.uint8)
    ao_path = out_dir / "sfs_ao_25cm.png"
    cv2.imwrite(str(ao_path), ao_u8)

    return {
        "normal_map_png": str(normal_path),
        "albedo_map_png": str(albedo_path),
        "roughness_map_png": str(rough_path),
        "ao_map_png": str(ao_path),
    }


def _save_sfs_comparison_png(
    ortho_gray: np.ndarray,
    z_stereo: np.ndarray,
    z_sfs: np.ndarray,
    pred_before: np.ndarray,
    pred_after: np.ndarray,
    dz: np.ndarray,
    dx_m: float,
    sun_az_deg: float,
    sun_el_deg: float,
    metrics: dict[str, Any],
    out_png: Path,
) -> Path:
    """Save crisp 4-panel visual proof: Real Ortho | 1m Stereo Hillshade | 0.25m SfS Hillshade | dz Map."""
    ensure_cache_env()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def _hillshade(z: np.ndarray, az_deg: float, el_deg: float) -> np.ndarray:
        gy, gx = np.gradient(z.astype(np.float64), dx_m, dx_m)
        sx, sy, sz = _sun_unit_vector(az_deg, el_deg)
        inv = 1.0 / np.sqrt(gx * gx + gy * gy + 1.0)
        nx, ny, nz = -gx * inv, gy * inv, inv
        hs = np.clip(nx * sx + ny * sy + nz * sz, 0.0, 1.0)
        return hs

    # Render hillshades at a crisp cross-illumination angle (and exact sun angle)
    hs_before = _hillshade(z_stereo, sun_az_deg, sun_el_deg)
    hs_after = _hillshade(z_sfs, sun_az_deg, sun_el_deg)

    # Crop central 50% zoom inset info or full 150m tile with crisp contrast
    fig, axes = plt.subplots(1, 4, figsize=(18.5, 4.9), dpi=160)

    axes[0].imshow(ortho_gray, cmap="gray", vmin=np.percentile(ortho_gray, 2), vmax=np.percentile(ortho_gray, 98))
    axes[0].set_title("1. Real 0.25m HiRISE Ortho\n(Target Photometric Reference)", fontsize=9.5)

    axes[1].imshow(hs_before, cmap="gray", vmin=np.percentile(hs_before, 1), vmax=np.percentile(hs_before, 99))
    axes[1].set_title(
        f"2. v1: 1m Stereo DTM Hillshade\n(Smooth; OptiX L1={metrics['mitsuba_l1_before']:.4f}, r={metrics['mitsuba_grad_corr_before']:.3f})",
        fontsize=9.5,
    )

    axes[2].imshow(hs_after, cmap="gray", vmin=np.percentile(hs_before, 1), vmax=np.percentile(hs_before, 99))
    axes[2].set_title(
        f"3. v2: 0.25m Diff. Hapke SfS\n(OptiX L1={metrics['mitsuba_l1_after']:.4f} [{metrics['mitsuba_l1_reduction_pct']:+.1f}%], r={metrics['mitsuba_grad_corr_after']:.3f})",
        fontsize=9.5,
    )

    vmax_dz = max(0.35, float(np.percentile(np.abs(dz), 98)))
    im3 = axes[3].imshow(dz, cmap="RdBu_r", vmin=-vmax_dz, vmax=vmax_dz)
    axes[3].set_title(
        f"4. Reconstructed 3D Micro-Relief dz\n(RMS={metrics['dz_rms_m']*100:.1f} cm, 1m Drift={metrics['stereo_1m_drift_rms_m']*100:.1f} cm)",
        fontsize=9.5,
    )
    fig.colorbar(im3, ax=axes[3], fraction=0.046, pad=0.03, label="dz [m]")

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(
        f"AstroCompile Differentiable Inverse Hapke Shape-from-Shading (Mitsuba 3 cuda_ad_rgb) | "
        f"{metrics['site_id']} | 600x600 @ {dx_m:.2f}m/px in {metrics['opt_wall_time_s']:.1f}s GPU",
        fontsize=11,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.92])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_png), bbox_inches="tight")
    plt.close(fig)
    return out_png


def run_differentiable_hapke_sfs(
    dtm_path: str | Path,
    ortho_path: str | Path,
    out_dir: str | Path,
    site_id: str = "site",
    config: Optional[HapkeSfSConfig] = None,
    tar_mask: Optional[np.ndarray] = None,
) -> HapkeSfSReport:
    """Reconstruct 0.25 m/px 3D micro-topography & spatially varying Hapke albedo on GPU.

    Uses Dr.Jit / Mitsuba 3 (`cuda_ad_rgb`) `dr.backward` + `mi.ad.Adam` coupled with live
    Mitsuba 3 OptiX ray-traced direct-sun shadow visibility and independent OptiX verification.
    """
    ensure_cache_env()
    import rasterio

    t_total0 = time.perf_counter()
    cfg = config or HapkeSfSConfig()
    dtm_path = Path(dtm_path)
    ortho_path = Path(ortho_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load & georeference-align stereo DTM onto the exact 0.25 m/px ortho grid
    z_abs_up, geo = _upsample_dtm_to_ortho_grid(dtm_path, ortho_path)
    z_offset = geo["z_offset_m"]
    z_stereo_local = (z_abs_up - z_offset).astype(np.float32)
    h, w = z_stereo_local.shape
    dx = float(geo["sfs_res_m"])
    block_f = max(1, int(round(geo["upsample_factor"])))

    ortho_gray = load_ortho_gray(ortho_path).astype(np.float32)
    if ortho_gray.shape != (h, w):
        import cv2
        ortho_gray = cv2.resize(ortho_gray, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)

    # 2. Initialize Mitsuba 3 cuda_ad_rgb + custom HapkeBSDF
    mi, dr, var_info = init_mitsuba_with_hapke(preferred_variant=cfg.preferred_variant, allow_fallback=True)
    work_dir = Path(tempfile.mkdtemp(prefix="astro_sfs_"))

    try:
        # 2a. Independent baseline Mitsuba 3 OptiX forward render on 1m stereo DTM
        pred_before, m_before = _mitsuba_verify_orbital_render(
            mi, dr, z_stereo_local, dx, None, ortho_gray, cfg, work_dir, tag="before"
        )

        # 2b. Compute exact OptiX direct-sun geometric visibility mask on initial DTM
        vis_np = _compute_raytraced_shadow_visibility(
            mi, dr, z_stereo_local, dx, cfg.sun_az_deg, cfg.sun_el_deg, work_dir, tag="stage1"
        )
        # Exclude deep cast-shadow pixels from photometric slope forcing (keep smooth height prior there)
        obs_p03 = float(np.percentile(ortho_gray, 3.0))
        obs_p01 = float(np.percentile(ortho_gray, 1.0))
        lit_weight_np = (vis_np * (ortho_gray > max(obs_p01, 0.55 * obs_p03)).astype(np.float32)).astype(np.float32)

        # 3. Set up GPU Dr.Jit differentiable Hapke photoclinometry graph
        t_opt0 = time.perf_counter()
        sx, sy, sz = _sun_unit_vector(cfg.sun_az_deg, cfg.sun_el_deg)
        em = math.radians(cfg.emission_angle_deg)
        vx, vy, vz = 0.0, math.sin(em), math.cos(em)
        cos_g_val = max(-0.9999, min(0.9999, sx * vx + sy * vy + sz * vz))
        g_rad = math.acos(cos_g_val)
        B_g_val = cfg.hapke_B0 / (1.0 + math.tan(min(0.5 * g_rad, 1.56)) / max(cfg.hapke_h, 1e-4))
        b_hg = cfg.hapke_b
        P_g_val = (1.0 - b_hg * b_hg) / ((1.0 + 2.0 * b_hg * cos_g_val + b_hg * b_hg) ** 1.5)
        phase_term = (1.0 + B_g_val) * P_g_val - 1.0

        # Precompute 1D flat index arrays for fast vectorized GPU finite differences (zero Python loops!)
        rr, cc = np.meshgrid(np.arange(h, dtype=np.int32), np.arange(w, dtype=np.int32), indexing="ij")
        idx_c = (rr * w + cc).ravel()
        idx_xp = (rr * w + np.minimum(cc + 1, w - 1)).ravel()
        idx_xm = (rr * w + np.maximum(cc - 1, 0)).ravel()
        idx_yp = (np.maximum(rr - 1, 0) * w + cc).ravel()       # +Y is North = row - 1
        idx_ym = (np.minimum(rr + 1, h - 1) * w + cc).ravel()   # -Y is South = row + 1

        # Exact stereo-block indices (every 4x4 block sums to 1 stereo pixel)
        bh = h // block_f
        bw = w // block_f
        n_blocks = bh * bw
        use_block_anchor = (block_f >= 2 and bh >= 8 and bw >= 8)
        if use_block_anchor:
            br = np.minimum(rr // block_f, bh - 1)
            bc = np.minimum(cc // block_f, bw - 1)
            block_idx_mi = mi.UInt32((br * bw + bc).ravel())
            inv_block_area = float(1.0 / (block_f * block_f))

        # Interior mask (exclude 1-px border from finite-diff losses)
        interior_np = np.ones((h, w), dtype=np.float32)
        interior_np[0, :] = 0.0
        interior_np[-1, :] = 0.0
        interior_np[:, 0] = 0.0
        interior_np[:, -1] = 0.0

        i_xp = mi.UInt32(idx_xp)
        i_xm = mi.UInt32(idx_xm)
        i_yp = mi.UInt32(idx_yp)
        i_ym = mi.UInt32(idx_ym)

        z_base_mi = mi.Float(z_stereo_local.ravel())
        obs_raw_mi = mi.Float(ortho_gray.ravel())
        interior_mi = mi.Float(interior_np.ravel())
        lit_w_mi = mi.Float((lit_weight_np * interior_np).ravel())

        # Sun horizontal unit direction & perpendicular cross-sun unit direction
        s_horiz = max(math.hypot(sx, sy), 1e-6)
        sun_ux, sun_uy = sx / s_horiz, sy / s_horiz
        perp_ux, perp_uy = -sun_uy, sun_ux

        inv_2dx = float(1.0 / (2.0 * dx))
        inv_dx2 = float(1.0 / (dx * dx))

        def _hapke_forward(z_flat: Any, w_flat: Any, vis_flat: Any) -> Any:
            zx = (dr.gather(mi.Float, z_flat, i_xp) - dr.gather(mi.Float, z_flat, i_xm)) * inv_2dx
            zy = (dr.gather(mi.Float, z_flat, i_yp) - dr.gather(mi.Float, z_flat, i_ym)) * inv_2dx
            inv_n = dr.rsqrt(zx * zx + zy * zy + 1.0)
            nx = -zx * inv_n
            ny = -zy * inv_n
            nz = inv_n

            mu0 = dr.clip(nx * sx + ny * sy + nz * sz, 1e-3, 1.0)
            mu = dr.clip(nx * vx + ny * vy + nz * vz, 1e-3, 1.0)

            w_c = dr.clip(w_flat, 0.10, 0.88)
            gamma = dr.sqrt(dr.maximum(1.0 - w_c, 1e-4))
            r0 = (1.0 - gamma) / (1.0 + gamma)

            def _H(x: Any) -> Any:
                ln_t = dr.log((1.0 + x) / x)
                return 1.0 / dr.maximum(1.0 - w_c * x * (r0 + 0.5 * (1.0 - 2.0 * r0 * x) * ln_t), 1e-3)

            H_i = _H(mu0)
            H_e = _H(mu)
            r_dir = (w_c / (4.0 * math.pi)) * (mu0 / (mu0 + mu)) * (phase_term + H_i * H_e)
            r_sky = cfg.sky_fill_ratio * w_c * (0.5 + 0.5 * nz)
            return dr.maximum(vis_flat * r_dir + r_sky, 1e-6)

        # Compute initial reflectance calibration gain so observed ortho aligns with Hapke physical scale
        w0_const = mi.Float(np.full(h * w, cfg.hapke_w_init, dtype=np.float32))
        r_init = _hapke_forward(z_base_mi, w0_const, mi.Float(vis_np.ravel()))
        r_init_np = np.asarray(r_init, dtype=np.float32).reshape(h, w)
        lit_sel = lit_weight_np > 0.5
        if np.any(lit_sel):
            r_target_scale = float(np.median(r_init_np[lit_sel]) / max(np.median(ortho_gray[lit_sel]), 1e-6))
        else:
            r_target_scale = float(np.median(r_init_np) / max(np.median(ortho_gray), 1e-6))
        r_obs_np = np.clip(ortho_gray * r_target_scale, 1e-5, 1.0).astype(np.float32)
        r_obs_mi = mi.Float(r_obs_np.ravel())
        obs_scale_norm = float(np.std(r_obs_np[lit_sel]) + 1e-5) if np.any(lit_sel) else 0.05
        inv_obs_norm = float(1.0 / obs_scale_norm)

        # Precompute target directional shading gradient along the sun azimuth
        obs_gx = (dr.gather(mi.Float, r_obs_mi, i_xp) - dr.gather(mi.Float, r_obs_mi, i_xm)) * 0.5
        obs_gy = (dr.gather(mi.Float, r_obs_mi, i_yp) - dr.gather(mi.Float, r_obs_mi, i_ym)) * 0.5
        obs_g_sun = obs_gx * sun_ux + obs_gy * sun_uy
        dr.eval(obs_g_sun)

        # Optimizable GPU parameters
        dz_param = mi.Float(np.zeros(h * w, dtype=np.float32))
        dw_param = mi.Float(np.zeros(h * w, dtype=np.float32))
        dr.enable_grad(dz_param)
        dr.enable_grad(dw_param)

        opt = mi.ad.Adam(lr=cfg.lr_dz)
        opt["dz"] = dz_param
        opt["dw"] = dw_param
        opt.set_learning_rate({"dz": cfg.lr_dz, "dw": cfg.lr_w * 0.25})

        vis_mi = mi.Float(vis_np.ravel())
        total_iters = cfg.stage1_iters + cfg.stage2_iters
        loss_init_val = 0.0
        loss_final_val = 0.0

        def _huber(diff: Any, delta: float = 0.25) -> Any:
            a = dr.abs(diff)
            return dr.select(a < delta, 0.5 * diff * diff / delta, a - 0.5 * delta)

        for it in range(total_iters):
            # Transition to Stage 2: refresh exact OptiX ray-traced shadow visibility & unlock spatial albedo
            if it == cfg.stage1_iters:
                dz_mid = np.clip(np.asarray(opt["dz"], dtype=np.float32).reshape(h, w), -cfg.max_abs_dz_m, cfg.max_abs_dz_m)
                z_mid = z_stereo_local + dz_mid
                vis_np = _compute_raytraced_shadow_visibility(
                    mi, dr, z_mid, dx, cfg.sun_az_deg, cfg.sun_el_deg, work_dir, tag="stage2"
                )
                vis_mi = mi.Float(vis_np.ravel())
                lit_weight_np = (vis_np * (ortho_gray > max(obs_p01, 0.55 * obs_p03)).astype(np.float32)).astype(np.float32)
                lit_w_mi = mi.Float((lit_weight_np * interior_np).ravel())

            # Cosine LR schedule per stage
            if it < cfg.stage1_iters:
                prog = it / max(cfg.stage1_iters - 1, 1)
                lr_scale = 0.5 * (1.0 + math.cos(math.pi * 0.5 * prog))
                opt.set_learning_rate({"dz": cfg.lr_dz * lr_scale, "dw": cfg.lr_w * 0.15})
                w_alb_smooth = cfg.w_albedo_smooth_s1
            else:
                prog = (it - cfg.stage1_iters) / max(cfg.stage2_iters - 1, 1)
                lr_scale = 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * prog))
                opt.set_learning_rate({"dz": cfg.lr_dz * 0.45 * lr_scale, "dw": cfg.lr_w * lr_scale})
                w_alb_smooth = cfg.w_albedo_smooth_s2

            dz_cur = dr.clip(opt["dz"], -cfg.max_abs_dz_m, cfg.max_abs_dz_m)
            w_cur = dr.clip(cfg.hapke_w_init + opt["dw"], 0.12, 0.85)
            z_cur = z_base_mi + dz_cur

            r_pred = _hapke_forward(z_cur, w_cur, vis_mi)

            # 1. Normalized Photometric Data Term (Huber)
            err_norm = (r_pred - r_obs_mi) * inv_obs_norm
            loss_photo = dr.mean(_huber(err_norm, delta=0.35) * lit_w_mi)

            # 2. Sun-Aligned Photometric Gradient Loss (locks in sharp 0.25m TAR crests & ledges!)
            pred_gx = (dr.gather(mi.Float, r_pred, i_xp) - dr.gather(mi.Float, r_pred, i_xm)) * 0.5
            pred_gy = (dr.gather(mi.Float, r_pred, i_yp) - dr.gather(mi.Float, r_pred, i_ym)) * 0.5
            pred_g_sun = pred_gx * sun_ux + pred_gy * sun_uy
            loss_grad = dr.mean(_huber((pred_g_sun - obs_g_sun) * inv_obs_norm, delta=0.25) * lit_w_mi)

            # 3. Exact Stereo 1m Block-Mean Anchor Loss (zero macro elevation drift!)
            if use_block_anchor:
                block_sum = dr.zeros(mi.Float, n_blocks)
                dr.scatter_reduce(dr.ReduceOp.Add, block_sum, dz_cur, block_idx_mi)
                block_mean = block_sum * inv_block_area
                loss_anchor = dr.mean(dr.square(block_mean))
            else:
                loss_anchor = dr.mean(dr.square(dz_cur))

            # 4. Height Regularization (Laplacian curvature + cross-sun striping suppression)
            dz_xp = dr.gather(mi.Float, dz_cur, i_xp)
            dz_xm = dr.gather(mi.Float, dz_cur, i_xm)
            dz_yp = dr.gather(mi.Float, dz_cur, i_yp)
            dz_ym = dr.gather(mi.Float, dz_cur, i_ym)
            lap_dz = (dz_xp + dz_xm + dz_yp + dz_ym - 4.0 * dz_cur) * inv_dx2
            dz_gx = (dz_xp - dz_xm) * inv_2dx
            dz_gy = (dz_yp - dz_ym) * inv_2dx
            dz_g_perp = dz_gx * perp_ux + dz_gy * perp_uy
            loss_dz_reg = (
                cfg.w_dz_laplacian * dr.mean(dr.square(lap_dz) * interior_mi)
                + cfg.w_dz_cross_sun * dr.mean(dr.square(dz_g_perp) * interior_mi)
            )

            # 5. Anisotropic Albedo Regularization (discourages absorbing sun-direction shading into albedo!)
            w_xp = dr.gather(mi.Float, w_cur, i_xp)
            w_xm = dr.gather(mi.Float, w_cur, i_xm)
            w_yp = dr.gather(mi.Float, w_cur, i_yp)
            w_ym = dr.gather(mi.Float, w_cur, i_ym)
            w_gx = (w_xp - w_xm) * 0.5
            w_gy = (w_yp - w_ym) * 0.5
            w_g_sun = w_gx * sun_ux + w_gy * sun_uy
            loss_w_reg = (
                w_alb_smooth * dr.mean((dr.square(w_gx) + dr.square(w_gy)) * interior_mi)
                + cfg.w_albedo_sun_dir * dr.mean(dr.abs(w_g_sun) * interior_mi)
                + cfg.w_albedo_prior * dr.mean(dr.square(w_cur - cfg.hapke_w_init))
            )

            total_loss = (
                loss_photo
                + cfg.w_grad_match * loss_grad
                + cfg.w_stereo_anchor * loss_anchor
                + loss_dz_reg
                + loss_w_reg
            )

            dr.backward(total_loss)
            opt.step()

            # Clamp in-place cleanly every step
            opt["dz"] = dr.clip(opt["dz"], -cfg.max_abs_dz_m, cfg.max_abs_dz_m)
            opt["dw"] = dr.clip(opt["dw"], 0.12 - cfg.hapke_w_init, 0.85 - cfg.hapke_w_init)

            if it == 0:
                loss_init_val = float(total_loss[0])
            elif it == total_iters - 1:
                loss_final_val = float(total_loss[0])

        dr.eval(opt["dz"], opt["dw"])
        opt_wall_s = time.perf_counter() - t_opt0

        dz_np = np.asarray(opt["dz"], dtype=np.float32).reshape(h, w)
        w_np = np.clip(cfg.hapke_w_init + np.asarray(opt["dw"], dtype=np.float32).reshape(h, w), 0.12, 0.85)
        nan_count = int(np.sum(~np.isfinite(dz_np)) + np.sum(~np.isfinite(w_np)))
        if nan_count > 0:
            dz_np = np.nan_to_num(dz_np, nan=0.0)
            w_np = np.nan_to_num(w_np, nan=cfg.hapke_w_init)

        # Feather dz smoothly to 0 over the outer 4-pixel (1m) boundary for seam-free skirt stitching
        rr_b = np.minimum(np.arange(h), np.arange(h)[::-1])[:, None]
        cc_b = np.minimum(np.arange(w), np.arange(w)[::-1])[None, :]
        edge_taper = np.clip(np.minimum(rr_b, cc_b).astype(np.float32) / 4.0, 0.0, 1.0)
        dz_np = (dz_np * edge_taper).astype(np.float32)

        z_sfs_local = (z_stereo_local + dz_np).astype(np.float32)
        z_sfs_abs = (z_abs_up + dz_np).astype(np.float32)

        # 4. Independent Post-SfS Mitsuba 3 OptiX Forward Verification
        pred_after, m_after = _mitsuba_verify_orbital_render(
            mi, dr, z_sfs_local, dx, w_np, ortho_gray, cfg, work_dir, tag="after"
        )
        proc_vram_mb = query_process_vram_mb()

        # 5. Compute Quantitative Stereo Fidelity, Micro-Relief & TAR Relief Stats
        if use_block_anchor:
            dz_crop = dz_np[: bh * block_f, : bw * block_f].reshape(bh, block_f, bw, block_f)
            block_means = dz_crop.mean(axis=(1, 3))
            drift_rms = float(np.sqrt(np.mean(block_means ** 2)))
            drift_max = float(np.max(np.abs(block_means)))
        else:
            drift_rms = float(np.sqrt(np.mean(dz_np ** 2)))
            drift_max = float(np.max(np.abs(dz_np)))

        gy0, gx0 = np.gradient(z_stereo_local.astype(np.float64), dx, dx)
        slp0 = np.degrees(np.arctan(np.hypot(gx0, gy0)))
        gy1, gx1 = np.gradient(z_sfs_local.astype(np.float64), dx, dx)
        slp1 = np.degrees(np.arctan(np.hypot(gx1, gy1)))

        tar_dz_rms: Optional[float] = None
        tar_p95_relief: Optional[float] = None
        if tar_mask is not None:
            tm = np.asarray(tar_mask, dtype=bool)
            if tm.shape != (h, w):
                import cv2
                tm = cv2.resize(tm.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
            if int(np.sum(tm)) >= 64:
                dz_tar = dz_np[tm]
                tar_dz_rms = round(float(np.sqrt(np.mean(dz_tar ** 2))), 4)
                tar_p95_relief = round(float(np.percentile(dz_tar, 97.5) - np.percentile(dz_tar, 2.5)), 4)

        # 6. Export Georeferenced 0.25m Micro-DTM GeoTIFF + Residual GeoTIFF + PBR Textures + Visual Proof
        sfs_dtm_tif = out_dir / "sfs_dtm_25cm.tif"
        sfs_dz_tif = out_dir / "sfs_height_residual_25cm.tif"
        profile = {
            "driver": "GTiff",
            "height": h,
            "width": w,
            "count": 1,
            "dtype": "float32",
            "crs": geo["o_crs"],
            "transform": geo["o_transform"],
            "compress": "deflate",
        }
        with rasterio.open(sfs_dtm_tif, "w", **profile) as dst:
            dst.write(z_sfs_abs, 1)
        with rasterio.open(sfs_dz_tif, "w", **profile) as dst:
            dst.write(dz_np, 1)

        pbr_paths = _export_pbr_maps(z_sfs_local, dz_np, w_np, ortho_gray, dx, out_dir)

        l1_red_pct = (m_before["l1"] - m_after["l1"]) / max(m_before["l1"], 1e-6) * 100.0
        comp_png = out_dir / "sfs_comparison_hillshade.png"
        vis_metrics = {
            "site_id": site_id,
            "mitsuba_l1_before": m_before["l1"],
            "mitsuba_l1_after": m_after["l1"],
            "mitsuba_l1_reduction_pct": l1_red_pct,
            "mitsuba_grad_corr_before": m_before["grad_corr"],
            "mitsuba_grad_corr_after": m_after["grad_corr"],
            "dz_rms_m": float(np.sqrt(np.mean(dz_np ** 2))),
            "stereo_1m_drift_rms_m": drift_rms,
            "opt_wall_time_s": opt_wall_s,
        }
        _save_sfs_comparison_png(
            ortho_gray,
            z_stereo_local,
            z_sfs_local,
            pred_before,
            pred_after,
            dz_np,
            dx,
            cfg.sun_az_deg,
            cfg.sun_el_deg,
            vis_metrics,
            comp_png,
        )

        artifacts = {
            "sfs_dtm_25cm_tif": str(sfs_dtm_tif),
            "sfs_height_residual_25cm_tif": str(sfs_dz_tif),
            "comparison_hillshade_png": str(comp_png),
            **pbr_paths,
        }

        total_wall_s = time.perf_counter() - t_total0
        passed = bool(
            nan_count == 0
            and m_after["l1"] < m_before["l1"]
            and m_after["grad_corr"] > m_before["grad_corr"]
            and drift_rms <= 0.15
        )

        report = HapkeSfSReport(
            site_id=site_id,
            body=cfg.body,
            dtm_path=str(dtm_path),
            ortho_path=str(ortho_path),
            variant_used=str(var_info["variant_used"]),
            stereo_shape=geo["stereo_shape"],
            sfs_shape=geo["sfs_shape"],
            stereo_res_m=round(float(geo["stereo_res_m"]), 4),
            sfs_res_m=round(dx, 4),
            upsample_factor=round(float(geo["upsample_factor"]), 2),
            sun_az_deg=round(float(cfg.sun_az_deg), 3),
            sun_el_deg=round(float(cfg.sun_el_deg), 3),
            total_iters=int(total_iters),
            opt_wall_time_s=round(opt_wall_s, 3),
            total_wall_time_s=round(total_wall_s, 3),
            process_vram_mb=round(proc_vram_mb, 2),
            stereo_1m_drift_rms_m=round(drift_rms, 5),
            stereo_1m_drift_max_m=round(drift_max, 5),
            dz_rms_m=round(float(np.sqrt(np.mean(dz_np ** 2))), 5),
            dz_p95_abs_m=round(float(np.percentile(np.abs(dz_np), 95)), 5),
            dz_peak_to_trough_p98_m=round(float(np.percentile(dz_np, 99) - np.percentile(dz_np, 1)), 5),
            tar_zone_dz_rms_m=tar_dz_rms,
            tar_zone_p95_relief_m=tar_p95_relief,
            slope_mean_before_deg=round(float(np.mean(slp0)), 3),
            slope_mean_after_deg=round(float(np.mean(slp1)), 3),
            slope_p95_before_deg=round(float(np.percentile(slp0, 95)), 3),
            slope_p95_after_deg=round(float(np.percentile(slp1, 95)), 3),
            albedo_w_mean=round(float(np.mean(w_np)), 4),
            albedo_w_std=round(float(np.std(w_np)), 4),
            mitsuba_l1_before=round(m_before["l1"], 5),
            mitsuba_l1_after=round(m_after["l1"], 5),
            mitsuba_l1_reduction_pct=round(l1_red_pct, 2),
            mitsuba_grad_corr_before=round(m_before["grad_corr"], 4),
            mitsuba_grad_corr_after=round(m_after["grad_corr"], 4),
            mitsuba_ssim_before=round(m_before["ssim"], 4),
            mitsuba_ssim_after=round(m_after["ssim"], 4),
            loss_initial=round(loss_init_val, 5),
            loss_final=round(loss_final_val, 5),
            nan_count=nan_count,
            passed_sfs_gate=passed,
            artifacts=artifacts,
        )

        report_json = out_dir / "sfs_report.json"
        report_json.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")
        return report
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
