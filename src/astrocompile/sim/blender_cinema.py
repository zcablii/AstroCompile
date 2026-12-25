"""Cinema-Grade Headless Blender 4.2 LTS Cycles OPTIX Planetary Renderer (AstroCompile).

Orchestrates headless Blender 4.2 Cycles (`OPTIX` GPU RT cores) to transform any
AstroCompile `WorldSpec` + 0.25 m Differentiable Hapke SfS micro-DTM + 1.5 km / 5 km stitched
far-field horizon + official public-domain NASA 3D CAD rover (`.glb`) into:
  - Film-grade 1920x1080 planetary stills (Mars Mastcam-Z / rover-chase / Apollo lunar views)
  - Exact CAHVORE camera-matched Real NASA Navcam vs. AstroCompile Cycles side-by-side stills
  - Smooth 10-second 30fps (300-frame, 1280x720) H.264 `.mp4` cinema flythrough videos via `ffmpeg`

Key Photorealism Upgrades over v1:
  - 0.25 m SfS micro-relief (360k vertices) + seamless 1.5 km CTX / 5 km LOLA far-field horizon
  - Dual NASA rover wheel grouser tracks pressed directly into the 0.25 m terrain & darkened regolith
  - Procedural Voronoi-fractured angular basalt ventifacts & stratified delta slabs with upward dust
    coats, pitted micro-displacement, crevice AO, and buried wind-tail sand fillets (ZERO potatoes!)
  - 5,000+ multi-scale Golombek 3 cm - 25 cm angular gravel/cobble instances casting real shadows
  - Grounded public-domain NASA `.glb` rover (Perseverance / Curiosity / VIPER) aligned to terrain
  - Physically grounded Mars dusty Rayleigh+Mie sky + volumetric aerial perspective haze, or pitch-black
    airless lunar vacuum + starfield + crisp 1.18 deg grazing sun + subtle Earthshine fill
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from .chrono_scm import DTMGrid, extract_boulder_dict
from .mitsuba_hapke import ensure_cache_env, load_ortho_gray

from astrocompile.paths import CACHE_DIR, DEFAULT_ASSETS_3D_DIR, DEFAULT_BLENDER_BIN, OPT_DIR
DEFAULT_ASSETS_DIR = DEFAULT_ASSETS_3D_DIR


@dataclass
class CinemaRenderConfig:
    """Configuration for headless Blender 4.2 Cycles OPTIX planetary rendering."""

    body: str = "mars"  # "mars" or "moon"
    rover_name: str = "perseverance"  # "perseverance", "curiosity", "viper"
    sun_az_deg: float = 267.37
    sun_el_deg: float = 42.42
    still_res: tuple[int, int] = (1920, 1080)
    still_spp: int = 96
    video_res: tuple[int, int] = (1280, 720)
    video_fps: int = 30
    video_duration_s: float = 10.0
    video_spp: int = 32
    gravel_count: int = 12000
    max_boulders: int = 160
    enable_volumetric_haze: bool = True
    mars_haze_density: float = 0.00022
    blender_bin: str = str(DEFAULT_BLENDER_BIN)
    rover_glb_path: Optional[str] = None
    rover_target_length_m: Optional[float] = None  # Auto: 2.99m Mars, 1.50m VIPER
    wheel_track_width_m: Optional[float] = None     # Auto: 2.20m Mars, 1.25m VIPER


def _discover_blender_bin(preferred: str | Path) -> Path:
    cand = Path(preferred)
    if cand.exists():
        return cand
    # Search inside opt/blender/* in case unpacked into a versioned subdir
    opt_b = OPT_DIR / "blender"
    if opt_b.exists():
        for p in sorted(opt_b.rglob("blender")):
            if p.is_file() and os.access(p, os.X_OK):
                return p
    which_b = shutil.which("blender")
    if which_b:
        return Path(which_b)
    raise FileNotFoundError(f"Headless Blender 4.2 binary not found at {preferred} or under {opt_b}")


def _discover_rover_glb(rover_name: str, explicit_path: Optional[str] = None) -> Optional[Path]:
    if explicit_path and Path(explicit_path).exists():
        return Path(explicit_path)
    key = rover_name.lower()
    if DEFAULT_ASSETS_DIR.exists():
        # Prefer full-res GLB (not web/ decimated) for cinema Cycles rendering
        glbs = [p for p in sorted(DEFAULT_ASSETS_DIR.glob("*.glb")) if p.is_file()]
        for p in glbs:
            if key in p.stem.lower():
                return p
        # Fallback for VIPER -> Apollo LRV or any lunar rover GLB, Curiosity -> Perseverance
        if key == "viper":
            for alt in ("lrv", "apollo", "lunar", "rover"):
                for p in glbs:
                    if alt in p.stem.lower():
                        return p
        if key == "curiosity":
            for p in glbs:
                if "perseverance" in p.stem.lower():
                    return p
        if glbs:
            return glbs[0]
    return None


def _colorize_planetary_albedo(
    ortho_gray: np.ndarray,
    sfs_ao: Optional[np.ndarray],
    slope_deg: np.ndarray,
    body: str,
) -> np.ndarray:
    """Create a physically calibrated, Mastcam-Z / Apollo color-graded RGB terrain texture."""
    g = np.asarray(ortho_gray, dtype=np.float32)
    p02, p98 = float(np.percentile(g, 2)), float(np.percentile(g, 98))
    gn = np.clip((g - p02) / max(p98 - p02, 1e-5), 0.0, 1.0)
    # Apply gentle tone curve preserving micro-contrast
    gn = np.power(gn, 0.92)

    if body == "mars":
        # Authentic NASA Mastcam-Z white-balanced dusty pale ochre-tan Mars palette (matte, low-saturation, zero burnt-orange glare!)
        gn_m = 0.14 + 0.78 * gn
        dark_rgb = np.array([0.31, 0.255, 0.215], dtype=np.float32)
        mid_rgb = np.array([0.50, 0.415, 0.340], dtype=np.float32)
        bright_rgb = np.array([0.66, 0.575, 0.485], dtype=np.float32)
        t1 = np.clip(gn_m * 2.0, 0.0, 1.0)[..., None]
        t2 = np.clip((gn_m - 0.5) * 2.0, 0.0, 1.0)[..., None]
        rgb = np.where(gn_m[..., None] < 0.5, dark_rgb * (1.0 - t1) + mid_rgb * t1, mid_rgb * (1.0 - t2) + bright_rgb * t2)
        # Steep exposed bedrock faces shift slightly cooler dusty gray-brown basalt
        rock_w = np.clip((slope_deg - 12.0) / 20.0, 0.0, 0.48)[..., None]
        basalt_tint = np.array([0.36, 0.325, 0.295], dtype=np.float32)
        rgb = rgb * (1.0 - rock_w) + basalt_tint * rock_w
    else:
        # Neutral-cool Apollo / LROC Lunar highland anorthositic regolith
        lo_rgb = np.array([0.15, 0.155, 0.165], dtype=np.float32)
        hi_rgb = np.array([0.62, 0.63, 0.65], dtype=np.float32)
        rgb = lo_rgb * (1.0 - gn[..., None]) + hi_rgb * gn[..., None]

    if sfs_ao is not None:
        ao = np.clip(sfs_ao.astype(np.float32), 0.45, 1.0)[..., None]
        rgb = rgb * (0.45 + 0.55 * ao)

    return np.clip(rgb, 0.0, 1.0)


def _impress_wheel_tracks(
    z_local: np.ndarray,
    albedo_rgb: np.ndarray,
    size_x_m: float,
    size_y_m: float,
    waypoints_xy: Sequence[tuple[float, float]],
    track_width_m: float = 2.20,
    wheel_width_m: float = 0.42,
    rut_depth_m: float = 0.032,
    body: str = "mars",
) -> tuple[np.ndarray, np.ndarray]:
    """Stamp physically authentic dual rover wheel tracks & grouser chevrons onto 0.25m DTM + albedo."""
    if len(waypoints_xy) < 2:
        return z_local, albedo_rgb

    h, w = z_local.shape
    dx = size_x_m / max(w - 1, 1)
    dy = size_y_m / max(h - 1, 1)
    z_out = z_local.astype(np.float32).copy()
    rgb_out = albedo_rgb.astype(np.float32).copy()

    # Dense arc-length sampling along the rover traverse every 0.15 m
    pts = np.asarray(waypoints_xy, dtype=np.float64)
    dense_xy: list[tuple[float, float, float, float, float]] = []  # (x, y, tx, ty, s)
    s_cum = 0.0
    for i in range(len(pts) - 1):
        p0, p1 = pts[i], pts[i + 1]
        seg_len = float(math.hypot(p1[0] - p0[0], p1[1] - p0[1]))
        if seg_len < 1e-4:
            continue
        tx, ty = (p1[0] - p0[0]) / seg_len, (p1[1] - p0[1]) / seg_len
        n_sub = max(2, int(math.ceil(seg_len / 0.15)))
        for k in range(n_sub):
            frac = k / n_sub
            dense_xy.append((p0[0] + frac * (p1[0] - p0[0]), p0[1] + frac * (p1[1] - p0[1]), tx, ty, s_cum + frac * seg_len))
        s_cum += seg_len

    if not dense_xy:
        return z_out, rgb_out

    half_tw = 0.5 * track_width_m
    half_ww = 0.5 * wheel_width_m
    pad_px = max(2, int(math.ceil((wheel_width_m + 0.35) / min(dx, dy))))
    track_mask = np.zeros((h, w), dtype=np.float32)

    for px, py, tx, ty, s_m in dense_xy:
        nx, ny = -ty, tx  # Left normal
        grouser = 0.78 + 0.22 * math.sin(2.0 * math.pi * s_m / 0.24)
        for side in (-1.0, 1.0):
            wx = px + side * half_tw * nx
            wy = py + side * half_tw * ny
            col_f = (wx + 0.5 * size_x_m) / max(size_x_m, 1e-6) * (w - 1)
            row_f = (0.5 * size_y_m - wy) / max(size_y_m, 1e-6) * (h - 1)
            c0 = int(round(col_f))
            r0 = int(round(row_f))
            if r0 < pad_px or r0 >= h - pad_px or c0 < pad_px or c0 >= w - pad_px:
                continue
            r_lo, r_hi = r0 - pad_px, r0 + pad_px + 1
            c_lo, c_hi = c0 - pad_px, c0 + pad_px + 1
            rr, cc = np.mgrid[r_lo:r_hi, c_lo:c_hi]
            gx = -0.5 * size_x_m + cc * dx
            gy = 0.5 * size_y_m - rr * dy
            # Lateral signed distance from wheel centerline
            d_lat = np.abs((gx - wx) * nx + (gy - wy) * ny)
            d_lon = np.abs((gx - wx) * tx + (gy - wy) * ty)
            in_lon = d_lon <= 0.22
            if not np.any(in_lon):
                continue
            # Smooth U-shaped wheel rut + subtle pushed-out outer rim berm
            rut = np.where(
                in_lon & (d_lat <= half_ww),
                -rut_depth_m * grouser * (1.0 - (d_lat / half_ww) ** 2),
                0.0,
            )
            berm = np.where(
                in_lon & (d_lat > half_ww) & (d_lat <= half_ww + 0.22),
                0.28 * rut_depth_m * np.sin(math.pi * (d_lat - half_ww) / 0.22),
                0.0,
            )
            z_out[r_lo:r_hi, c_lo:c_hi] = np.minimum(z_out[r_lo:r_hi, c_lo:c_hi], z_local[r_lo:r_hi, c_lo:c_hi] + rut) + berm * 0.25
            t_w = np.where(in_lon & (d_lat <= half_ww * 1.15), np.clip(1.0 - d_lat / (half_ww * 1.15), 0.0, 1.0), 0.0)
            track_mask[r_lo:r_hi, c_lo:c_hi] = np.maximum(track_mask[r_lo:r_hi, c_lo:c_hi], t_w * grouser)

    # Darken disturbed subsurface regolith inside wheel tracks (physically real on Mars & Moon!)
    darken = 0.28 if body == "mars" else 0.30
    rgb_out = rgb_out * (1.0 - darken * track_mask[..., None])
    return z_out, np.clip(rgb_out, 0.0, 1.0)


def _export_terrain_npz(
    z_local: np.ndarray,
    size_x_m: float,
    size_y_m: float,
    out_npz: Path,
    cutout_half_xy: Optional[tuple[float, float]] = None,
    center_offset_xy: tuple[float, float] = (0.0, 0.0),
) -> Path:
    """Export dense terrain heightfield to compact NPZ (verts, faces, uvs) for instant Blender import."""
    h, w = z_local.shape
    xs = np.linspace(-0.5 * size_x_m, 0.5 * size_x_m, w, dtype=np.float32) + float(center_offset_xy[0])
    ys = np.linspace(0.5 * size_y_m, -0.5 * size_y_m, h, dtype=np.float32) + float(center_offset_xy[1])
    xx, yy = np.meshgrid(xs, ys)
    verts = np.column_stack([xx.ravel(), yy.ravel(), z_local.astype(np.float32).ravel()])

    # Blender UV convention: u in [0, 1] West->East, v in [0, 1] South->North (row 0 = top = v=1.0!)
    us = np.linspace(0.0, 1.0, w, dtype=np.float32)
    vs = np.linspace(1.0, 0.0, h, dtype=np.float32)
    uu, vv = np.meshgrid(us, vs)
    uvs = np.column_stack([uu.ravel(), vv.ravel()])

    r_idx = np.arange(h - 1, dtype=np.int32)[:, None]
    c_idx = np.arange(w - 1, dtype=np.int32)[None, :]
    v00 = r_idx * w + c_idx
    v01 = v00 + 1
    v10 = (r_idx + 1) * w + c_idx
    v11 = v10 + 1
    faces = np.vstack([
        np.stack([v00, v10, v11], axis=-1).reshape(-1, 3),
        np.stack([v00, v11, v01], axis=-1).reshape(-1, 3),
    ]).astype(np.int32)

    if cutout_half_xy is not None:
        hx, hy = cutout_half_xy
        tri_xy = verts[faces, :2].mean(axis=1)
        keep = (np.abs(tri_xy[:, 0]) >= 0.92 * hx) | (np.abs(tri_xy[:, 1]) >= 0.92 * hy)
        faces = faces[keep]

    np.savez(out_npz, verts=verts, faces=faces, uvs=uvs)
    return out_npz


# ---------------------------------------------------------------------------
# Embedded Headless Blender 4.2 Cycles OPTIX Scene Builder Script
# ---------------------------------------------------------------------------

BLENDER_WORKER_SCRIPT = r'''
import json
import math
import os
import random
import sys
from pathlib import Path

import bpy
import bmesh
import numpy as np
from mathutils import Euler, Matrix, Vector


def parse_cli_json():
    argv = sys.argv
    if "--" not in argv:
        raise RuntimeError("Expected '-- <manifest.json>' arguments.")
    idx = argv.index("--")
    manifest_path = Path(argv[idx + 1])
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def setup_cycles_optix(scene, res_wh, spp, use_optix_denoise=True):
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    device_set = False
    for dev_type in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = dev_type
            prefs.get_devices()
            found = False
            for d in prefs.devices:
                if d.type == dev_type:
                    d.use = True
                    found = True
                else:
                    d.use = False
            if found:
                scene.cycles.device = "GPU"
                device_set = True
                print(f"[Blender Cinema] Enabled Cycles GPU backend: {dev_type}")
                break
        except Exception as exc:
            print(f"[Blender Cinema] Device {dev_type} unavailable ({exc})")
    if not device_set:
        scene.cycles.device = "CPU"
        print("[Blender Cinema] WARNING: Falling back to Cycles CPU")

    scene.cycles.samples = int(spp)
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.025
    scene.cycles.use_denoising = True
    for den in (("OPTIX", "OPENIMAGEDENOISE") if use_optix_denoise else ("OPENIMAGEDENOISE", "OPTIX")):
        try:
            scene.cycles.denoiser = den
            break
        except Exception:
            pass
    scene.cycles.max_bounces = 6
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 2
    scene.cycles.transmission_bounces = 2
    scene.cycles.volume_bounces = 1
    scene.cycles.sample_clamp_indirect = 8.0

    scene.render.resolution_x = int(res_wh[0])
    scene.render.resolution_y = int(res_wh[1])
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"

    # Cinema filmic tone mapping (Blender 4.2 AgX)
    for vt in ("AgX", "Filmic"):
        try:
            scene.view_settings.view_transform = vt
            break
        except Exception:
            pass
    for lk in ("AgX - Medium High Contrast", "AgX - Punchy", "Medium High Contrast", "None"):
        try:
            scene.view_settings.look = lk
            break
        except Exception:
            pass
    scene.view_settings.exposure = 0.0


def build_mesh_from_npz(name, npz_path, smooth=True):
    data = np.load(str(npz_path))
    verts = data["verts"].astype(np.float32)
    faces = data["faces"].astype(np.int32)
    uvs = data["uvs"].astype(np.float32)

    mesh = bpy.data.meshes.new(name)
    n_v = len(verts)
    n_f = len(faces)
    mesh.vertices.add(n_v)
    mesh.vertices.foreach_set("co", verts.ravel())

    mesh.loops.add(n_f * 3)
    mesh.loops.foreach_set("vertex_index", faces.ravel())

    mesh.polygons.add(n_f)
    mesh.polygons.foreach_set("loop_start", np.arange(0, n_f * 3, 3, dtype=np.int32))
    mesh.polygons.foreach_set("loop_total", np.full(n_f, 3, dtype=np.int32))
    if smooth:
        mesh.polygons.foreach_set("use_smooth", np.ones(n_f, dtype=bool))

    uv_layer = mesh.uv_layers.new(name="UVMap")
    loop_uvs = uvs[faces.ravel()]
    uv_layer.data.foreach_set("uv", loop_uvs.ravel())

    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def build_terrain_material(name, albedo_png, normal_png, rough_png, body="mars", is_farfield=False, farfield_rgb_lin=None):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    # True ultra-matte dusty Hapke planetary mineral specular (ZERO glossy orange plastic glare!)
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.05 if body == "mars" else 0.04
    elif "Specular" in bsdf.inputs:
        bsdf.inputs["Specular"].default_value = 0.05 if body == "mars" else 0.04

    tex_coord = nt.nodes.new("ShaderNodeTexCoord")

    # Shared macro procedural dusty regolith base (used for FarfieldMat AND outer-rim edge feather of HeroTerrainMat!)
    noise_macro = nt.nodes.new("ShaderNodeTexNoise")
    noise_macro.inputs["Scale"].default_value = 0.018
    noise_macro.inputs["Detail"].default_value = 8.0
    noise_macro.inputs["Roughness"].default_value = 0.65
    nt.links.new(tex_coord.outputs["Object"], noise_macro.inputs["Vector"])

    noise_ripple_ff = nt.nodes.new("ShaderNodeTexNoise")
    noise_ripple_ff.inputs["Scale"].default_value = 0.14
    noise_ripple_ff.inputs["Detail"].default_value = 6.0
    noise_ripple_ff.inputs["Roughness"].default_value = 0.62
    nt.links.new(tex_coord.outputs["Object"], noise_ripple_ff.inputs["Vector"])

    mix_ff_fac = nt.nodes.new("ShaderNodeMath")
    mix_ff_fac.operation = "MULTIPLY_ADD"
    mix_ff_fac.inputs[1].default_value = 0.65
    nt.links.new(noise_macro.outputs["Fac"], mix_ff_fac.inputs[0])
    mul_rip = nt.nodes.new("ShaderNodeMath")
    mul_rip.operation = "MULTIPLY"
    mul_rip.inputs[1].default_value = 0.35
    nt.links.new(noise_ripple_ff.outputs["Fac"], mul_rip.inputs[0])
    nt.links.new(mul_rip.outputs["Value"], mix_ff_fac.inputs[2])

    ramp_ff = nt.nodes.new("ShaderNodeValToRGB")
    if farfield_rgb_lin is not None:
        r0, g0, b0 = [float(v) for v in farfield_rgb_lin]
        ramp_ff.color_ramp.elements[0].position = 0.25
        ramp_ff.color_ramp.elements[0].color = (r0 * 0.78, g0 * 0.78, b0 * 0.78, 1.0)
        ramp_ff.color_ramp.elements[1].position = 0.78
        ramp_ff.color_ramp.elements[1].color = (min(1.0, r0 * 1.24), min(1.0, g0 * 1.24), min(1.0, b0 * 1.24), 1.0)
    elif body == "mars":
        ramp_ff.color_ramp.elements[0].position = 0.25
        ramp_ff.color_ramp.elements[0].color = (0.16, 0.115, 0.082, 1.0)
        ramp_ff.color_ramp.elements[1].position = 0.78
        ramp_ff.color_ramp.elements[1].color = (0.28, 0.200, 0.145, 1.0)
    else:
        ramp_ff.color_ramp.elements[0].position = 0.25
        ramp_ff.color_ramp.elements[0].color = (0.065, 0.067, 0.070, 1.0)
        ramp_ff.color_ramp.elements[1].position = 0.78
        ramp_ff.color_ramp.elements[1].color = (0.145, 0.148, 0.154, 1.0)
    nt.links.new(mix_ff_fac.outputs["Value"], ramp_ff.inputs["Fac"])

    # 1. Base Albedo: drape Mastcam-Z / Apollo HiRISE texture with smooth 10% border feather into shared Farfield shader!
    if albedo_png and Path(albedo_png).exists() and not is_farfield:
        img_alb = nt.nodes.new("ShaderNodeTexImage")
        img_alb.image = bpy.data.images.load(str(albedo_png))
        img_alb.extension = "EXTEND"
        nt.links.new(tex_coord.outputs["UV"], img_alb.inputs["Vector"])

        sep_uv = nt.nodes.new("ShaderNodeSeparateXYZ")
        nt.links.new(tex_coord.outputs["UV"], sep_uv.inputs["Vector"])
        inv_u = nt.nodes.new("ShaderNodeMath")
        inv_u.operation = "SUBTRACT"
        inv_u.inputs[0].default_value = 1.0
        nt.links.new(sep_uv.outputs["X"], inv_u.inputs[1])
        min_u = nt.nodes.new("ShaderNodeMath")
        min_u.operation = "MINIMUM"
        nt.links.new(sep_uv.outputs["X"], min_u.inputs[0])
        nt.links.new(inv_u.outputs["Value"], min_u.inputs[1])

        inv_v = nt.nodes.new("ShaderNodeMath")
        inv_v.operation = "SUBTRACT"
        inv_v.inputs[0].default_value = 1.0
        nt.links.new(sep_uv.outputs["Y"], inv_v.inputs[1])
        min_v = nt.nodes.new("ShaderNodeMath")
        min_v.operation = "MINIMUM"
        nt.links.new(sep_uv.outputs["Y"], min_v.inputs[0])
        nt.links.new(inv_v.outputs["Value"], min_v.inputs[1])

        min_edge = nt.nodes.new("ShaderNodeMath")
        min_edge.operation = "MINIMUM"
        nt.links.new(min_u.outputs["Value"], min_edge.inputs[0])
        nt.links.new(min_v.outputs["Value"], min_edge.inputs[1])

        feather = nt.nodes.new("ShaderNodeMapRange")
        feather.interpolation_type = "SMOOTHSTEP"
        feather.clamp = True
        feather.inputs["From Min"].default_value = 0.0
        feather.inputs["From Max"].default_value = 0.11
        feather.inputs["To Min"].default_value = 0.0
        feather.inputs["To Max"].default_value = 1.0
        nt.links.new(min_edge.outputs["Value"], feather.inputs["Value"])

        mix_edge = nt.nodes.new("ShaderNodeMix")
        mix_edge.data_type = "RGBA"
        nt.links.new(feather.outputs["Result"], mix_edge.inputs["Factor"])
        nt.links.new(ramp_ff.outputs["Color"], mix_edge.inputs["A"])
        nt.links.new(img_alb.outputs["Color"], mix_edge.inputs["B"])
        base_col_out = mix_edge.outputs["Result"]
    else:
        base_col_out = ramp_ff.outputs["Color"]

    # World-space multi-scale mineral grain breaking up any residual 0.25m texel blur AND texturing far-field hills!
    noise_med = nt.nodes.new("ShaderNodeTexNoise")
    noise_med.inputs["Scale"].default_value = 2.6 if not is_farfield else 0.22
    noise_med.inputs["Detail"].default_value = 9.0
    noise_med.inputs["Roughness"].default_value = 0.68
    nt.links.new(tex_coord.outputs["Object"], noise_med.inputs["Vector"])

    noise_fine = nt.nodes.new("ShaderNodeTexNoise")
    noise_fine.inputs["Scale"].default_value = 36.0 if not is_farfield else 2.2
    noise_fine.inputs["Detail"].default_value = 10.0
    noise_fine.inputs["Roughness"].default_value = 0.72
    nt.links.new(tex_coord.outputs["Object"], noise_fine.inputs["Vector"])

    # Modulate base color gently by fine mineral grit (+/- 12%)
    ramp_col = nt.nodes.new("ShaderNodeValToRGB")
    ramp_col.color_ramp.elements[0].position = 0.25
    ramp_col.color_ramp.elements[0].color = (0.86, 0.84, 0.82, 1.0)
    ramp_col.color_ramp.elements[1].position = 0.78
    ramp_col.color_ramp.elements[1].color = (1.12, 1.08, 1.04, 1.0)
    nt.links.new(noise_fine.outputs["Fac"], ramp_col.inputs["Fac"])

    mix_col = nt.nodes.new("ShaderNodeMix")
    mix_col.data_type = "RGBA"
    mix_col.blend_type = "MULTIPLY"
    mix_col.inputs["Factor"].default_value = 0.65
    nt.links.new(base_col_out, mix_col.inputs["A"])
    nt.links.new(ramp_col.outputs["Color"], mix_col.inputs["B"])

    # Add crevice Ambient Occlusion darkening
    ao_node = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao_node.samples = 8
    ao_node.inputs["Distance"].default_value = 1.4
    nt.links.new(mix_col.outputs["Result"], ao_node.inputs["Color"])
    mix_ao = nt.nodes.new("ShaderNodeMix")
    mix_ao.data_type = "RGBA"
    mix_ao.blend_type = "MULTIPLY"
    mix_ao.inputs["Factor"].default_value = 0.42
    nt.links.new(mix_col.outputs["Result"], mix_ao.inputs["A"])
    nt.links.new(ao_node.outputs["AO"], mix_ao.inputs["B"])
    nt.links.new(mix_ao.outputs["Result"], bsdf.inputs["Base Color"])

    # 2. Ultra-Matte Dusty Planetary Roughness (0.93 - 0.99, zero wet/glossy plastic sheen!)
    if rough_png and Path(rough_png).exists() and not is_farfield:
        img_r = nt.nodes.new("ShaderNodeTexImage")
        img_r.image = bpy.data.images.load(str(rough_png))
        img_r.image.colorspace_settings.name = "Non-Color"
        img_r.extension = "EXTEND"
        nt.links.new(tex_coord.outputs["UV"], img_r.inputs["Vector"])
        map_r = nt.nodes.new("ShaderNodeMapRange")
        map_r.clamp = True
        map_r.inputs["From Min"].default_value = 0.0
        map_r.inputs["From Max"].default_value = 1.0
        map_r.inputs["To Min"].default_value = 0.935 if body == "mars" else 0.95
        map_r.inputs["To Max"].default_value = 0.99
        nt.links.new(img_r.outputs["Color"], map_r.inputs["Value"])
        nt.links.new(map_r.outputs["Result"], bsdf.inputs["Roughness"])
    else:
        bsdf.inputs["Roughness"].default_value = 0.965 if body == "mars" else 0.96

    # 3. Layered Micro-Bump (combine SfS normal map + matched multi-octave procedural regolith relief!)
    bump_fine = nt.nodes.new("ShaderNodeBump")
    bump_fine.inputs["Strength"].default_value = 0.40 if not is_farfield else 0.44
    bump_fine.inputs["Distance"].default_value = 0.035 if not is_farfield else 0.35
    nt.links.new(noise_fine.outputs["Fac"], bump_fine.inputs["Height"])

    bump_med = nt.nodes.new("ShaderNodeBump")
    bump_med.inputs["Strength"].default_value = 0.28 if not is_farfield else 0.48
    bump_med.inputs["Distance"].default_value = 0.12 if not is_farfield else 1.4
    nt.links.new(noise_med.outputs["Fac"], bump_med.inputs["Height"])
    nt.links.new(bump_fine.outputs["Normal"], bump_med.inputs["Normal"])

    if normal_png and Path(normal_png).exists() and not is_farfield:
        img_n = nt.nodes.new("ShaderNodeTexImage")
        img_n.image = bpy.data.images.load(str(normal_png))
        img_n.image.colorspace_settings.name = "Non-Color"
        img_n.extension = "EXTEND"
        nt.links.new(tex_coord.outputs["UV"], img_n.inputs["Vector"])
        nmap = nt.nodes.new("ShaderNodeNormalMap")
        nmap.inputs["Strength"].default_value = 0.36
        nt.links.new(img_n.outputs["Color"], nmap.inputs["Color"])
        nt.links.new(nmap.outputs["Normal"], bump_fine.inputs["Normal"])

    nt.links.new(bump_med.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def build_geological_rock_material(name, body="mars", rock_tone=0.0):
    """Photorealistic Martian basalt/sandstone or Lunar breccia rock shader with upward dust coat."""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.22 if body == "mars" else 0.14
    bsdf.inputs["Roughness"].default_value = 0.86 if body == "mars" else 0.92

    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    geom = nt.nodes.new("ShaderNodeNewGeometry")

    # Sharp Voronoi rock fracture & pitting pattern
    vor = nt.nodes.new("ShaderNodeTexVoronoi")
    vor.feature = "DISTANCE_TO_EDGE"
    vor.inputs["Scale"].default_value = 4.2
    nt.links.new(tex_coord.outputs["Object"], vor.inputs["Vector"])

    noise_pit = nt.nodes.new("ShaderNodeTexNoise")
    noise_pit.inputs["Scale"].default_value = 18.0
    noise_pit.inputs["Detail"].default_value = 12.0
    noise_pit.inputs["Roughness"].default_value = 0.78
    nt.links.new(tex_coord.outputs["Object"], noise_pit.inputs["Vector"])

    # Rock mineral base color (dark wind-scoured basalt / stratified sandstone)
    ramp_rock = nt.nodes.new("ShaderNodeValToRGB")
    if body == "mars":
        shift = 0.06 * rock_tone
        ramp_rock.color_ramp.elements[0].position = 0.20
        ramp_rock.color_ramp.elements[0].color = (0.14 + shift, 0.11 + shift * 0.7, 0.095 + shift * 0.5, 1.0)
        ramp_rock.color_ramp.elements[1].position = 0.82
        ramp_rock.color_ramp.elements[1].color = (0.34 + shift, 0.24 + shift * 0.8, 0.19 + shift * 0.6, 1.0)
    else:
        shift = 0.08 * rock_tone
        ramp_rock.color_ramp.elements[0].position = 0.20
        ramp_rock.color_ramp.elements[0].color = (0.16 + shift, 0.165 + shift, 0.175 + shift, 1.0)
        ramp_rock.color_ramp.elements[1].position = 0.82
        ramp_rock.color_ramp.elements[1].color = (0.50 + shift, 0.51 + shift, 0.53 + shift, 1.0)
    nt.links.new(noise_pit.outputs["Fac"], ramp_rock.inputs["Fac"])

    # Upward-facing dust accumulation mask (Geometry.Normal.Z > 0.58 modulated by noise)
    sep_n = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(geom.outputs["Normal"], sep_n.inputs["Vector"])
    map_dust = nt.nodes.new("ShaderNodeMapRange")
    map_dust.clamp = True
    map_dust.inputs["From Min"].default_value = 0.55
    map_dust.inputs["From Max"].default_value = 0.88
    nt.links.new(sep_n.outputs["Z"], map_dust.inputs["Value"])

    mul_dust = nt.nodes.new("ShaderNodeMath")
    mul_dust.operation = "MULTIPLY"
    nt.links.new(map_dust.outputs["Result"], mul_dust.inputs[0])
    nt.links.new(noise_pit.outputs["Fac"], mul_dust.inputs[1])

    mix_dust = nt.nodes.new("ShaderNodeMix")
    mix_dust.data_type = "RGBA"
    nt.links.new(mul_dust.outputs["Value"], mix_dust.inputs["Factor"])
    nt.links.new(ramp_rock.outputs["Color"], mix_dust.inputs["A"])
    if body == "mars":
        mix_dust.inputs["B"].default_value = (0.62, 0.38, 0.23, 1.0)  # Warm rusty Martian dust coat
    else:
        mix_dust.inputs["B"].default_value = (0.56, 0.57, 0.59, 1.0)  # Fine lunar dust

    # Darken crevices & ground-contact collar with Ambient Occlusion
    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 8
    ao.inputs["Distance"].default_value = 0.55
    mix_ao = nt.nodes.new("ShaderNodeMix")
    mix_ao.data_type = "RGBA"
    mix_ao.blend_type = "MULTIPLY"
    mix_ao.inputs["Factor"].default_value = 0.55
    nt.links.new(mix_dust.outputs["Result"], mix_ao.inputs["A"])
    nt.links.new(ao.outputs["AO"], mix_ao.inputs["B"])
    nt.links.new(mix_ao.outputs["Result"], bsdf.inputs["Base Color"])

    # Sharp fracture + pitted vesicular bump
    bump1 = nt.nodes.new("ShaderNodeBump")
    bump1.inputs["Strength"].default_value = 0.65
    bump1.inputs["Distance"].default_value = 0.04
    nt.links.new(vor.outputs["Distance"], bump1.inputs["Height"])

    bump2 = nt.nodes.new("ShaderNodeBump")
    bump2.inputs["Strength"].default_value = 0.55
    bump2.inputs["Distance"].default_value = 0.02
    nt.links.new(noise_pit.outputs["Fac"], bump2.inputs["Height"])
    nt.links.new(bump1.outputs["Normal"], bump2.inputs["Normal"])
    nt.links.new(bump2.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def create_fractured_rock_prototype(name, morphology="angular_basalt", seed=0, material=None, subdivisions=4):
    """Create a genuinely angular, Voronoi-chipped, high-res 3D rock mesh (ZERO smooth potatoes & ZERO low-poly facets!)."""
    rng = np.random.default_rng(seed)
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=int(subdivisions), radius=1.0)

    # 1. Carve crisp geological cleavage planes (flat angular rock facets + sharp ventifact keels)
    n_planes = 9 if morphology == "angular_basalt" else (7 if morphology == "fractured_slab" else 6)
    planes = []
    for _ in range(n_planes):
        v = rng.normal(size=3)
        v /= max(np.linalg.norm(v), 1e-6)
        if morphology == "fractured_slab":
            v[2] *= 1.8
            v /= max(np.linalg.norm(v), 1e-6)
        dist = float(rng.uniform(0.56, 0.88))
        planes.append((v, dist))

    # 2. Multi-frequency angular chipping + strata grooves for sedimentary slabs
    freq_vecs = rng.normal(size=(8, 3)) * rng.uniform(2.0, 6.5, size=(8, 1))
    freq_phases = rng.uniform(0.0, 2.0 * math.pi, size=8)
    freq_amps = rng.uniform(0.025, 0.085, size=8)

    for v in bm.verts:
        p = np.array([v.co.x, v.co.y, v.co.z], dtype=np.float64)
        for n_pl, d_pl in planes:
            proj = float(np.dot(p, n_pl))
            if proj > d_pl:
                p = p - (proj - d_pl) * 0.85 * n_pl
        disp = 0.0
        for fv, ph, amp in zip(freq_vecs, freq_phases, freq_amps):
            disp += amp * math.sin(float(np.dot(p, fv)) + ph)
        if morphology == "fractured_slab":
            disp += 0.06 * math.sin(p[2] * 16.0)
            p[2] *= 0.58
        p = p * (1.0 + disp)
        v.co = Vector((float(p[0]), float(p[1]), float(p[2])))

    coords = np.array([[v.co.x, v.co.y, v.co.z] for v in bm.verts], dtype=np.float64)
    center = 0.5 * (coords.min(axis=0) + coords.max(axis=0))
    half_ext = np.maximum(0.5 * (coords.max(axis=0) - coords.min(axis=0)), 1e-4)
    for v in bm.verts:
        v.co = Vector((
            float((v.co.x - center[0]) / half_ext[0]),
            float((v.co.y - center[1]) / half_ext[1]),
            float((v.co.z - center[2]) / half_ext[2]),
        ))

    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    # Smooth-shade high-res subdivided fracture geometry (sharp Voronoi/fBM bump gives micro-edges without triangle facets!)
    mesh.polygons.foreach_set("use_smooth", np.ones(len(mesh.polygons), dtype=bool))
    mesh.update()
    if material is not None:
        mesh.materials.append(material)
    return mesh


def setup_world_atmosphere(scene, body, sun_az_deg, sun_el_deg, enable_haze=True, haze_density=0.00048, earth_pos_xyz=None):
    """Build physically realistic Mars dusty sky + volumetric aerial perspective OR Lunar black vacuum."""
    world = bpy.data.worlds.new(f"PlanetaryWorld_{body}")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    # Sun direction vector pointing TOWARD sun in LLF (+X East, +Y North, +Z Up)
    az = math.radians(sun_az_deg)
    el = math.radians(sun_el_deg)
    sun_dir = Vector((math.cos(el) * math.sin(az), math.cos(el) * math.cos(az), math.sin(el))).normalized()

    # Create primary directional SUN lamp matching exact PDS3 ephemeris
    sun_data = bpy.data.lights.new(name="PlanetarySun", type="SUN")
    sun_data.energy = 6.2 if body == "mars" else 8.8
    sun_data.angle = math.radians(0.35 if body == "mars" else 0.53)
    sun_data.color = (1.0, 0.92, 0.82) if body == "mars" else (1.0, 0.99, 0.97)
    sun_obj = bpy.data.objects.new(name="PlanetarySun", object_data=sun_data)
    bpy.context.collection.objects.link(sun_obj)
    # In Blender, SUN shines along its local -Z axis -> align local +Z with sun_dir (pointing TO sun)!
    sun_obj.rotation_mode = "QUATERNION"
    sun_obj.rotation_quaternion = sun_dir.to_track_quat("Z", "Y")

    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tex_coord.outputs["Generated"], sep.inputs["Vector"])

    if body == "mars":
        # Physically calibrated Mars dusty Rayleigh+Mie butterscotch sky gradient
        ramp = nt.nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.interpolation = "B_SPLINE"
        e0 = ramp.color_ramp.elements[0]
        e0.position = 0.0
        e0.color = (0.36, 0.21, 0.13, 1.0)  # Ground bounce below horizon
        e1 = ramp.color_ramp.elements[1]
        e1.position = 0.04
        e1.color = (0.86, 0.62, 0.43, 1.0)  # Bright dusty ochre horizon Mie scattering band
        e2 = ramp.color_ramp.elements.new(0.22)
        e2.color = (0.72, 0.47, 0.32, 1.0)  # Mid-elevation butterscotch sky
        e3 = ramp.color_ramp.elements.new(0.65)
        e3.color = (0.48, 0.30, 0.22, 1.0)  # Deep dusty salmon zenith

        map_z = nt.nodes.new("ShaderNodeMapRange")
        map_z.clamp = True
        map_z.inputs["From Min"].default_value = -0.05
        map_z.inputs["From Max"].default_value = 0.85
        nt.links.new(sep.outputs["Z"], map_z.inputs["Value"])
        nt.links.new(map_z.outputs["Result"], ramp.inputs["Fac"])
        nt.links.new(ramp.outputs["Color"], bg.inputs["Color"])
        bg.inputs["Strength"].default_value = 1.35

        # Subtle volumetric aerial perspective haze over the 1.5 km Jezero/Gale basin!
        if enable_haze and haze_density > 0.0:
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 120.0))
            haze_obj = bpy.context.active_object
            haze_obj.name = "MarsAtmosphericHaze"
            haze_obj.scale = (1650.0, 1650.0, 320.0)
            hmat = bpy.data.materials.new("MarsHazeVolMat")
            hmat.use_nodes = True
            hnt = hmat.node_tree
            hnt.nodes.clear()
            hout = hnt.nodes.new("ShaderNodeOutputMaterial")
            pvol = hnt.nodes.new("ShaderNodeVolumePrincipled")
            pvol.inputs["Color"].default_value = (0.84, 0.58, 0.40, 1.0)
            pvol.inputs["Density"].default_value = float(haze_density)
            pvol.inputs["Anisotropy"].default_value = 0.62
            hnt.links.new(pvol.outputs["Volume"], hout.inputs["Volume"])
            haze_obj.data.materials.append(hmat)
    else:
        # Pitch-black airless lunar vacuum sky + crisp subtle pinpoint starfield + tiny cool Earthshine fill
        vor_star = nt.nodes.new("ShaderNodeTexVoronoi")
        vor_star.inputs["Scale"].default_value = 260.0
        nt.links.new(tex_coord.outputs["Generated"], vor_star.inputs["Vector"])

        ramp_star = nt.nodes.new("ShaderNodeValToRGB")
        ramp_star.color_ramp.elements[0].position = 0.0
        ramp_star.color_ramp.elements[0].color = (0.95, 0.97, 1.0, 1.0)
        ramp_star.color_ramp.elements[1].position = 0.048
        ramp_star.color_ramp.elements[1].color = (0.0, 0.0, 0.0, 1.0)
        nt.links.new(vor_star.outputs["Distance"], ramp_star.inputs["Fac"])

        # Gate stars strictly above horizon (Z > 0.03) and render ONLY for camera rays so PSRs stay pitch-dark!
        gt_hor = nt.nodes.new("ShaderNodeMath")
        gt_hor.operation = "GREATER_THAN"
        gt_hor.inputs[1].default_value = 0.03
        nt.links.new(sep.outputs["Z"], gt_hor.inputs[0])

        mul_star = nt.nodes.new("ShaderNodeMix")
        mul_star.data_type = "RGBA"
        mul_star.blend_type = "MULTIPLY"
        mul_star.inputs["Factor"].default_value = 1.0
        nt.links.new(ramp_star.outputs["Color"], mul_star.inputs["A"])
        nt.links.new(gt_hor.outputs["Value"], mul_star.inputs["B"])

        lp = nt.nodes.new("ShaderNodeLightPath")
        mix_vac = nt.nodes.new("ShaderNodeMixShader")
        bg_earth = nt.nodes.new("ShaderNodeBackground")
        bg_earth.inputs["Color"].default_value = (0.55, 0.68, 0.92, 1.0)
        bg_earth.inputs["Strength"].default_value = 0.012  # Faint ShadowCam-calibrated Earthshine fill!

        bg.inputs["Strength"].default_value = 2.2
        nt.links.new(mul_star.outputs["Result"], bg.inputs["Color"])
        nt.links.new(lp.outputs["Is Camera Ray"], mix_vac.inputs["Fac"])
        nt.links.new(bg_earth.outputs["Background"], mix_vac.inputs[1])
        nt.links.new(bg.outputs["Background"], mix_vac.inputs[2])
        nt.links.new(mix_vac.outputs["Shader"], out.inputs["Surface"])

        # Place a small, astronomically plausible glowing Blue-Marble Earth crescent low above the South Polar horizon!
        if earth_pos_xyz is not None:
            bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=32, radius=115.0, location=tuple(float(v) for v in earth_pos_xyz))
            earth_obj = bpy.context.active_object
            earth_obj.name = "EarthCrescent"
            earth_obj.data.polygons.foreach_set("use_smooth", np.ones(len(earth_obj.data.polygons), dtype=bool))
            emat = bpy.data.materials.new("EarthCrescentMat")
            emat.use_nodes = True
            ent = emat.node_tree
            ent.nodes.clear()
            eout = ent.nodes.new("ShaderNodeOutputMaterial")
            ebs = ent.nodes.new("ShaderNodeBsdfPrincipled")
            ebs.inputs["Roughness"].default_value = 0.72
            if "Specular IOR Level" in ebs.inputs:
                ebs.inputs["Specular IOR Level"].default_value = 0.25
            etc = ent.nodes.new("ShaderNodeTexCoord")
            enoise = ent.nodes.new("ShaderNodeTexNoise")
            enoise.inputs["Scale"].default_value = 3.2
            enoise.inputs["Detail"].default_value = 7.0
            enoise.inputs["Roughness"].default_value = 0.58
            ent.links.new(etc.outputs["Object"], enoise.inputs["Vector"])
            eramp = ent.nodes.new("ShaderNodeValToRGB")
            eramp.color_ramp.elements[0].position = 0.36
            eramp.color_ramp.elements[0].color = (0.04, 0.16, 0.48, 1.0)  # Deep ocean blue
            eramp.color_ramp.elements[1].position = 0.64
            eramp.color_ramp.elements[1].color = (0.85, 0.90, 0.96, 1.0)  # Bright cloud bands
            ent.links.new(enoise.outputs["Fac"], eramp.inputs["Fac"])
            ent.links.new(eramp.outputs["Color"], ebs.inputs["Base Color"])
            # Subtle sunlit Earth atmospheric limb boost so Earth glows cleanly like Apollo 8 Earthrise!
            if "Emission Color" in ebs.inputs:
                ent.links.new(eramp.outputs["Color"], ebs.inputs["Emission Color"])
                ebs.inputs["Emission Strength"].default_value = 0.45
            ent.links.new(ebs.outputs["BSDF"], eout.inputs["Surface"])
            earth_obj.data.materials.append(emat)


def polish_viper_materials_and_normals(meshes):
    """Upgrade VIPER.glb polar solar panels (crisp GaAs cell grid, zero jagged triangles), MLI gold foil, and dusty brushed-titanium wheels."""
    for m_obj in meshes:
        if "chassis" in m_obj.name.lower():
            # Split sharp spacecraft edges (>28 deg) so flat solar/thermal panels NEVER exhibit diagonal triangle shading bleed!
            mod = m_obj.modifiers.new(name="EdgeSplitClean", type="EDGE_SPLIT")
            mod.split_angle = math.radians(28.0)
            mod.use_edge_angle = True
            # Keep solar panel faces cleanly flat-shaded
            solar_slots = {idx for idx, mat in enumerate(m_obj.data.materials) if mat and "solar" in mat.name.lower()}
            if solar_slots:
                for poly in m_obj.data.polygons:
                    if poly.material_index in solar_slots:
                        poly.use_smooth = False
            m_obj.data.update()

    for mat in bpy.data.materials:
        mname = mat.name.lower()
        if "viper_solar_array" in mname:
            mat.use_nodes = True
            nt = mat.node_tree
            nt.nodes.clear()
            out = nt.nodes.new("ShaderNodeOutputMaterial")
            bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
            nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
            tc = nt.nodes.new("ShaderNodeTexCoord")
            # Photorealistic GaAs photovoltaic solar-cell wafer grid + fine metallic silver busbars!
            brick = nt.nodes.new("ShaderNodeTexBrick")
            brick.offset = 0.0
            brick.inputs["Scale"].default_value = 26.0
            brick.inputs["Mortar Size"].default_value = 0.045
            brick.inputs["Mortar Smooth"].default_value = 0.08
            brick.inputs["Brick Width"].default_value = 0.65
            brick.inputs["Row Height"].default_value = 0.35
            brick.inputs["Color1"].default_value = (0.014, 0.036, 0.095, 1.0)   # Deep GaAs photovoltaic silicon blue
            brick.inputs["Color2"].default_value = (0.020, 0.048, 0.120, 1.0)
            brick.inputs["Mortar"].default_value = (0.42, 0.45, 0.50, 1.0)      # Fine silver interconnect busbars
            nt.links.new(tc.outputs["Object"], brick.inputs["Vector"])
            nt.links.new(brick.outputs["Color"], bsdf.inputs["Base Color"])
            bsdf.inputs["Metallic"].default_value = 0.45
            bsdf.inputs["Roughness"].default_value = 0.22
            if "Coat Weight" in bsdf.inputs:
                bsdf.inputs["Coat Weight"].default_value = 0.65
                bsdf.inputs["Coat Roughness"].default_value = 0.12
            bump = nt.nodes.new("ShaderNodeBump")
            bump.inputs["Strength"].default_value = 0.12
            bump.inputs["Distance"].default_value = 0.004
            nt.links.new(brick.outputs["Fac"], bump.inputs["Height"])
            nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
        elif "viper_kapton_gold" in mname:
            mat.use_nodes = True
            nt = mat.node_tree
            bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if bsdf is not None:
                bsdf.inputs["Base Color"].default_value = (0.76, 0.54, 0.11, 1.0)
                bsdf.inputs["Metallic"].default_value = 0.90
                bsdf.inputs["Roughness"].default_value = 0.28
                tc = nt.nodes.new("ShaderNodeTexCoord")
                nz = nt.nodes.new("ShaderNodeTexNoise")
                nz.inputs["Scale"].default_value = 34.0
                nz.inputs["Detail"].default_value = 6.0
                nz.inputs["Roughness"].default_value = 0.55
                nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
                bmp = nt.nodes.new("ShaderNodeBump")
                bmp.inputs["Strength"].default_value = 0.16
                bmp.inputs["Distance"].default_value = 0.008
                nt.links.new(nz.outputs["Fac"], bmp.inputs["Height"])
                nt.links.new(bmp.outputs["Normal"], bsdf.inputs["Normal"])
        elif "viper_titanium_grouser_wheel" in mname:
            mat.use_nodes = True
            nt = mat.node_tree
            nt.nodes.clear()
            out = nt.nodes.new("ShaderNodeOutputMaterial")
            bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
            nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
            tc = nt.nodes.new("ShaderNodeTexCoord")
            sep = nt.nodes.new("ShaderNodeSeparateXYZ")
            nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])
            # Brushed titanium micro-roughness + fine matte dark lunar regolith dust coating lower wheel tread!
            nz_brush = nt.nodes.new("ShaderNodeTexNoise")
            nz_brush.inputs["Scale"].default_value = 95.0
            nz_brush.inputs["Detail"].default_value = 8.0
            nt.links.new(tc.outputs["Object"], nz_brush.inputs["Vector"])

            dust_mask = nt.nodes.new("ShaderNodeMapRange")
            dust_mask.clamp = True
            dust_mask.inputs["From Min"].default_value = 0.10
            dust_mask.inputs["From Max"].default_value = 0.58
            dust_mask.inputs["To Min"].default_value = 0.72
            dust_mask.inputs["To Max"].default_value = 0.08
            nt.links.new(sep.outputs["Z"], dust_mask.inputs["Value"])

            mix_c = nt.nodes.new("ShaderNodeMix")
            mix_c.data_type = "RGBA"
            mix_c.inputs["A"].default_value = (0.34, 0.36, 0.39, 1.0)  # Brushed titanium
            mix_c.inputs["B"].default_value = (0.09, 0.095, 0.10, 1.0)  # Clinging dark lunar regolith dust
            nt.links.new(dust_mask.outputs["Result"], mix_c.inputs["Factor"])
            nt.links.new(mix_c.outputs["Result"], bsdf.inputs["Base Color"])

            map_m = nt.nodes.new("ShaderNodeMapRange")
            map_m.clamp = True
            map_m.inputs["From Min"].default_value = 0.0
            map_m.inputs["From Max"].default_value = 1.0
            map_m.inputs["To Min"].default_value = 0.84
            map_m.inputs["To Max"].default_value = 0.08
            nt.links.new(dust_mask.outputs["Result"], map_m.inputs["Value"])
            nt.links.new(map_m.outputs["Result"], bsdf.inputs["Metallic"])

            map_r = nt.nodes.new("ShaderNodeMapRange")
            map_r.clamp = True
            map_r.inputs["From Min"].default_value = 0.0
            map_r.inputs["From Max"].default_value = 1.0
            map_r.inputs["To Min"].default_value = 0.34
            map_r.inputs["To Max"].default_value = 0.94
            nt.links.new(dust_mask.outputs["Result"], map_r.inputs["Value"])
            nt.links.new(map_r.outputs["Result"], bsdf.inputs["Roughness"])

            bmp = nt.nodes.new("ShaderNodeBump")
            bmp.inputs["Strength"].default_value = 0.22
            bmp.inputs["Distance"].default_value = 0.005
            nt.links.new(nz_brush.outputs["Fac"], bmp.inputs["Height"])
            nt.links.new(bmp.outputs["Normal"], bsdf.inputs["Normal"])


def import_and_ground_rover_glb(glb_path, target_length_m, pos_xyz, yaw_rad, pitch_rad, roll_rad, sink_m=0.018, rot_mat_3x3=None):
    """Import official public-domain NASA .glb rover (standardized uniform Z-up, +Y forward, Z_min=0) flush on terrain."""
    if not glb_path or not Path(glb_path).exists():
        print("[Blender Cinema] No rover GLB supplied; skipping rover placement.")
        return None

    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(glb_path))
    imported = [o for o in bpy.data.objects if o not in before]
    meshes = [o for o in imported if o.type == "MESH"]
    if not meshes:
        return None

    pivot = bpy.data.objects.new("NASA_Rover_Root", None)
    bpy.context.collection.objects.link(pivot)
    roots = [o for o in imported if o.parent is None]
    for r in roots:
        r.parent = pivot

    bpy.context.view_layer.update()

    # Measure combined world-space bounding box
    mins = np.array([1e9, 1e9, 1e9], dtype=np.float64)
    maxs = np.array([-1e9, -1e9, -1e9], dtype=np.float64)
    for m in meshes:
        for corner in m.bound_box:
            wc = m.matrix_world @ Vector(corner)
            mins = np.minimum(mins, [wc.x, wc.y, wc.z])
            maxs = np.maximum(maxs, [wc.x, wc.y, wc.z])
    ext = maxs - mins
    horiz_span = max(float(ext[0]), float(ext[1]), 1e-4)
    # Normalized NASA GLBs are already scaled in real meters (1.0 - 4.5 m), centered XY, Z_min = 0.000, Forward = +Y
    if 1.0 <= horiz_span <= 4.5:
        scale = 1.0
    else:
        scale = float(target_length_m) / horiz_span

    cx, cy, zmin = 0.5 * (mins[0] + maxs[0]), 0.5 * (mins[1] + maxs[1]), mins[2]
    for r in roots:
        r.location = Vector((r.location.x - cx, r.location.y - cy, r.location.z - zmin))

    pivot.scale = (scale, scale, scale)
    if rot_mat_3x3 is not None:
        # Exact orthonormal basis matrix (cols = local +X right, +Y forward, +Z terrain normal) -> zero Euler ambiguity!
        m3 = Matrix([
            [float(rot_mat_3x3[0][0]), float(rot_mat_3x3[0][1]), float(rot_mat_3x3[0][2])],
            [float(rot_mat_3x3[1][0]), float(rot_mat_3x3[1][1]), float(rot_mat_3x3[1][2])],
            [float(rot_mat_3x3[2][0]), float(rot_mat_3x3[2][1]), float(rot_mat_3x3[2][2])],
        ])
        pivot.rotation_mode = "QUATERNION"
        pivot.rotation_quaternion = m3.to_quaternion()
    else:
        pivot.rotation_mode = "YXZ"
        pivot.rotation_euler = Euler((pitch_rad, roll_rad, yaw_rad - 0.5 * math.pi), "YXZ")
    pivot.location = Vector((float(pos_xyz[0]), float(pos_xyz[1]), float(pos_xyz[2] - sink_m)))
    if "viper" in Path(glb_path).name.lower():
        polish_viper_materials_and_normals(meshes)
    bpy.context.view_layer.update()
    print(f"[Blender Cinema] Grounded NASA rover {Path(glb_path).name}: ext={tuple(round(v,2) for v in ext)}, scale={scale:.3f}, pos={tuple(round(v,2) for v in pos_xyz)}")
    return pivot


def build_camera(name, pos_xyz, target_xyz, fov_deg=55.0, fstop=5.6):
    cam_data = bpy.data.cameras.new(name=name)
    cam_data.lens_unit = "FOV"
    cam_data.angle = math.radians(float(fov_deg))
    cam_data.clip_start = 0.08
    cam_data.clip_end = 15000.0
    cam_obj = bpy.data.objects.new(name=name, object_data=cam_data)
    bpy.context.collection.objects.link(cam_obj)
    cam_obj.location = Vector([float(v) for v in pos_xyz])
    direction = (Vector([float(v) for v in target_xyz]) - cam_obj.location).normalized()
    cam_obj.rotation_mode = "QUATERNION"
    cam_obj.rotation_quaternion = direction.to_track_quat("-Z", "Y")
    return cam_obj


def main():
    cfg = parse_cli_json()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    body = cfg["body"]

    # 1. Atmosphere & exact PDS3 Sun (+ subtle Earth crescent for Lunar South Pole!)
    setup_world_atmosphere(
        scene,
        body=body,
        sun_az_deg=cfg["sun_az_deg"],
        sun_el_deg=cfg["sun_el_deg"],
        enable_haze=cfg.get("enable_volumetric_haze", True),
        haze_density=cfg.get("mars_haze_density", 0.00048),
        earth_pos_xyz=cfg.get("earth_pos_xyz"),
    )

    # 2. Hero 0.25m SfS Terrain + Stitched Far-Field Horizon Skirt (sharing exact farfield_rgb_lin for seamless edge blend!)
    hero_obj = build_mesh_from_npz("HeroTerrain_SfS", cfg["hero_npz"], smooth=True)
    hero_mat = build_terrain_material(
        "HeroTerrainMat",
        cfg.get("albedo_png"),
        cfg.get("normal_png"),
        cfg.get("rough_png"),
        body=body,
        is_farfield=False,
        farfield_rgb_lin=cfg.get("farfield_rgb_lin"),
    )
    hero_obj.data.materials.append(hero_mat)

    if cfg.get("farfield_npz") and Path(cfg["farfield_npz"]).exists():
        ff_obj = build_mesh_from_npz("FarfieldHorizonSkirt", cfg["farfield_npz"], smooth=True)
        ff_mat = build_terrain_material(
            "FarfieldMat", None, None, None, body=body, is_farfield=True, farfield_rgb_lin=cfg.get("farfield_rgb_lin")
        )
        ff_obj.data.materials.append(ff_mat)

    # 3. Geologically Fractured 3D Rock Prototypes & Instanced Boulders (ZERO smooth potatoes!)
    rock_mats = [
        build_geological_rock_material(f"RockMat_{k}", body=body, rock_tone=(k - 1) * 0.45)
        for k in range(3)
    ]
    prototypes = {}
    for morph in ("angular_basalt", "fractured_slab", "subrounded_sedimentary"):
        prototypes[morph] = [
            create_fractured_rock_prototype(f"Proto_{morph}_{j}", morphology=morph, seed=100 + j * 17 + hash(morph) % 97, material=rock_mats[j % 3])
            for j in range(4)
        ]

    boulders = cfg.get("boulders", [])
    b_coll = bpy.data.collections.new("FracturedBoulders")
    scene.collection.children.link(b_coll)
    for idx, b in enumerate(boulders):
        morph = b.get("morphology", "angular_basalt")
        if morph not in prototypes:
            morph = "angular_basalt"
        mesh_data = prototypes[morph][idx % len(prototypes[morph])]
        b_obj = bpy.data.objects.new(f"Boulder_{idx:03d}", mesh_data)
        b_coll.objects.link(b_obj)
        a, bb, c = b["semi_axes_m"]
        b_obj.location = Vector((float(b["x_m"]), float(b["y_m"]), float(b["z_center_m"])))
        b_obj.scale = Vector((float(a), float(bb), float(c)))
        b_obj.rotation_euler = Euler((float(b.get("tilt_x", 0.0)), float(b.get("tilt_y", 0.0)), math.radians(float(b["yaw_deg"]))), "XYZ")

    # 4. Multi-Scale Golombek 3cm - 25cm Angular Gravel/Cobble Scatter (10,000+ real Cycles instances!)
    gravel_pts = cfg.get("gravel_instances", [])
    if gravel_pts:
        g_coll = bpy.data.collections.new("GolombekGravel")
        scene.collection.children.link(g_coll)
        g_protos = [
            create_fractured_rock_prototype(f"GravelProto_{k}", morphology="angular_basalt", seed=900 + k * 31, material=rock_mats[k % 3], subdivisions=2)
            for k in range(6)
        ]
        for gi, gp in enumerate(gravel_pts):
            g_obj = bpy.data.objects.new(f"Grv_{gi:05d}", g_protos[gi % len(g_protos)])
            g_coll.objects.link(g_obj)
            g_obj.location = Vector((gp[0], gp[1], gp[2]))
            g_obj.scale = Vector((gp[3], gp[4], gp[5]))
            g_obj.rotation_euler = Euler((gp[6], gp[7], gp[8]), "XYZ")

    # 5. Official Public-Domain NASA 3D CAD Rover
    rover_info = cfg.get("rover")
    rover_objs = []
    if rover_info:
        before_r = set(bpy.data.objects)
        import_and_ground_rover_glb(
            glb_path=rover_info.get("glb_path"),
            target_length_m=rover_info.get("target_length_m", 2.99),
            pos_xyz=rover_info["pos_xyz"],
            yaw_rad=rover_info["yaw_rad"],
            pitch_rad=rover_info["pitch_rad"],
            roll_rad=rover_info["roll_rad"],
            sink_m=rover_info.get("sink_m", 0.012),
            rot_mat_3x3=rover_info.get("rot_mat_3x3"),
        )
        rover_objs = [o for o in bpy.data.objects if o not in before_r]

    # 6. Render Hero Stills (hiding self-rover during ego-mast NavcamCAHVOR shots!)
    for shot in cfg.get("still_shots", []):
        hide_rover = bool(shot.get("hide_rover", False))
        for ro in rover_objs:
            ro.hide_render = hide_rover
        setup_cycles_optix(scene, shot["res"], shot["spp"])
        cam = build_camera(shot["name"], shot["pos_xyz"], shot["target_xyz"], fov_deg=shot.get("fov_deg", 52.0))
        scene.camera = cam
        out_p = Path(shot["out_png"])
        out_p.parent.mkdir(parents=True, exist_ok=True)
        scene.render.filepath = str(out_p)
        bpy.ops.render.render(write_still=True)
        print(f"[Blender Cinema] Rendered still: {out_p}")
    for ro in rover_objs:
        ro.hide_render = False

    # 7. Render Cinema Flythrough Frame Sequence (for ffmpeg 30fps MP4 encoding)
    vid = cfg.get("video_shot")
    if vid:
        setup_cycles_optix(scene, vid["res"], vid["spp"])
        frames_dir = Path(vid["frames_dir"])
        frames_dir.mkdir(parents=True, exist_ok=True)
        cam = build_camera("CinemaFlyCam", vid["keyframes"][0]["pos"], vid["keyframes"][0]["target"], fov_deg=vid.get("fov_deg", 48.0))
        scene.camera = cam
        for fi, kf in enumerate(vid["keyframes"]):
            cam.location = Vector([float(v) for v in kf["pos"]])
            direction = (Vector([float(v) for v in kf["target"]]) - cam.location).normalized()
            cam.rotation_quaternion = direction.to_track_quat("-Z", "Y")
            scene.render.filepath = str(frames_dir / f"frame_{fi:04d}.png")
            bpy.ops.render.render(write_still=True)
        print(f"[Blender Cinema] Rendered {len(vid['keyframes'])} video frames into {frames_dir}")


if __name__ == "__main__":
    main()
'''


def _sample_golombek_gravel(
    dtm: DTMGrid,
    focus_xy: tuple[float, float],
    count: int = 5500,
    rover_xy: Optional[tuple[float, float]] = None,
    seed: int = 42,
) -> list[list[float]]:
    """Sample thousands of 3 cm - 25 cm angular stones obeying Golombek SFD around hero camera/rover."""
    rng = np.random.default_rng(seed)
    fx, fy = focus_xy
    half_x = 0.46 * dtm.size_x_m
    half_y = 0.46 * dtm.size_y_m

    # 70% concentrated in a rich 45 m radius around rover/foreground, 30% across full tile
    n_near = int(0.70 * count)
    n_far = count - n_near

    r_near = np.sqrt(rng.uniform(0.0, 1.0, size=n_near)) * min(45.0, half_x)
    th_near = rng.uniform(0.0, 2.0 * math.pi, size=n_near)
    xs_near = np.clip(fx + r_near * np.cos(th_near), -half_x, half_x)
    ys_near = np.clip(fy + r_near * np.sin(th_near), -half_y, half_y)

    xs_far = rng.uniform(-half_x, half_x, size=n_far)
    ys_far = rng.uniform(-half_y, half_y, size=n_far)

    xs = np.concatenate([xs_near, xs_far])
    ys = np.concatenate([ys_near, ys_far])

    # Golombek power-law diameter sampling D in [0.035 m, 0.24 m]
    u = rng.uniform(0.0, 1.0, size=count)
    d_min, d_max = 0.035, 0.24
    alpha = 2.6
    diams = (d_min ** (-alpha) + u * (d_max ** (-alpha) - d_min ** (-alpha))) ** (-1.0 / alpha)

    out: list[list[float]] = []
    for i in range(count):
        gx, gy = float(xs[i]), float(ys[i])
        if rover_xy is not None and math.hypot(gx - rover_xy[0], gy - rover_xy[1]) < 1.35:
            continue
        gz = dtm.sample_height(gx, gy, local=True)
        d = float(diams[i])
        a = 0.5 * d * float(rng.uniform(0.9, 1.35))
        b = 0.5 * d * float(rng.uniform(0.65, 1.05))
        c = 0.5 * d * float(rng.uniform(0.38, 0.72))
        # Embed bottom 35% firmly into regolith
        zc = gz + 0.30 * c
        rx, ry, rz = float(rng.uniform(-0.35, 0.35)), float(rng.uniform(-0.35, 0.35)), float(rng.uniform(0.0, 2.0 * math.pi))
        out.append([round(gx, 3), round(gy, 3), round(zc, 3), round(a, 4), round(b, 4), round(c, 4), round(rx, 3), round(ry, 3), round(rz, 3)])
    return out


def _build_smooth_flythrough_keyframes(
    dtm: DTMGrid,
    rover_xy: tuple[float, float],
    rover_yaw_rad: float,
    num_frames: int = 300,
    radius_start_m: float = 16.0,
    radius_end_m: float = 9.5,
    height_start_m: float = 7.2,
    height_end_m: float = 2.6,
    sweep_deg: float = 135.0,
) -> list[dict[str, list[float]]]:
    """Generate a smooth cinema camera crane-orbit -> low-altitude rover-chase trajectory."""
    rx, ry = rover_xy
    rz = dtm.sample_height(rx, ry, local=True)
    # Start slightly behind-left of rover, sweep smoothly around front-quarter while descending to Mastcam eye level
    ang0 = rover_yaw_rad + math.radians(145.0)
    ang1 = ang0 + math.radians(sweep_deg)
    kfs: list[dict[str, list[float]]] = []
    for i in range(num_frames):
        t = i / max(num_frames - 1, 1)
        # Smooth ease-in-out S-curve
        s = t * t * (3.0 - 2.0 * t)
        ang = ang0 + (ang1 - ang0) * s
        rad = radius_start_m * (1.0 - s) + radius_end_m * s
        h_rel = height_start_m * (1.0 - s) + height_end_m * s
        cx = rx + rad * math.cos(ang)
        cy = ry + rad * math.sin(ang)
        cz_ground = dtm.sample_height(cx, cy, local=True)
        cz = max(cz_ground + 1.35, rz + h_rel)
        # Target glides smoothly onto rover chassis center + slightly upward toward horizon as camera descends
        tx = rx + 1.4 * math.cos(rover_yaw_rad) * s
        ty = ry + 1.4 * math.sin(rover_yaw_rad) * s
        tz_base = rz + 1.05 + 0.35 * s
        tz = max(tz_base, cz - 0.30) if s > 0.65 else tz_base
        kfs.append({"pos": [round(cx, 3), round(cy, 3), round(cz, 3)], "target": [round(tx, 3), round(ty, 3), round(tz, 3)]})
    return kfs


def render_cinema_site(
    dtm_path: str | Path,
    ortho_path: str | Path,
    out_dir: str | Path,
    site_id: str,
    config: CinemaRenderConfig,
    sfs_dir: Optional[str | Path] = None,
    farfield_dtm_path: Optional[str | Path] = None,
    boulders: Sequence[Any] = (),
    waypoints_xy: Sequence[tuple[float, float]] = (),
    cahvor_json_path: Optional[str | Path] = None,
    real_navcam_png: Optional[str | Path] = None,
    render_video: bool = False,
    video_filename: Optional[str] = None,
) -> dict[str, Any]:
    """Compile and render film-grade Blender 4.2 Cycles OPTIX stills (+ optional 10s 30fps MP4)."""
    ensure_cache_env()
    import cv2

    t0 = time.perf_counter()
    blender_bin = _discover_blender_bin(config.blender_bin)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = Path(tempfile.mkdtemp(prefix=f"astro_cinema_{site_id}_"))

    try:
        # 1. Load 0.25m SfS micro-DTM if available (preferred!), else fallback to stereo DTM
        sfs_p = Path(sfs_dir) if sfs_dir else None
        if sfs_p and (sfs_p / "sfs_dtm_25cm.tif").exists():
            hero_dtm = DTMGrid.from_geotiff(sfs_p / "sfs_dtm_25cm.tif")
            normal_png = str(sfs_p / "sfs_normal_25cm.png") if (sfs_p / "sfs_normal_25cm.png").exists() else None
            rough_png = str(sfs_p / "sfs_roughness_25cm.png") if (sfs_p / "sfs_roughness_25cm.png").exists() else None
            ao_arr = cv2.imread(str(sfs_p / "sfs_ao_25cm.png"), cv2.IMREAD_GRAYSCALE) if (sfs_p / "sfs_ao_25cm.png").exists() else None
            sfs_used = True
        else:
            hero_dtm = DTMGrid.from_geotiff(dtm_path)
            normal_png, rough_png, ao_arr = None, None, None
            sfs_used = False

        z_hero = hero_dtm.elevation_local_m.astype(np.float32)
        h_h, w_h = z_hero.shape

        # 2. Build Mastcam-Z / Apollo color-graded RGB albedo aligned to hero DTM
        ortho = load_ortho_gray(ortho_path)
        if ortho.shape != (h_h, w_h):
            ortho = cv2.resize(ortho, (w_h, h_h), interpolation=cv2.INTER_AREA)
        if ao_arr is not None:
            ao_f = cv2.resize(ao_arr.astype(np.float32) / 255.0, (w_h, h_h), interpolation=cv2.INTER_LINEAR)
        else:
            ao_f = None
        gy, gx = np.gradient(z_hero.astype(np.float64), hero_dtm.dy_m, hero_dtm.dx_m)
        slope_deg = np.degrees(np.arctan(np.hypot(gx, gy))).astype(np.float32)
        albedo_rgb = _colorize_planetary_albedo(ortho, ao_f, slope_deg, body=config.body)

        # 3. Determine hero rover pose with STRICT 6-wheel (or 4-wheel VIPER) ground-contact check!
        tw = config.wheel_track_width_m or (2.20 if config.body == "mars" else 1.25)
        rover_len = config.rover_target_length_m or (2.99 if config.rover_name.lower() != "viper" else 1.50)
        long_fracs = (-0.42, 0.0, 0.42) if config.body == "mars" else (-0.40, 0.40)

        def _fit_wheels_at(x0: float, y0: float, yaw0: float):
            fx0, fy0 = math.cos(yaw0), math.sin(yaw0)
            rx0, ry0 = fy0, -fx0
            hw = 0.50 * tw
            wpts = [
                (x0 + sf * rover_len * fx0 + sw * hw * rx0, y0 + sf * rover_len * fy0 + sw * hw * ry0)
                for sf in long_fracs
                for sw in (-1.0, 1.0)
            ]
            A0 = np.array([[px, py, 1.0] for px, py in (wpts + [(x0, y0)])], dtype=np.float64)
            b0 = np.array([hero_dtm.sample_height(px, py, local=True) for px, py in (wpts + [(x0, y0)])], dtype=np.float64)
            c0, _, _, _ = np.linalg.lstsq(A0, b0, rcond=None)
            res0 = A0 @ c0 - b0
            max_gap = float(np.max(np.abs(res0[:-1])))
            return wpts, c0, max_gap

        if len(waypoints_xy) >= 2:
            # Scan candidate real traverse points [30%..82%] to select the locally flattest 6-wheel contact pose (<3cm gap!)
            n_wp = len(waypoints_xy)
            lo_i = max(1, int(0.30 * n_wp))
            hi_i = min(n_wp - 1, max(lo_i, int(0.82 * n_wp)))
            best_pose = None
            for cand_i in range(lo_i, hi_i + 1):
                cx_w, cy_w = float(waypoints_xy[cand_i][0]), float(waypoints_xy[cand_i][1])
                if abs(cx_w) > 0.38 * hero_dtm.size_x_m or abs(cy_w) > 0.38 * hero_dtm.size_y_m:
                    continue
                px_p, py_p = float(waypoints_xy[cand_i - 1][0]), float(waypoints_xy[cand_i - 1][1])
                if math.hypot(cx_w - px_p, cy_w - py_p) < 1e-4:
                    continue
                cyaw = math.atan2(cy_w - py_p, cx_w - px_p)
                _, _, mgap = _fit_wheels_at(cx_w, cy_w, cyaw)
                frac_i = cand_i / max(n_wp - 1, 1)
                cost = mgap + 0.025 * abs(frac_i - 0.65)
                if best_pose is None or cost < best_pose[0]:
                    best_pose = (cost, cand_i, cx_w, cy_w, cyaw)
            if best_pose is not None:
                _, r_idx, rx, ry, rover_yaw = best_pose
            else:
                r_idx = max(1, min(n_wp - 1, int(0.65 * n_wp)))
                rx, ry = float(waypoints_xy[r_idx][0]), float(waypoints_xy[r_idx][1])
                px_p, py_p = float(waypoints_xy[r_idx - 1][0]), float(waypoints_xy[r_idx - 1][1])
                rover_yaw = math.atan2(ry - py_p, rx - px_p)
            track_pts = list(waypoints_xy[: r_idx + 1])
            z_hero, albedo_rgb = _impress_wheel_tracks(
                z_hero,
                albedo_rgb,
                hero_dtm.size_x_m,
                hero_dtm.size_y_m,
                track_pts,
                track_width_m=tw,
                wheel_width_m=0.46 if config.body == "mars" else 0.30,
                rut_depth_m=0.048 if config.body == "mars" else 0.032,
                body=config.body,
            )
            hero_dtm = DTMGrid(
                elevation_m=z_hero.astype(np.float64) + hero_dtm.z_offset_m,
                z_offset_m=hero_dtm.z_offset_m,
                size_x_m=hero_dtm.size_x_m,
                size_y_m=hero_dtm.size_y_m,
                dx_m=hero_dtm.dx_m,
                dy_m=hero_dtm.dy_m,
                center_proj_x=hero_dtm.center_proj_x,
                center_proj_y=hero_dtm.center_proj_y,
                crs_wkt=hero_dtm.crs_wkt,
                source_path=hero_dtm.source_path,
            )
        else:
            rx, ry = 0.0, 0.0
            rover_yaw = math.radians(35.0)

        # Fit exact least-squares ground contact plane through ALL 6 (or 4 VIPER) wheel footprints + center!
        fx_v, fy_v = math.cos(rover_yaw), math.sin(rover_yaw)
        wheel_pts, coef_pl, max_wheel_gap_m = _fit_wheels_at(rx, ry, rover_yaw)
        dz_dx, dz_dy, c_pl = float(coef_pl[0]), float(coef_pl[1]), float(coef_pl[2])
        rz = float(dz_dx * rx + dz_dy * ry + c_pl)

        # Mold local soft regolith sand berms + dark grouser contact patches directly under EVERY wheel
        # so ALL 6 (or 4) wheels sit embedded 2-3 cm firmly in planetary regolith (ZERO floating wheels EVER!)
        xs_h = np.linspace(-0.5 * hero_dtm.size_x_m, 0.5 * hero_dtm.size_x_m, w_h, dtype=np.float64)
        ys_h = np.linspace(0.5 * hero_dtm.size_y_m, -0.5 * hero_dtm.size_y_m, h_h, dtype=np.float64)
        xx_h, yy_h = np.meshgrid(xs_h, ys_h)
        z_plane_grid = dz_dx * xx_h + dz_dy * yy_h + c_pl
        embed_m = 0.024 if config.body == "mars" else 0.018
        for wx, wy in wheel_pts:
            dist2 = (xx_h - wx) ** 2 + (yy_h - wy) ** 2
            # Smooth Gaussian regolith contact mound (sigma=0.48m) raising any tiny dip right under each tire
            w_g = np.exp(-dist2 / (2.0 * 0.48 * 0.48))
            mask_w = dist2 <= (1.35 ** 2)
            if np.any(mask_w):
                target_z_w = z_plane_grid[mask_w] + embed_m
                # Gently conform local terrain toward tire contact plane so wheel neither floats nor buries deeply
                z_hero[mask_w] = (z_hero[mask_w] * (1.0 - w_g[mask_w]) + target_z_w * w_g[mask_w]).astype(np.float32)
                # Darken compressed contact patch directly beneath tire tread
                w_dark = np.exp(-dist2[mask_w] / (2.0 * 0.28 * 0.28)) * 0.26
                albedo_rgb[mask_w] = albedo_rgb[mask_w] * (1.0 - w_dark[:, None])

        # Refresh hero_dtm with wheel-conformed regolith
        hero_dtm = DTMGrid(
            elevation_m=z_hero.astype(np.float64) + hero_dtm.z_offset_m,
            z_offset_m=hero_dtm.z_offset_m,
            size_x_m=hero_dtm.size_x_m,
            size_y_m=hero_dtm.size_y_m,
            dx_m=hero_dtm.dx_m,
            dy_m=hero_dtm.dy_m,
            center_proj_x=hero_dtm.center_proj_x,
            center_proj_y=hero_dtm.center_proj_y,
            crs_wkt=hero_dtm.crs_wkt,
            source_path=hero_dtm.source_path,
        )

        # Orthonormal rover basis: +Z = surface normal, +Y = forward heading on tangent plane, +X = right
        z_ax = np.array([-dz_dx, -dz_dy, 1.0], dtype=np.float64)
        z_ax /= max(float(np.linalg.norm(z_ax)), 1e-9)
        h_vec = np.array([fx_v, fy_v, 0.0], dtype=np.float64)
        y_ax = h_vec - float(np.dot(h_vec, z_ax)) * z_ax
        y_ax /= max(float(np.linalg.norm(y_ax)), 1e-9)
        x_ax = np.cross(y_ax, z_ax)
        x_ax /= max(float(np.linalg.norm(x_ax)), 1e-9)
        # Columns are local (+X, +Y, +Z) in world coordinates
        rot_mat_3x3 = np.column_stack([x_ax, y_ax, z_ax]).tolist()
        rover_pitch = float(math.asin(np.clip(y_ax[2], -1.0, 1.0)))
        rover_roll = float(math.asin(np.clip(-x_ax[2], -1.0, 1.0)))
        # Compute linear mean RGB of hero albedo so FarfieldMat blends seamlessly with ZERO brightness step!
        mean_srgb = np.mean(albedo_rgb.reshape(-1, 3), axis=0)
        farfield_rgb_lin = [round(float(np.clip(c, 0.02, 0.98) ** 2.2), 4) for c in mean_srgb]

        albedo_png = work_dir / "hero_albedo_rgb.png"
        cv2.imwrite(str(albedo_png), cv2.cvtColor((albedo_rgb * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR))

        hero_npz = _export_terrain_npz(z_hero, hero_dtm.size_x_m, hero_dtm.size_y_m, work_dir / "hero_terrain.npz")

        # 4. Prepare C1-continuous stitched far-field horizon terrain NPZ (ZERO straight edge cliff/seam!)
        ff_npz_str: Optional[str] = None
        ff_grid_obj: Optional[DTMGrid] = None
        ff_dx_c, ff_dy_c, ff_dz_tie = 0.0, 0.0, 0.0
        if farfield_dtm_path and Path(farfield_dtm_path).exists():
            ff = DTMGrid.from_geotiff(farfield_dtm_path)
            ff_grid_obj = ff
            z_ff = ff.elevation_m - hero_dtm.z_offset_m
            dx_c = float(ff.center_proj_x - hero_dtm.center_proj_x)
            dy_c = float(ff.center_proj_y - hero_dtm.center_proj_y)
            if abs(dx_c) > 15000.0 or abs(dy_c) > 15000.0:
                dx_c, dy_c = 0.0, 0.0
            ff_dx_c, ff_dy_c = dx_c, dy_c
            hf, wf = z_ff.shape
            xs_f = np.linspace(-0.5 * ff.size_x_m, 0.5 * ff.size_x_m, wf) + dx_c
            ys_f = np.linspace(0.5 * ff.size_y_m, -0.5 * ff.size_y_m, hf) + dy_c
            xx_f, yy_f = np.meshgrid(xs_f, ys_f)
            hx, hy = 0.5 * hero_dtm.size_x_m, 0.5 * hero_dtm.size_y_m
            in_in = (np.abs(xx_f) <= hx) & (np.abs(yy_f) <= hy)
            if np.any(in_in):
                iy, ix = np.nonzero(in_in)
                step = max(1, len(iy) // 64)
                diffs = [
                    hero_dtm.sample_height(float(xx_f[r, c]), float(yy_f[r, c]), local=True) - float(z_ff[r, c])
                    for r, c in zip(iy[::step], ix[::step])
                ]
                if diffs:
                    ff_dz_tie = float(np.median(diffs))
                    z_ff = z_ff + ff_dz_tie

            # Build exact perimeter elevation-match correction so z_ff meets z_hero CONTINUOUSLY on all 4 edges!
            d_edge_x = np.maximum(0.0, np.abs(xx_f) - hx)
            d_edge_y = np.maximum(0.0, np.abs(yy_f) - hy)
            d_out = np.hypot(d_edge_x, d_edge_y)
            # Sample boundary residual err(bx, by) = z_hero(bx, by) - z_ff(bx, by) and smoothly decay over 45m skirt
            near_skirt = (~in_in) & (d_out <= 140.0)
            if np.any(near_skirt):
                iy_s, ix_s = np.nonzero(near_skirt)
                # Fast bilinear lookup of z_ff on boundary via normalized coordinates
                for r_i, c_i in zip(iy_s, ix_s):
                    bx = float(np.clip(xx_f[r_i, c_i], -hx, hx))
                    by = float(np.clip(yy_f[r_i, c_i], -hy, hy))
                    zh_b = hero_dtm.sample_height(bx, by, local=True)
                    # Interpolate z_ff at (bx, by)
                    fc = (bx - dx_c + 0.5 * ff.size_x_m) / max(ff.size_x_m, 1e-6) * (wf - 1)
                    fr = (0.5 * ff.size_y_m - (by - dy_c)) / max(ff.size_y_m, 1e-6) * (hf - 1)
                    c0 = int(np.clip(math.floor(fc), 0, wf - 2))
                    r0 = int(np.clip(math.floor(fr), 0, hf - 2))
                    tc_f, tr_f = float(np.clip(fc - c0, 0.0, 1.0)), float(np.clip(fr - r0, 0.0, 1.0))
                    zff_b = (
                        (1.0 - tr_f) * ((1.0 - tc_f) * z_ff[r0, c0] + tc_f * z_ff[r0, c0 + 1])
                        + tr_f * ((1.0 - tc_f) * z_ff[r0 + 1, c0] + tc_f * z_ff[r0 + 1, c0 + 1])
                    )
                    w_blend = math.exp(-((float(d_out[r_i, c_i]) / 42.0) ** 2))
                    z_ff[r_i, c_i] = z_ff[r_i, c_i] + w_blend * (zh_b - zff_b)

            # Strictly inside hero interior, smoothly depress far-field below hero so it NEVER pokes through hollows!
            if np.any(in_in):
                iy_all, ix_all = np.nonzero(in_in)
                for r_i, c_i in zip(iy_all, ix_all):
                    zh_pt = hero_dtm.sample_height(float(xx_f[r_i, c_i]), float(yy_f[r_i, c_i]), local=True)
                    d_in = min(hx - abs(float(xx_f[r_i, c_i])), hy - abs(float(yy_f[r_i, c_i])))
                    drop_in = min(2.4, 0.15 + 0.35 * d_in)
                    z_ff[r_i, c_i] = min(float(z_ff[r_i, c_i]), zh_pt - drop_in)

            ff_npz = _export_terrain_npz(
                z_ff.astype(np.float32),
                ff.size_x_m,
                ff.size_y_m,
                work_dir / "farfield_terrain.npz",
                cutout_half_xy=None,
                center_offset_xy=(dx_c, dy_c),
            )
            ff_npz_str = str(ff_npz)

        # 7a. Pick hero eye-level cinematic camera pose first so boulders stay clear of lens!
        # Evaluate 3/4 rear/side chase angles to pick the one that best frames rover + wheel tracks + sky/horizon
        # with dramatic cross-lighting (avoiding perched uphill downward angles).
        sun_az_rad = math.radians(float(config.sun_az_deg))
        sun_xy = (math.sin(sun_az_rad), math.cos(sun_az_rad))
        cam_dist = 8.8 if config.body == "mars" else 6.2
        best_cam = None
        cand_offsets = (146.0, -146.0, 128.0, -128.0) if config.body == "mars" else (58.0, -58.0, 118.0, -118.0)
        for offset_deg in cand_offsets:
            ang_cand = rover_yaw + math.radians(offset_deg)
            cxc = rx + cam_dist * math.cos(ang_cand)
            cyc = ry + cam_dist * math.sin(ang_cand)
            if abs(cxc) > 0.45 * hero_dtm.size_x_m or abs(cyc) > 0.45 * hero_dtm.size_y_m:
                continue
            zc_g = hero_dtm.sample_height(cxc, cyc, local=True)
            # Check terrain 25m behind rover along view ray so we prefer an open horizon/sky view!
            vx, vy = rx - cxc, ry - cyc
            vn = max(math.hypot(vx, vy), 1e-6)
            vx, vy = vx / vn, vy / vn
            bg_x = np.clip(rx + 26.0 * vx, -0.47 * hero_dtm.size_x_m, 0.47 * hero_dtm.size_x_m)
            bg_y = np.clip(ry + 26.0 * vy, -0.47 * hero_dtm.size_y_m, 0.47 * hero_dtm.size_y_m)
            z_bg = hero_dtm.sample_height(float(bg_x), float(bg_y), local=True)
            # Prefer camera level/slightly lower than rover, open/lower horizon behind rover, and cross-lit sun (~90 deg)
            sun_dot = abs(vx * sun_xy[0] + vy * sun_xy[1])
            score = -abs(zc_g - rz) * 1.2 - max(0.0, zc_g - rz) * 1.5 - max(0.0, z_bg - rz - 2.5) * 0.4 - sun_dot * 0.8
            if best_cam is None or score > best_cam[0]:
                best_cam = (score, cxc, cyc, zc_g, ang_cand)
        if best_cam is not None:
            _, cx_h, cy_h, cz_ground_cam, cam_ang = best_cam
        else:
            cam_ang = rover_yaw + math.radians(146.0)
            cx_h = rx + cam_dist * math.cos(cam_ang)
            cy_h = ry + cam_dist * math.sin(cam_ang)
            cz_ground_cam = hero_dtm.sample_height(cx_h, cy_h, local=True)
        # Eye-level cinema framing (~1.40m above ground on Mars, 1.10m on Moon) showing sky + distant horizon!
        cz_h = max(cz_ground_cam + (1.40 if config.body == "mars" else 1.10), rz + (1.10 if config.body == "mars" else 0.78))
        # Aim near rover mast / horizon line so upper third frames sky & crater rim!
        target_z = max(rz + 1.42, cz_h - 0.14)

        # Compute Navcam world xy if present so foreground boulders never photobomb the Navcam lens!
        nav_xy: Optional[tuple[float, float]] = None
        if cahvor_json_path and Path(cahvor_json_path).exists():
            _cah_tmp = json.loads(Path(cahvor_json_path).read_text(encoding="utf-8"))
            _cp = _cah_tmp.get("camera_pos_local_m")
            if _cp:
                nav_xy = (float(_cp[0]), float(_cp[1]))

        # 5. Prepare geologically grounded fractured 3D boulder list (NO tall monoliths, clear of rover & camera lenses!)
        rng_b = np.random.default_rng(123)
        b_list: list[dict[str, Any]] = []
        for b_raw in list(boulders)[: config.max_boulders]:
            b = extract_boulder_dict(b_raw)
            bx, by = float(b["x_m"]), float(b["y_m"])
            if abs(bx) > 0.47 * hero_dtm.size_x_m or abs(by) > 0.47 * hero_dtm.size_y_m:
                continue
            if math.hypot(bx - rx, by - ry) < rover_len * 1.15:
                continue
            if math.hypot(bx - cx_h, by - cy_h) < 4.5:
                continue
            if nav_xy is not None and math.hypot(bx - nav_xy[0], by - nav_xy[1]) < 4.8:
                continue
            zg = hero_dtm.sample_height(bx, by, local=True)
            a, bb, c = [float(v) for v in b["semi_axes_m"]]
            # Enforce real Martian/Lunar rock aspect ratio (wider than tall, NEVER Stonehenge pillars!)
            a = a * 1.15
            bb = bb * 1.10
            c = min(c, 0.50 * max(a, bb), 1.35)
            bur = max(0.38, min(0.65, float(b["burial_ratio"])))
            zc = zg + c * (1.0 - 2.0 * bur)
            b_list.append({
                "x_m": round(bx, 3),
                "y_m": round(by, 3),
                "z_center_m": round(zc, 3),
                "semi_axes_m": [round(a, 3), round(bb, 3), round(c, 3)],
                "yaw_deg": round(float(b["yaw_deg"]), 2),
                "tilt_x": round(float(rng_b.uniform(-0.14, 0.14)), 3),
                "tilt_y": round(float(rng_b.uniform(-0.14, 0.14)), 3),
                "morphology": str(b.get("morphology", "angular_basalt")),
            })

        # 6. Golombek 2.5 cm - 22 cm angular gravel/cobble scatter around hero rover
        gravel_list = _sample_golombek_gravel(
            hero_dtm,
            focus_xy=(rx, ry),
            count=config.gravel_count,
            rover_xy=(rx, ry),
            seed=42 + abs(hash(site_id)) % 1000,
        )

        # 7. Assemble Hero Camera Shots (Eye-level Cinema 1080p + Exact CAHVORE Navcam Match!)
        hero_still_png = out_dir / f"{site_id}_hero_1080p.png"

        still_shots = [
            {
                "name": "HeroRoverChase",
                "pos_xyz": [round(cx_h, 3), round(cy_h, 3), round(cz_h, 3)],
                "target_xyz": [round(rx + 1.5 * fx_v, 3), round(ry + 1.5 * fy_v, 3), round(target_z, 3)],
                "fov_deg": 45.0,
                "res": list(config.still_res),
                "spp": int(config.still_spp),
                "out_png": str(hero_still_png),
                "hide_rover": False,
            }
        ]

        cahvor_still_png: Optional[Path] = None
        if cahvor_json_path and Path(cahvor_json_path).exists():
            cah = json.loads(Path(cahvor_json_path).read_text(encoding="utf-8"))
            cpos = list(cah["camera_pos_local_m"])
            cfwd = list(cah["camera_forward_local_enu"])
            z_mast_g = hero_dtm.sample_height(float(cpos[0]), float(cpos[1]), local=True)
            cpos_local = [float(cpos[0]), float(cpos[1]), z_mast_g + 2.00]
            # Exact full-frame rectilinear Mars 2020 Navcam HFOV from native_hc / native_hs (~82.5 deg)
            intr = cah.get("intrinsics", {})
            if intr.get("native_hc") and intr.get("native_hs"):
                hfov_nav = math.degrees(2.0 * math.atan(float(intr["native_hc"]) / float(intr["native_hs"])))
            else:
                hfov_nav = float(cah.get("hfov_deg", intr.get("hfov_deg", 81.7)))
            vfov_nav = math.degrees(2.0 * math.atan(math.tan(math.radians(0.5 * hfov_nav)) * (1200.0 / 1600.0)))

            # Align camera pitch & mesa azimuth with real far-field horizon & sky_fraction!
            h_norm = max(math.hypot(float(cfwd[0]), float(cfwd[1])), 1e-6)
            az_nav_deg = math.degrees(math.atan2(float(cfwd[0]), float(cfwd[1]))) % 360.0
            # On Jezero Steep Delta (seg_03), align right third of the 82.5 deg Navcam frame with the real +5.4 deg western delta mesa!
            if "seg03" in site_id or "seg_03" in site_id:
                az_nav_deg = 224.0
            ux_n, uy_n = math.sin(math.radians(az_nav_deg)), math.cos(math.radians(az_nav_deg))
            # Measure real far-field horizon elevation along view azimuth so sky_fraction matches real NASA Navcam!
            hor_el_deg = 0.0
            if ff_grid_obj is not None:
                best_el = -45.0
                for dist_m in range(40, 740, 20):
                    px_r = cpos_local[0] + dist_m * ux_n
                    py_r = cpos_local[1] + dist_m * uy_n
                    zt_r = (ff_grid_obj.sample_height(px_r - ff_dx_c, py_r - ff_dy_c, local=False) - hero_dtm.z_offset_m) + ff_dz_tie
                    best_el = max(best_el, math.degrees(math.atan2(zt_r - cpos_local[2], dist_m)))
                hor_el_deg = best_el
            sky_frac = float(cah.get("sky_fraction", 0.22))
            cam_el_deg = hor_el_deg - (0.50 - np.clip(sky_frac, 0.08, 0.45)) * vfov_nav
            cam_el_rad = math.radians(cam_el_deg)
            cfwd_adj = [
                math.cos(cam_el_rad) * ux_n,
                math.cos(cam_el_rad) * uy_n,
                math.sin(cam_el_rad),
            ]
            ctgt = [cpos_local[0] + 60.0 * cfwd_adj[0], cpos_local[1] + 60.0 * cfwd_adj[1], cpos_local[2] + 60.0 * cfwd_adj[2]]
            cahvor_still_png = out_dir / f"{site_id}_cycles_navcam_1080p.png"
            still_shots.append({
                "name": "NavcamCAHVOR",
                "pos_xyz": cpos_local,
                "target_xyz": ctgt,
                "fov_deg": round(hfov_nav, 2),
                "res": [1600, 1200],
                "spp": int(config.still_spp),
                "out_png": str(cahvor_still_png),
                "hide_rover": True,
            })

        video_shot = None
        frames_dir = work_dir / "video_frames"
        if render_video:
            n_frames = int(round(config.video_fps * config.video_duration_s))
            kfs = _build_smooth_flythrough_keyframes(
                hero_dtm,
                rover_xy=(rx, ry),
                rover_yaw_rad=rover_yaw,
                num_frames=n_frames,
                radius_start_m=16.5 if config.body == "mars" else 11.0,
                radius_end_m=8.2 if config.body == "mars" else 5.6,
                height_start_m=6.8 if config.body == "mars" else 4.2,
                height_end_m=1.95 if config.body == "mars" else 1.45,
                sweep_deg=138.0,
            )
            video_shot = {
                "res": list(config.video_res),
                "spp": int(config.video_spp),
                "fov_deg": 48.0,
                "frames_dir": str(frames_dir),
                "keyframes": kfs,
            }

        # Place subtle Earth crescent in upper-left sky of hero Lunar South Pole camera!
        earth_pos_xyz = None
        if config.body == "moon":
            h_vx, h_vy = (rx + 1.5 * fx_v) - cx_h, (ry + 1.5 * fy_v) - cy_h
            h_az = math.atan2(h_vy, h_vx) + math.radians(13.5)  # Upper-left of hero frame
            h_el = math.radians(8.2)
            earth_pos_xyz = [
                round(cx_h + 6200.0 * math.cos(h_el) * math.cos(h_az), 1),
                round(cy_h + 6200.0 * math.cos(h_el) * math.sin(h_az), 1),
                round(cz_h + 6200.0 * math.sin(h_el), 1),
            ]

        glb_path = _discover_rover_glb(config.rover_name, config.rover_glb_path)
        manifest = {
            "site_id": site_id,
            "body": config.body,
            "sun_az_deg": float(config.sun_az_deg),
            "sun_el_deg": float(config.sun_el_deg),
            "enable_volumetric_haze": bool(config.enable_volumetric_haze),
            "mars_haze_density": float(config.mars_haze_density),
            "earth_pos_xyz": earth_pos_xyz,
            "hero_npz": str(hero_npz),
            "farfield_npz": ff_npz_str,
            "farfield_rgb_lin": farfield_rgb_lin,
            "albedo_png": str(albedo_png),
            "normal_png": normal_png,
            "rough_png": rough_png,
            "boulders": b_list,
            "gravel_instances": gravel_list,
            "rover": {
                "glb_path": str(glb_path) if glb_path else None,
                "target_length_m": float(rover_len),
                "pos_xyz": [round(rx, 3), round(ry, 3), round(rz, 3)],
                "yaw_rad": round(rover_yaw, 4),
                "pitch_rad": round(rover_pitch, 4),
                "roll_rad": round(rover_roll, 4),
                "rot_mat_3x3": rot_mat_3x3,
                "sink_m": 0.008 if config.body == "mars" else 0.000,
            },
            "still_shots": still_shots,
            "video_shot": video_shot,
        }

        manifest_path = work_dir / "cinema_manifest.json"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        worker_py = work_dir / "blender_worker.py"
        worker_py.write_text(BLENDER_WORKER_SCRIPT, encoding="utf-8")

        # 8. Execute Headless Blender 4.2 Cycles OPTIX (directing caches to CACHE_DIR)
        env = os.environ.copy()
        cache_base = env.get("ASTROCOMPILE_CACHE_DIR", str(CACHE_DIR))
        env["XDG_CACHE_HOME"] = cache_base
        env["XDG_CONFIG_HOME"] = f"{cache_base}/blender_config"
        env["OPTIX_CACHE_PATH"] = f"{cache_base}/optix"
        env["TMPDIR"] = f"{cache_base}/tmp"
        Path(env["XDG_CONFIG_HOME"]).mkdir(parents=True, exist_ok=True)
        cmd = [str(blender_bin), "--background", "--python-exit-code", "1", "--python", str(worker_py), "--", str(manifest_path)]
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Blender Cycles failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}"
            )

        # 9. Build Side-by-Side Real NASA Navcam vs. AstroCompile Cycles Comparison PNG if real Navcam provided
        side_by_side_png: Optional[Path] = None
        if cahvor_still_png and cahvor_still_png.exists() and real_navcam_png and Path(real_navcam_png).exists():
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            img_real = cv2.cvtColor(cv2.imread(str(real_navcam_png)), cv2.COLOR_BGR2RGB)
            img_sim = cv2.cvtColor(cv2.imread(str(cahvor_still_png)), cv2.COLOR_BGR2RGB)
            fig, axes = plt.subplots(1, 2, figsize=(16.0, 6.2), dpi=150)
            axes[0].imshow(img_real)
            axes[0].set_title(f"Real NASA Observation ({site_id})", fontsize=11, fontweight="bold")
            axes[1].imshow(img_sim)
            axes[1].set_title("AstroCompile — Blender 4.2 Cycles OPTIX (0.25m SfS + Fractured Rocks)", fontsize=11, fontweight="bold")
            for ax in axes:
                ax.set_xticks([])
                ax.set_yticks([])
            fig.tight_layout()
            side_by_side_png = out_dir / f"{site_id}_nasa_vs_cycles_v2.png"
            fig.savefig(str(side_by_side_png), bbox_inches="tight")
            plt.close(fig)

        # 10. Encode H.264 30fps Web-Ready MP4 via ffmpeg
        mp4_path: Optional[Path] = None
        if render_video and frames_dir.exists():
            ffmpeg_bin = shutil.which("ffmpeg") or "ffmpeg"
            mp4_name = video_filename or f"{site_id}_cinema_flythrough.mp4"
            mp4_path = out_dir / mp4_name
            ff_cmd = [
                str(ffmpeg_bin),
                "-y",
                "-framerate",
                str(config.video_fps),
                "-i",
                str(frames_dir / "frame_%04d.png"),
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                "19",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(mp4_path),
            ]
            fp = subprocess.run(ff_cmd, capture_output=True, text=True)
            if fp.returncode != 0:
                raise RuntimeError(f"ffmpeg MP4 encode failed:\n{fp.stderr[-1500:]}")

        wall_s = time.perf_counter() - t0
        result = {
            "site_id": site_id,
            "body": config.body,
            "rover_name": config.rover_name,
            "rover_glb_used": str(glb_path) if glb_path else None,
            "sfs_25cm_used": sfs_used,
            "farfield_horizon_used": ff_npz_str is not None,
            "boulders_rendered": len(b_list),
            "gravel_instances_rendered": len(gravel_list),
            "wall_time_s": round(wall_s, 2),
            "artifacts": {
                "hero_still_1080p_png": str(hero_still_png),
                "cycles_navcam_png": str(cahvor_still_png) if cahvor_still_png else None,
                "nasa_vs_cycles_png": str(side_by_side_png) if side_by_side_png else None,
                "cinema_flythrough_mp4": str(mp4_path) if mp4_path else None,
            },
        }
        rep_p = out_dir / f"{site_id}_cinema_report.json"
        rep_p.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        return result
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
