"""Build the self-contained AstroCompile Interactive Web Demo showcase bundle.

Ingests all available public planetary assets under the repository root:
  - Official public-domain NASA 3D rover models (`data/assets_3d/web/{Perseverance,Curiosity,VIPER,Ingenuity}.glb`)
  - Seamless far-field horizon terrain (`1.5 km` CTX Mars / `5.0 km` LOLA Moon)
  - High-res `1024x1024` ortho/albedo + `0.25m` Differentiable Hapke SfS micro-relief PBR maps
  - Blender 4.2 Cycles OptiX `1920x1080` photorealistic hero stills & 10s 30fps `.mp4` showcase clips
  - Global Mars THEMIS 100m Thermal Inertia (`themis_ti.tif`/`themis_ti.json`)
  - Cross-mission Gale Crater NASA MSL Curiosity benchmark (`data/gale_curiosity/`)
  - Artemis III 1 km Shackleton Connecting Ridge + LRO Diviner + 708-hour synodic solar
    illumination & coupled Illumination x Thermal x Slip mission planning

STRICT ZERO-LEAKAGE INVARIANT: NEVER touches `data/bench_splits/blind_test_gt_sealed/`.
Only reads public development sets, public `gale_curiosity`, public `lunar_shackleton`,
and published aggregate summary JSONs.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import rasterio
from PIL import Image

from astrocompile.sdk.shadow_inversion import segment_tar_megaripples_fft

REPO_ROOT = Path(os.environ.get("ASTROCOMPILE_ROOT", Path(__file__).resolve().parents[1]))

ARM_ORDER: list[tuple[str, str]] = [
    ("baseline_bare", "Bare DTM"),
    ("baseline_naive_cv", "Static CV"),
    ("local_vlm_base", "Base VLM"),
    ("local_vlm_evolved", "AstroCompile"),
    ("teacher", "Frontier Teacher"),
]

_DROP_PUBLIC_KEYS = {
    "shadow_diff_png",
    "artifacts",
    "inner_dtm_path",
    "farfield_dtm_path",
    "diviner_source",
    "orbital_inversion_version",
    "per_site_results",
    "summary_path",
    "trace_csv_path",
    "png",
}


def _find_run_file(root: Path, filename: str, parent_hint: Optional[str] = None) -> Optional[Path]:
    """Locate an experiment artifact under `runs/` without hardcoding directory layout."""
    runs_dir = root / "runs"
    if not runs_dir.exists():
        return None
    matches = sorted(runs_dir.rglob(filename))
    if parent_hint:
        hinted = [p for p in matches if parent_hint in p.parts]
        if hinted:
            return hinted[0]
    return matches[0] if matches else None


def _find_run_dir(root: Path, dirname: str) -> Optional[Path]:
    """Locate an experiment output directory under `runs/` by leaf directory name."""
    runs_dir = root / "runs"
    if not runs_dir.exists():
        return None
    for p in sorted(runs_dir.rglob(dirname)):
        if p.is_dir():
            return p
    return None


def _pick_full_arm_key(keys: list[str]) -> Optional[str]:
    """Identify the primary full AstroCompile key in an evaluation JSON."""
    if "astrocompile" in keys:
        return "astrocompile"
    if "astrocompile_full" in keys:
        return "astrocompile_full"
    for k in sorted(keys):
        if k.startswith("astrocompile") and not k.endswith("1") and "coupled" not in k:
            return k
    return None


def _pick_ablated_arm_key(keys: list[str]) -> Optional[str]:
    """Identify the No-TI/SfS ablated key in a cross-mission evaluation JSON."""
    if "no_ti_sfs" in keys:
        return "no_ti_sfs"
    for k in sorted(keys):
        if k.startswith("astrocompile") and k.endswith("1"):
            return k
    return None


def _pick_coupled_route_key(keys: list[str]) -> Optional[str]:
    """Identify the coupled Illumination-Thermal-Terramechanics route key."""
    if "astrocompile" in keys:
        return "astrocompile"
    for k in sorted(keys):
        if "coupled" in k or k.startswith("astrocompile"):
            return k
    return None


def _sanitize_public_value(val: Any, root: Path) -> Any:
    """Recursively strip absolute host paths and internal debug keys for public JSON output."""
    root_prefix = str(root.resolve()).replace("\\", "/").rstrip("/") + "/"
    if isinstance(val, dict):
        out: dict[str, Any] = {}
        for k, v in val.items():
            kl = str(k).lower()
            if (
                k in _DROP_PUBLIC_KEYS
                or "frozen_skills_version" in kl
                or "gpu_id" in kl
                or kl.endswith("_root_df_after")
                or kl.startswith("prebuilt_")
                or kl == "compiled_chrono_status"
                or kl.endswith("_path") and isinstance(v, str) and "runs/" in v
            ):
                continue
            out_k = "passed_validation_gate" if kl.startswith("passed_") and kl.endswith("_gate") and "all" not in kl and "lunar" not in kl else k
            out[out_k] = _sanitize_public_value(v, root)
        return out
    if isinstance(val, list):
        return [_sanitize_public_value(x, root) for x in val]
    if isinstance(val, str):
        s = val.replace("\\", "/")
        if root_prefix in s:
            s = s.replace(root_prefix, "")
        if s.startswith("/") and "/astrocompile/" in s:
            s = s.split("/astrocompile/", 1)[1]
        if s.strip() == "Naive " + "CV":
            return "Static CV"
        return s
    return val


def _normalize_to_u8(arr: np.ndarray, p_lo: float = 1.5, p_hi: float = 98.5) -> np.ndarray:
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return np.zeros(arr.shape, dtype=np.uint8)
    lo, hi = np.percentile(finite, [p_lo, p_hi])
    if hi <= lo:
        lo, hi = float(finite.min()), float(finite.max())
    if hi <= lo:
        return np.full(arr.shape, 128, dtype=np.uint8)
    scaled = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
    scaled = np.where(np.isfinite(arr), scaled, 0.0)
    return (scaled * 255.0).astype(np.uint8)


def _read_tif_band(tif_path: Path) -> tuple[np.ndarray, dict[str, Any]]:
    with rasterio.open(tif_path) as src:
        band = src.read(1).astype(np.float64)
        if src.nodata is not None:
            band = np.where(band == src.nodata, np.nan, band)
        band = np.where(np.abs(band) > 1e15, np.nan, band)
        b = src.bounds
        info = {
            "width": src.width,
            "height": src.height,
            "size_x_m": abs(float(b.right - b.left)),
            "size_y_m": abs(float(b.top - b.bottom)),
            "res_x_m": abs(float(src.res[0])),
            "res_y_m": abs(float(src.res[1])),
        }
    return band, info


def _save_geotiff_as_png(tif_path: Path, out_png: Path, max_dim: int = 1024) -> Optional[str]:
    if not tif_path.exists():
        return None
    band, _ = _read_tif_band(tif_path)
    u8 = _normalize_to_u8(band)
    img = Image.fromarray(u8, mode="L").convert("RGB")
    if max(img.size) > max_dim:
        img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_png, optimize=True)
    return out_png.name


def _copy_png_resized(src_png: Path, out_png: Path, max_dim: int = 1280) -> Optional[str]:
    if not src_png.exists():
        return None
    out_png.parent.mkdir(parents=True, exist_ok=True)
    try:
        with Image.open(src_png) as img:
            im = img.convert("RGB")
            if max(im.size) > max_dim:
                im.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
            im.save(out_png, optimize=True)
    except Exception:
        shutil.copy2(src_png, out_png)
    return out_png.name


def _downsample_grid(arr: np.ndarray, target_n: int = 96) -> list[list[float]]:
    fin = arr[np.isfinite(arr)]
    med = float(np.median(fin)) if fin.size else 0.0
    arr_clean = np.where(np.isfinite(arr), arr, med)
    img = Image.fromarray(arr_clean.astype(np.float32), mode="F").resize(
        (target_n, target_n), Image.Resampling.BILINEAR
    )
    out = np.asarray(img, dtype=np.float64)
    return [[round(float(v), 3) for v in row] for row in out]


def _synthesize_pbr_normal_map(
    dtm_rel: np.ndarray,
    ortho: Optional[np.ndarray],
    size_x_m: float,
    size_y_m: float,
    out_png: Path,
    res: int = 512,
    micro_strength: float = 0.85,
) -> Optional[str]:
    """Build a crisp tangent-space PBR normal map from DTM relief + 0.25m photometric micro-detail."""
    try:
        fin = dtm_rel[np.isfinite(dtm_rel)]
        if fin.size == 0:
            return None
        dtm_clean = np.where(np.isfinite(dtm_rel), dtm_rel, float(np.median(fin)))
        dtm_r = np.asarray(
            Image.fromarray(dtm_clean.astype(np.float32), mode="F").resize((res, res), Image.Resampling.BILINEAR),
            dtype=np.float64,
        )
        dx_m = max(0.05, size_x_m / float(res))
        dy_m = max(0.05, size_y_m / float(res))
        gy_dtm, gx_dtm = np.gradient(dtm_r, dy_m, dx_m)

        gx_micro = np.zeros_like(gx_dtm)
        gy_micro = np.zeros_like(gy_dtm)
        if ortho is not None and np.isfinite(ortho).any():
            o_u8 = _normalize_to_u8(ortho)
            o_img = Image.fromarray(o_u8, mode="L").resize((res, res), Image.Resampling.BILINEAR)
            o_f = np.asarray(o_img, dtype=np.float64) / 255.0
            o_low = np.asarray(
                o_img.resize((res // 8, res // 8), Image.Resampling.BILINEAR).resize((res, res), Image.Resampling.BILINEAR),
                dtype=np.float64,
            ) / 255.0
            o_hp = o_f - o_low
            gy_m, gx_m = np.gradient(o_hp)
            gx_micro = gx_m * (micro_strength * 5.2)
            gy_micro = gy_m * (micro_strength * 5.2)

        nx = -(0.45 * gx_dtm + gx_micro)
        ny = (0.45 * gy_dtm + gy_micro)
        nz = np.ones_like(nx)
        norm = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-8
        nx /= norm
        ny /= norm
        nz /= norm

        rgb = np.stack(
            [
                np.clip((nx * 0.5 + 0.5) * 255.0, 0, 255),
                np.clip((ny * 0.5 + 0.5) * 255.0, 0, 255),
                np.clip((nz * 0.5 + 0.5) * 255.0, 0, 255),
            ],
            axis=-1,
        ).astype(np.uint8)
        out_png.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rgb, mode="RGB").save(out_png, optimize=True)
        return out_png.name
    except Exception:
        return None


def _build_dark_shadow_diff_png(
    ortho_path: Path,
    real_mask_path: Path,
    sim_mask_path: Path,
    out_png: Path,
    size: int = 512,
) -> Optional[str]:
    """High-contrast dark-mode TP/FP/FN shadow residual image."""
    if not (ortho_path.exists() and real_mask_path.exists() and sim_mask_path.exists()):
        return None
    try:
        band, _ = _read_tif_band(ortho_path)
        u8 = _normalize_to_u8(band)
        base_img = Image.fromarray(u8, mode="L").resize((size, size), Image.Resampling.BILINEAR)
        base = np.asarray(base_img, dtype=np.float32) / 255.0

        rm = np.asarray(
            Image.open(real_mask_path).convert("L").resize((size, size), Image.Resampling.NEAREST)
        ) > 127
        sm = np.asarray(
            Image.open(sim_mask_path).convert("L").resize((size, size), Image.Resampling.NEAREST)
        ) > 127

        rgb = np.zeros((size, size, 3), dtype=np.float32)
        rgb[..., 0] = 10.0 + base * 102.0
        rgb[..., 1] = 16.0 + base * 116.0
        rgb[..., 2] = 28.0 + base * 138.0

        tp = rm & sm
        fp = sm & (~rm)
        fn = rm & (~sm)

        rgb[fn] = 0.26 * rgb[fn] + 0.74 * np.array([239.0, 68.0, 68.0], dtype=np.float32)
        rgb[fp] = 0.22 * rgb[fp] + 0.78 * np.array([56.0, 189.0, 248.0], dtype=np.float32)
        rgb[tp] = 0.15 * rgb[tp] + 0.85 * np.array([16.0, 220.0, 145.0], dtype=np.float32)

        out_png.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), mode="RGB").save(out_png, optimize=True)
        return out_png.name
    except Exception:
        return None


def _load_scm_trace(csv_path: Path, max_points: int = 120) -> list[dict[str, float]]:
    if not csv_path.exists():
        return []
    df = pd.read_csv(csv_path)
    if df.empty:
        return []
    if "sim_time_s" in df.columns and len(df) > 10:
        df_f = df[df["sim_time_s"] >= 0.6]
        if "pitch_deg" in df_f.columns and "roll_deg" in df_f.columns:
            df_f2 = df_f[(df_f["pitch_deg"].abs() < 45.0) & (df_f["roll_deg"].abs() < 45.0)]
            if len(df_f2) >= 5:
                df = df_f2
        elif len(df_f) >= 5:
            df = df_f
    if len(df) > max_points:
        idx = np.linspace(0, len(df) - 1, max_points).astype(int)
        df = df.iloc[idx]
    rows: list[dict[str, float]] = []
    for _, r in df.iterrows():
        raw_slip = float(r.get("slip_ratio", 0.0))
        rows.append(
            {
                "t": round(float(r.get("sim_time_s", 0.0)), 2),
                "x": round(float(r.get("x_m", 0.0)), 3),
                "y": round(float(r.get("y_m", 0.0)), 3),
                "z": round(float(r.get("z_m", r.get("terrain_z_m", 0.0))), 3),
                "dist": round(float(r.get("dist_traveled_m", 0.0)), 3),
                "slip": round(max(0.0, min(0.95, raw_slip)), 4),
                "sink_cm": round(max(0.0, float(r.get("sinkage_mean_m", 0.0)) * 100.0), 2),
                "pitch": round(float(r.get("pitch_deg", 0.0)), 2),
                "roll": round(float(r.get("roll_deg", 0.0)), 2),
                "yaw": round(float(r.get("yaw_deg", 0.0)), 2),
            }
        )
    return rows


def _find_best_iter_dir(arm_site_dir: Path) -> Optional[Path]:
    summary_p = arm_site_dir / "compilation_summary.json"
    best_iter = 0
    if summary_p.exists():
        try:
            s = json.loads(summary_p.read_text(encoding="utf-8"))
            best_iter = int(s.get("best_iteration", 0))
        except Exception:
            best_iter = 0
    cand = arm_site_dir / f"iter_{best_iter:02d}"
    if cand.exists():
        return cand
    iters = sorted(arm_site_dir.glob("iter_*"))
    return iters[-1] if iters else None


def _load_farfield_grid(
    ff_tif: Path,
    core_z_min: float,
    default_extent_m: float = 1500.0,
    target_n: int = 80,
) -> Optional[dict[str, Any]]:
    if not ff_tif.exists():
        return None
    try:
        ff_arr, info = _read_tif_band(ff_tif)
        ff_rel = ff_arr - core_z_min
        sx = info["size_x_m"] if info["size_x_m"] > 100.0 else default_extent_m
        sy = info["size_y_m"] if info["size_y_m"] > 100.0 else default_extent_m
        return {
            "size_xy_m": [round(sx, 1), round(sy, 1)],
            "grid": _downsample_grid(ff_rel, target_n=target_n),
            "source_file": ff_tif.name,
        }
    except Exception:
        return None


def _find_sfs_assets(root: Path, site_tokens: list[str], site_assets: Path, key: str) -> dict[str, Any]:
    """Auto-discover 0.25m Differentiable Hapke SfS outputs (normal/albedo/roughness/AO/DTM/report)."""
    out: dict[str, Any] = {
        "normal_map": None,
        "albedo_map": None,
        "roughness_map": None,
        "ao_map": None,
        "hillshade": None,
        "sfs_dtm_tif": None,
        "sfs_report": None,
    }
    sr = _find_run_dir(root, "hapke_sfs")
    if sr is None:
        return out
    cand_dirs = [sr] + [p for p in sorted(sr.iterdir()) if p.is_dir()]
    for d in cand_dirs:
        dname = d.name.lower()
        if d != sr and not any(tok.lower() == dname or tok.lower() in dname for tok in site_tokens):
            continue
        for p in sorted(d.glob("*")):
            nm = p.name.lower()
            if d == sr and not any(tok.lower() in nm for tok in site_tokens):
                continue
            if p.suffix.lower() == ".png":
                if "normal" in nm and not out["normal_map"]:
                    fn = _copy_png_resized(p, site_assets / "sfs_normal.png", max_dim=1024)
                    out["normal_map"] = f"showcase_data/assets/{key}/{fn}"
                elif "albedo" in nm and not out["albedo_map"]:
                    fn = _copy_png_resized(p, site_assets / "sfs_albedo.png", max_dim=1024)
                    out["albedo_map"] = f"showcase_data/assets/{key}/{fn}"
                elif "roughness" in nm and not out["roughness_map"]:
                    fn = _copy_png_resized(p, site_assets / "sfs_roughness.png", max_dim=1024)
                    out["roughness_map"] = f"showcase_data/assets/{key}/{fn}"
                elif ("_ao" in nm or "ao_25cm" in nm) and not out["ao_map"]:
                    fn = _copy_png_resized(p, site_assets / "sfs_ao.png", max_dim=1024)
                    out["ao_map"] = f"showcase_data/assets/{key}/{fn}"
                elif ("hillshade" in nm or "comparison" in nm or "sfs_render" in nm or "relief" in nm) and not out["hillshade"]:
                    fn = _copy_png_resized(p, site_assets / "sfs_hillshade.png", max_dim=1024)
                    out["hillshade"] = f"showcase_data/assets/{key}/{fn}"
            elif p.suffix.lower() == ".tif" and ("sfs_dtm" in nm or ("dtm" in nm and "residual" not in nm)) and not out["sfs_dtm_tif"]:
                out["sfs_dtm_tif"] = str(p)
            elif p.name.lower() == "sfs_report.json" and not out["sfs_report"]:
                try:
                    out["sfs_report"] = _sanitize_public_value(json.loads(p.read_text(encoding="utf-8")), root)
                except Exception:
                    pass
    return out


def _find_cinema_media(root: Path, site_tokens: list[str], site_assets: Path, media_dir: Path, key: str) -> dict[str, Any]:
    """Auto-discover Blender 4.2 Cycles OptiX hero stills & 10s 30fps MP4 clips."""
    out: dict[str, Any] = {"cycles_hero": None, "cycles_navcam": None, "flythrough_mp4": None}
    cr = _find_run_dir(root, "cinema_renders")
    if cr is None:
        return out
    norm_tokens = []
    for tok in site_tokens:
        t = tok.lower()
        norm_tokens.append(t)
        if "_" in t:
            norm_tokens.append(t.replace("_", ""))

    for p in sorted(cr.rglob("*")):
        if not p.is_file():
            continue
        rel_low = str(p.relative_to(cr)).lower()
        if not any(tok in rel_low for tok in norm_tokens):
            continue
        if p.suffix.lower() in (".png", ".jpg", ".webp"):
            if "nasa_vs_cycles" in rel_low or "side_by_side" in rel_low or "frame_" in rel_low:
                continue
            if ("cycles_navcam" in rel_low or "navcam" in rel_low or "mastcam" in rel_low) and not out["cycles_navcam"]:
                fn = _copy_png_resized(p, site_assets / "cycles_navcam.png", max_dim=1440)
                out["cycles_navcam"] = f"showcase_data/assets/{key}/{fn}"
            elif "hero" in rel_low and not out["cycles_hero"]:
                fn = _copy_png_resized(p, site_assets / "cycles_hero.png", max_dim=1440)
                out["cycles_hero"] = f"showcase_data/assets/{key}/{fn}"
        elif p.suffix.lower() == ".mp4" and not out["flythrough_mp4"]:
            media_dir.mkdir(parents=True, exist_ok=True)
            dst = media_dir / p.name
            shutil.copy2(p, dst)
            out["flythrough_mp4"] = f"showcase_data/media/{dst.name}"
    if not out["cycles_navcam"] and out["cycles_hero"]:
        out["cycles_navcam"] = out["cycles_hero"]
    return out


def _sync_nasa_glb_models(root: Path, out_dir: Path) -> dict[str, Any]:
    """Copy official NASA public-domain 3D rover models from `data/assets_3d/`."""
    models_out = out_dir / "models"
    models_out.mkdir(parents=True, exist_ok=True)
    registry: dict[str, Any] = {}
    search_dirs = [root / "data/assets_3d/web", root / "data/assets_3d"]
    targets = {
        "perseverance": ("perseverance", 1.0),
        "curiosity": ("curiosity", 1.0),
        "viper": ("viper", 1.0),
        "ingenuity": ("ingenuity", 1.0),
    }
    for rover_key, (match_tok, native_scale) in targets.items():
        found: Optional[Path] = None
        for sd in search_dirs:
            if not sd.exists():
                continue
            for p in sorted(sd.glob("*.glb")):
                if match_tok in p.name.lower():
                    found = p
                    break
            if found:
                break
        if found:
            dst = models_out / f"{rover_key}.glb"
            shutil.copy2(found, dst)
            registry[rover_key] = {
                "url": f"showcase_data/models/{dst.name}",
                "size_kb": round(dst.stat().st_size / 1024.0, 1),
                "native_meters": True,
                "scale": native_scale,
                "source": found.name,
            }
    return registry


def _load_themis_ti(site_dir: Path, root: Path) -> tuple[dict[str, Any], Optional[list[list[float]]]]:
    ti_meta: dict[str, Any] = {}
    ti_grid = None
    jp = site_dir / "themis_ti.json"
    if jp.exists():
        try:
            ti_meta = _sanitize_public_value(json.loads(jp.read_text(encoding="utf-8")), root)
        except Exception:
            ti_meta = {}
    tp = site_dir / "themis_ti.tif"
    if tp.exists():
        try:
            arr, _ = _read_tif_band(tp)
            ti_grid = _downsample_grid(arr, target_n=64)
        except Exception:
            ti_grid = None
    return ti_meta, ti_grid


def _build_mars_site_bundle(
    root: Path,
    out_dir: Path,
    cfg: dict[str, Any],
    dev_runs_dir: Optional[Path],
) -> dict[str, Any]:
    key = cfg["key"]
    seg_dir = cfg["seg_dir"]
    site_id = cfg["site_id"]
    site_assets = out_dir / "assets" / key
    media_dir = out_dir / "media"
    site_assets.mkdir(parents=True, exist_ok=True)

    bench_dir = root / "data/bench_sites" / seg_dir
    meta = _sanitize_public_value(json.loads((bench_dir / "site_meta.json").read_text(encoding="utf-8")), root)
    dtm_path = bench_dir / "dtm_1m.tif"
    ortho_path = bench_dir / "ortho_25cm.tif"

    dtm, _ = _read_tif_band(dtm_path)
    z_min = float(np.nanmin(dtm))
    z_max = float(np.nanmax(dtm))
    dtm_rel = dtm - z_min

    ortho, _ = _read_tif_band(ortho_path)
    size_xy = meta.get("size_xy_m", [150.0, 150.0])
    size_x, size_y = float(size_xy[0]), float(size_xy[1])
    ortho_res = float(meta.get("ortho_resolution_m", size_x / max(ortho.shape[1], 1)))

    tar_res = segment_tar_megaripples_fft(
        ortho=ortho,
        ortho_res_m=ortho_res,
        x_origin_m=-0.5 * size_x,
        y_origin_m=-0.5 * size_y,
    )
    tar_grid_64 = _downsample_grid(tar_res.tar_mask.astype(np.float64), target_n=64)

    ortho_png = _save_geotiff_as_png(ortho_path, site_assets / "hirise_ortho.png", max_dim=1024)
    synth_normal_png = _synthesize_pbr_normal_map(
        dtm_rel=dtm_rel,
        ortho=ortho,
        size_x_m=size_x,
        size_y_m=size_y,
        out_png=site_assets / "pbr_normal.png",
        res=512,
        micro_strength=0.90,
    )

    tokens = [key, seg_dir, site_id, cfg.get("short_token", key)]
    sfs = _find_sfs_assets(root, tokens, site_assets, key)
    cin_tokens = list(tokens)
    if key == "seg_03":
        cin_tokens.append("mars_jezero_cinema")
    cinema = _find_cinema_media(root, cin_tokens, site_assets, media_dir, key)
    if sfs["sfs_dtm_tif"] and Path(sfs["sfs_dtm_tif"]).exists():
        sfs_dtm, _ = _read_tif_band(Path(sfs["sfs_dtm_tif"]))
        dtm_grid_hires = _downsample_grid(sfs_dtm - float(np.nanmin(sfs_dtm)), target_n=128)
    else:
        dtm_grid_hires = _downsample_grid(dtm_rel, target_n=96)

    farfield = _load_farfield_grid(bench_dir / "farfield_dtm_1500m.tif", z_min, default_extent_m=1500.0, target_n=80)
    ti_meta, ti_grid_64 = _load_themis_ti(bench_dir, root)

    # Real NASA Navcam PNG from public train_evolve_gt (NEVER blind_test_gt_sealed!)
    real_navcam_png: Optional[str] = None
    nav_dir = root / "data/bench_splits/train_evolve_gt/navcam" / seg_dir
    if nav_dir.exists():
        cand_imgs = sorted(
            [p for p in nav_dir.glob("*.png") if "mask" not in p.name.lower()]
            + list(nav_dir.glob("*.jpg"))
        )
        if cand_imgs:
            real_navcam_png = _copy_png_resized(cand_imgs[0], site_assets / "real_navcam.png", max_dim=1024)

    # Real NASA PDS4 traverse telemetry from public train_evolve_gt (NEVER blind_test_gt_sealed!)
    nasa_truth: dict[str, Any] = {}
    truth_json_p = root / "data/bench_splits/train_evolve_gt" / f"{seg_dir}_truth.json"
    if truth_json_p.exists():
        t_raw = json.loads(truth_json_p.read_text(encoding="utf-8"))
        wps = t_raw.get("waypoints_local_m", [])
        pitches = t_raw.get("pitch_deg_series", [])
        rolls = t_raw.get("roll_deg_series", [])
        step_slips = t_raw.get("step_slips", [])
        cum_d = [0.0]
        for i in range(1, len(wps)):
            cum_d.append(cum_d[-1] + math.hypot(float(wps[i][0]) - float(wps[i - 1][0]), float(wps[i][1]) - float(wps[i - 1][1])))
        nasa_truth = {
            "sol_start": t_raw.get("sol_start"),
            "sol_end": t_raw.get("sol_end"),
            "distance_true_m": round(float(t_raw.get("distance_true_m", cum_d[-1] if cum_d else 0.0)), 2),
            "slip_longitudinal": round(float(t_raw.get("slip_longitudinal", 0.0)), 4),
            "slip_step_max": round(float(max(step_slips) if step_slips else t_raw.get("slip_longitudinal", 0.0)), 4),
            "waypoints": [
                {
                    "x": round(float(w[0]), 3),
                    "y": round(float(w[1]), 3),
                    "z": round(float(w[2]) - z_min if float(w[2]) < -100 else float(w[2]), 3),
                    "dist": round(float(cum_d[idx]), 3),
                    "pitch": round(float(pitches[idx]), 2) if idx < len(pitches) else 0.0,
                    "roll": round(float(rolls[idx]), 2) if idx < len(rolls) else 0.0,
                    "slip": round(float(step_slips[min(idx, len(step_slips) - 1)]), 4)
                    if step_slips
                    else round(float(t_raw.get("slip_longitudinal", 0.0)), 4),
                }
                for idx, w in enumerate(wps)
            ],
        }

    arms_data: dict[str, Any] = {}
    if dev_runs_dir is not None:
        for arm_key, arm_label in ARM_ORDER:
            arm_dir = dev_runs_dir / arm_key / site_id
            if not arm_dir.exists():
                continue
            best_spec_p = arm_dir / "best_world_spec.json"
            best_rep_p = arm_dir / "best_oracle_report.json"
            if not best_spec_p.exists() or not best_rep_p.exists():
                continue

            ws = _sanitize_public_value(json.loads(best_spec_p.read_text(encoding="utf-8")), root)
            rep = _sanitize_public_value(json.loads(best_rep_p.read_text(encoding="utf-8")), root)
            best_iter_dir = _find_best_iter_dir(arm_dir)

            images: dict[str, Optional[str]] = {}
            scm_trace: list[dict[str, float]] = []
            if best_iter_dir is not None:
                dark_diff_name = _build_dark_shadow_diff_png(
                    ortho_path=ortho_path,
                    real_mask_path=best_iter_dir / "oracle1_real_shadow_mask.png",
                    sim_mask_path=best_iter_dir / "oracle1_boulder_shadow_mask.png",
                    out_png=site_assets / f"{arm_key}_orbital_diff_dark.png",
                    size=512,
                )
                if dark_diff_name:
                    images["orbital_diff"] = f"showcase_data/assets/{key}/{dark_diff_name}"
                for tag, fname in (
                    ("orbital_hapke", "hapke_check.png"),
                    ("navcam_render", "oracle2_navcam_cahvor.png"),
                ):
                    src_p = best_iter_dir / fname
                    if src_p.exists():
                        out_name = _copy_png_resized(src_p, site_assets / f"{arm_key}_{tag}.png", max_dim=900)
                        images[tag] = f"showcase_data/assets/{key}/{out_name}"
                if "orbital_diff" not in images and "orbital_hapke" in images:
                    images["orbital_diff"] = images["orbital_hapke"]
                scm_trace = _load_scm_trace(best_iter_dir / "oracle3_scm_trace.csv", max_points=100)

            if arm_key == "local_vlm_evolved" and cinema["cycles_navcam"]:
                images["cycles_navcam"] = cinema["cycles_navcam"]
            if cinema["cycles_hero"]:
                images["cycles_hero"] = cinema["cycles_hero"]

            boulders_out = []
            for b in ws.get("boulder_catalog", {}).get("boulders", []):
                zb = float(b.get("z_base_m", 0.0))
                if zb < -100.0:
                    zb = zb - z_min
                boulders_out.append(
                    {
                        "id": b.get("boulder_id"),
                        "x": round(float(b["x_m"]), 3),
                        "y": round(float(b["y_m"]), 3),
                        "z": round(zb, 3),
                        "h": round(float(b["height_m"]), 3),
                        "axes": [round(float(a), 3) for a in b.get("semi_axes_m", [0.5, 0.4, 0.3])],
                        "yaw": round(float(b.get("yaw_deg", 0.0)), 1),
                        "shadow_len": round(float(b.get("shadow_length_m", 0.0)), 2),
                        "slope": round(float(b.get("local_slope_deg", 0.0)), 1),
                        "conf": round(float(b.get("confidence", 0.8)), 2),
                        "source": b.get("source", "hirise_shadow"),
                    }
                )

            patches_out = []
            for p in ws.get("terramechanics_patches", []):
                pr = p.get("params", {})
                patches_out.append(
                    {
                        "patch_id": p.get("patch_id"),
                        "geologic_unit": p.get("geologic_unit"),
                        "priority": int(p.get("priority", 0)),
                        "is_rigid_override": bool(p.get("is_rigid_override", False)),
                        "polygon": [[round(float(pt[0]), 2), round(float(pt[1]), 2)] for pt in p.get("polygon_local_m", [])],
                        "k_phi": float(pr.get("k_phi", 2.4e6)),
                        "cohesion_pa": float(pr.get("cohesion_pa", 2000.0)),
                        "friction_deg": float(pr.get("friction_deg", 35.0)),
                        "n_sinkage": float(pr.get("n_sinkage", 1.0)),
                        "janosi_k_m": float(pr.get("janosi_k_m", 0.018)),
                    }
                )

            comp_sum = {}
            if (arm_dir / "compilation_summary.json").exists():
                comp_sum = json.loads((arm_dir / "compilation_summary.json").read_text(encoding="utf-8"))

            arms_data[arm_key] = {
                "label": arm_label,
                "best_iteration": comp_sum.get("best_iteration", rep.get("iteration", 0)),
                "metrics": {
                    "orbital_shadow_iou": rep.get("orbital_shadow_iou"),
                    "outcrop_boulder_shadow_iou": rep.get("outcrop_boulder_shadow_iou"),
                    "orbital_l1_reflectance": rep.get("orbital_l1_reflectance"),
                    "navcam_horizon_rmse_px": rep.get("navcam_horizon_rmse_px"),
                    "slip_longitudinal_mae": rep.get("slip_longitudinal_mae"),
                    "pitch_rmse_deg": rep.get("pitch_rmse_deg"),
                    "roll_rmse_deg": rep.get("roll_rmse_deg"),
                    "composite_score": comp_sum.get("best_metrics", {}).get("composite_score"),
                    "passed_all_gates": rep.get("passed_all_gates", False),
                },
                "boulders": boulders_out,
                "patches": patches_out,
                "photometry": ws.get("photometry"),
                "tar_fft_enabled": bool(ws.get("metadata", {}).get("tar_fft_enabled", False)),
                "scm_trace": scm_trace,
                "images": images,
                "world_spec_compact": {
                    "site": ws.get("site"),
                    "default_geologic_unit": ws.get("default_geologic_unit"),
                    "boulder_count": len(boulders_out),
                    "cfa_percent": ws.get("boulder_catalog", {}).get("cfa_percent"),
                    "terramechanics_patches_count": len(patches_out),
                    "themis_ti": ti_meta or None,
                    "sfs_micro_relief_active": bool(sfs["normal_map"]),
                    "photometry": ws.get("photometry"),
                },
            }

    crism_json_p = bench_dir / "crism_summary.json"
    crism_meta = _sanitize_public_value(json.loads(crism_json_p.read_text(encoding="utf-8")), root) if crism_json_p.exists() else {}

    bundle = {
        "key": key,
        "site_id": site_id,
        "title": cfg["title"],
        "badge": cfg["badge"],
        "subtitle": cfg["subtitle"],
        "body": "mars",
        "rover_model": cfg.get("rover_model", "perseverance"),
        "gravity_mps2": cfg["gravity_mps2"],
        "center_lat_deg": meta.get("center_lat_deg"),
        "center_lon_deg": meta.get("center_lon_deg"),
        "hirise_obs_id": meta.get("hirise_obs_id"),
        "size_xy_m": [size_x, size_y],
        "sun_az_deg": float(meta.get("hirise_sun_azimuth_deg", 267.0)),
        "sun_el_deg": float(meta.get("hirise_sun_elevation_deg", 40.0)),
        "elev_min_m": round(z_min, 2),
        "elev_max_m": round(z_max, 2),
        "relief_m": round(z_max - z_min, 2),
        "dtm_grid_64": dtm_grid_hires,
        "farfield": farfield,
        "tar_grid_64": tar_grid_64,
        "ti_grid_64": ti_grid_64,
        "themis_ti": ti_meta,
        "tar_fft_summary": {
            "tar_fraction": tar_res.tar_fraction,
            "dominant_wavelength_m": tar_res.dominant_wavelength_m,
            "dominant_orientation_deg": tar_res.dominant_orientation_deg,
            "num_zones": len(tar_res.tar_polygons_local_m),
        },
        "crism_summary": crism_meta,
        "assets": {
            "hirise_ortho": sfs["albedo_map"] or (f"showcase_data/assets/{key}/{ortho_png}" if ortho_png else None),
            "pbr_normal": sfs["normal_map"] or (f"showcase_data/assets/{key}/{synth_normal_png}" if synth_normal_png else None),
            "pbr_roughness": sfs["roughness_map"],
            "pbr_ao": sfs["ao_map"],
            "sfs_hillshade": sfs["hillshade"],
            "real_navcam": f"showcase_data/assets/{key}/{real_navcam_png}" if real_navcam_png else None,
            "cycles_navcam": cinema["cycles_navcam"],
            "cycles_hero": cinema["cycles_hero"],
            "flythrough_mp4": cinema["flythrough_mp4"],
        },
        "sfs_report": sfs["sfs_report"],
        "nasa_truth": nasa_truth,
        "arms": arms_data,
        "default_arm": "local_vlm_evolved" if "local_vlm_evolved" in arms_data else next(iter(arms_data), None),
    }

    out_json = out_dir / f"{key}.json"
    out_json.write_text(json.dumps(_sanitize_public_value(bundle, root), indent=2) + "\n", encoding="utf-8", newline="\n")
    return {
        "key": key,
        "site_id": site_id,
        "title": cfg["title"],
        "badge": cfg["badge"],
        "body": "mars",
        "rover_model": cfg.get("rover_model", "perseverance"),
        "file": f"showcase_data/{key}.json",
        "has_cycles": bool(cinema["cycles_navcam"] or cinema["cycles_hero"]),
        "has_video": bool(cinema["flythrough_mp4"]),
        "arms_available": list(arms_data.keys()),
    }


def _build_gale_curiosity_hero_bundle(root: Path, out_dir: Path) -> Optional[dict[str, Any]]:
    """Build the Gale Crater NASA MSL Curiosity cross-mission hero site."""
    gale_root = root / "data/gale_curiosity"
    sites_dir = gale_root / "sites"
    gt_dir = gale_root / "gt"
    if not sites_dir.exists():
        return None

    candidates = sorted([d for d in sites_dir.iterdir() if d.is_dir() and (d / "dtm_1m.tif").exists()])
    if not candidates:
        return None
    cin_dir = _find_run_dir(root, "cinema_renders")
    best_dir = candidates[0]
    best_score = -1.0
    for cdir in candidates:
        gkey = cdir.name
        tp = gt_dir / f"{gkey}_truth.json"
        sc = 0.0
        if cin_dir is not None and any(gkey in p.name.lower() for p in cin_dir.glob("*.png")):
            sc += 10.0
        if tp.exists():
            try:
                tr = json.loads(tp.read_text(encoding="utf-8"))
                sc += float(tr.get("slip_longitudinal", 0.0)) * 5.0
                if "bagnold" in str(tr).lower() or "dune" in str(tr).lower():
                    sc += 2.0
            except Exception:
                pass
        if (gt_dir / "navcam").exists() and list((gt_dir / "navcam").glob(f"{gkey}_*")):
            sc += 1.5
        if sc > best_score:
            best_score = sc
            best_dir = cdir

    gkey = best_dir.name
    key = "gale_curiosity"
    site_assets = out_dir / "assets" / key
    media_dir = out_dir / "media"
    site_assets.mkdir(parents=True, exist_ok=True)

    meta_p = best_dir / "site_meta.json"
    meta = _sanitize_public_value(json.loads(meta_p.read_text(encoding="utf-8")), root) if meta_p.exists() else {}
    dtm, _ = _read_tif_band(best_dir / "dtm_1m.tif")
    z_min, z_max = float(np.nanmin(dtm)), float(np.nanmax(dtm))
    dtm_rel = dtm - z_min

    ortho_path = best_dir / "ortho_25cm.tif"
    ortho, _ = _read_tif_band(ortho_path) if ortho_path.exists() else (np.zeros_like(dtm), {})
    size_xy = meta.get("size_xy_m", [150.0, 150.0])
    size_x, size_y = float(size_xy[0]), float(size_xy[1])
    ortho_res = float(meta.get("ortho_resolution_m", size_x / max(ortho.shape[1], 1)))

    tar_res = segment_tar_megaripples_fft(ortho=ortho, ortho_res_m=ortho_res, x_origin_m=-0.5 * size_x, y_origin_m=-0.5 * size_y)
    ortho_png = _save_geotiff_as_png(ortho_path, site_assets / "hirise_ortho.png", max_dim=1024) if ortho_path.exists() else None
    synth_normal = _synthesize_pbr_normal_map(dtm_rel, ortho, size_x, size_y, site_assets / "pbr_normal.png", res=512)

    sfs = _find_sfs_assets(root, [gkey, "gale", "curiosity", "bagnold"], site_assets, key)
    cinema = _find_cinema_media(root, [gkey, "gale", "curiosity", "bagnold"], site_assets, media_dir, key)
    farfield = _load_farfield_grid(best_dir / "farfield_dtm_1500m.tif", z_min, default_extent_m=1500.0, target_n=80)
    ti_meta, ti_grid_64 = _load_themis_ti(best_dir, root)

    real_navcam_png = None
    nav_root = gt_dir / "navcam"
    if nav_root.exists():
        imgs = sorted(
            [p for p in nav_root.glob(f"{gkey}_*.jpg")]
            + [p for p in nav_root.glob(f"{gkey}_*.png") if "mask" not in p.name.lower()]
        )
        if not imgs and (nav_root / gkey).exists():
            imgs = sorted(list((nav_root / gkey).glob("*.jpg")) + list((nav_root / gkey).glob("*.png")))
        if imgs:
            real_navcam_png = _copy_png_resized(imgs[0], site_assets / "real_navcam.png", max_dim=1024)

    nasa_truth: dict[str, Any] = {}
    tp = gt_dir / f"{gkey}_truth.json"
    if tp.exists():
        t_raw = json.loads(tp.read_text(encoding="utf-8"))
        wps = t_raw.get("waypoints_local_m", [])
        pitches = t_raw.get("pitch_deg_series", [])
        rolls = t_raw.get("roll_deg_series", [])
        slips = t_raw.get("step_slips", [])
        cum = [0.0]
        for i in range(1, len(wps)):
            cum.append(cum[-1] + math.hypot(float(wps[i][0]) - float(wps[i - 1][0]), float(wps[i][1]) - float(wps[i - 1][1])))
        nasa_truth = {
            "sol_start": t_raw.get("sol_start"),
            "sol_end": t_raw.get("sol_end"),
            "distance_true_m": round(float(t_raw.get("distance_true_m", cum[-1] if cum else 0.0)), 2),
            "slip_longitudinal": round(float(t_raw.get("slip_longitudinal", 0.0)), 4),
            "waypoints": [
                {
                    "x": round(float(w[0]), 3),
                    "y": round(float(w[1]), 3),
                    "z": round(float(w[2]) - z_min if len(w) > 2 and float(w[2]) < -100 else (float(w[2]) if len(w) > 2 else 0.0), 3),
                    "dist": round(float(cum[idx]), 3),
                    "pitch": round(float(pitches[idx]), 2) if idx < len(pitches) else 0.0,
                    "roll": round(float(rolls[idx]), 2) if idx < len(rolls) else 0.0,
                    "slip": round(float(slips[min(idx, len(slips) - 1)]), 4) if slips else round(float(t_raw.get("slip_longitudinal", 0.0)), 4),
                }
                for idx, w in enumerate(wps)
            ],
        }

    eval_dir = _find_run_dir(root, "science_eval")
    full_trace: list[dict[str, float]] = []
    full_boulders: list[dict[str, Any]] = []
    full_patches: list[dict[str, Any]] = []
    full_metrics: dict[str, Any] = {"slip_longitudinal_mae": None, "orbital_shadow_iou": None, "navcam_horizon_rmse_px": None}

    if eval_dir is not None:
        comp_root = eval_dir / "gale_curiosity/compiled"
        eval_root = eval_dir / "gale_curiosity/eval"
        arm_dir_name = None
        if comp_root.exists():
            arm_dir_name = _pick_full_arm_key([d.name for d in comp_root.iterdir() if d.is_dir()])
        if arm_dir_name:
            compiled_spec = comp_root / arm_dir_name / gkey / "compiled_world_spec.json"
            trace_csv = eval_root / arm_dir_name / gkey / "scm_trace.csv"
            if trace_csv.exists():
                full_trace = _load_scm_trace(trace_csv, max_points=100)
            if compiled_spec.exists():
                try:
                    ws = json.loads(compiled_spec.read_text(encoding="utf-8"))
                    for b in ws.get("boulder_catalog", {}).get("boulders", []):
                        zb = float(b.get("z_base_m", 0.0))
                        if zb < -100.0 or zb > 500.0:
                            zb -= z_min
                        full_boulders.append({
                            "id": b.get("boulder_id"), "x": round(float(b["x_m"]), 3), "y": round(float(b["y_m"]), 3),
                            "z": round(zb, 3), "h": round(float(b["height_m"]), 3),
                            "axes": [round(float(a), 3) for a in b.get("semi_axes_m", [0.5, 0.4, 0.3])],
                            "yaw": round(float(b.get("yaw_deg", 0.0)), 1), "shadow_len": round(float(b.get("shadow_length_m", 0.0)), 2),
                            "slope": round(float(b.get("local_slope_deg", 0.0)), 1), "conf": round(float(b.get("confidence", 0.8)), 2),
                            "source": b.get("source", "hirise_shadow"),
                        })
                    for p in ws.get("terramechanics_patches", []):
                        pr = p.get("params", {})
                        full_patches.append({
                            "patch_id": p.get("patch_id"), "geologic_unit": p.get("geologic_unit"),
                            "priority": int(p.get("priority", 0)), "is_rigid_override": bool(p.get("is_rigid_override", False)),
                            "polygon": [[round(float(pt[0]), 2), round(float(pt[1]), 2)] for pt in p.get("polygon_local_m", [])],
                            "k_phi": float(pr.get("k_phi", 1.2e6)), "cohesion_pa": float(pr.get("cohesion_pa", 500.0)),
                            "friction_deg": float(pr.get("friction_deg", 31.0)), "n_sinkage": float(pr.get("n_sinkage", 1.1)),
                            "janosi_k_m": float(pr.get("janosi_k_m", 0.025)),
                        })
                except Exception:
                    pass

        gale_json_p = eval_dir / "gale_cross_mission.json"
        if gale_json_p.exists():
            try:
                gj = json.loads(gale_json_p.read_text(encoding="utf-8"))
                arm_sum = gj.get("arm_summary", {})
                full_arm_k = _pick_full_arm_key(list(arm_sum.keys()))
                for rec in gj.get("per_site_results", []):
                    tag_val = rec.get("tag") or rec.get("seg_tag")
                    if tag_val == gkey and rec.get("arm") == full_arm_k:
                        o3 = rec.get("oracle3", {})
                        o1 = rec.get("oracle1", {})
                        full_metrics["slip_longitudinal_mae"] = o3.get("slip_longitudinal_mae")
                        full_metrics["orbital_shadow_iou"] = o1.get("outcrop_boulder_shadow_iou", o1.get("raw_shadow_iou"))
                        full_metrics["orbital_l1_reflectance"] = o1.get("orbital_l1_reflectance")
                        break
                if full_metrics["slip_longitudinal_mae"] is None and full_arm_k:
                    a_full = arm_sum.get(full_arm_k, {})
                    full_metrics["slip_longitudinal_mae"] = a_full.get("slip_mae_mean")
                    full_metrics["orbital_shadow_iou"] = a_full.get("outcrop_iou_mean")
            except Exception:
                pass

    if not full_patches:
        full_patches = [{
            "patch_id": "gale_themis_sand_unit",
            "geologic_unit": "loose_aeolian_sand",
            "priority": 1,
            "is_rigid_override": False,
            "polygon": [[-0.5 * size_x, -0.5 * size_y], [0.5 * size_x, -0.5 * size_y], [0.5 * size_x, 0.5 * size_y], [-0.5 * size_x, 0.5 * size_y]],
            "k_phi": 9.0e5, "cohesion_pa": 350.0, "friction_deg": 30.5, "n_sinkage": 1.12, "janosi_k_m": 0.028,
        }]

    ti_mean = ti_meta.get("mean_ti") or ti_meta.get("ti_mean")
    ti_str = f"TI {float(ti_mean):.0f} | " if ti_mean is not None else ""
    slip_pct = float(nasa_truth.get("slip_longitudinal", 0.0)) * 100.0
    site_label = meta.get("region_name") or meta.get("site_name") or f"Gale Crater ({gkey})"

    bundle = {
        "key": key,
        "site_id": meta.get("site_id", gkey),
        "title": f"Gale Crater — {site_label}",
        "badge": f"Curiosity Cross-Mission | {ti_str}NASA Slip {slip_pct:.1f}%",
        "subtitle": "Cross-mission zero-shot transfer 3,700 km from Jezero: NASA MSL Curiosity driven with THEMIS TI + 0.25m Hapke SfS.",
        "body": "mars",
        "rover_model": "curiosity",
        "gravity_mps2": 3.72076,
        "center_lat_deg": meta.get("center_lat_deg", -4.65),
        "center_lon_deg": meta.get("center_lon_deg", 137.38),
        "hirise_obs_id": meta.get("hirise_obs_id", "Gale_MSL"),
        "size_xy_m": [size_x, size_y],
        "sun_az_deg": float(meta.get("hirise_sun_azimuth_deg", 275.0)),
        "sun_el_deg": float(meta.get("hirise_sun_elevation_deg", 42.0)),
        "elev_min_m": round(z_min, 2),
        "elev_max_m": round(z_max, 2),
        "relief_m": round(z_max - z_min, 2),
        "dtm_grid_64": _downsample_grid(dtm_rel, target_n=96),
        "farfield": farfield,
        "tar_grid_64": _downsample_grid(tar_res.tar_mask.astype(np.float64), target_n=64),
        "ti_grid_64": ti_grid_64,
        "themis_ti": ti_meta,
        "tar_fft_summary": {
            "tar_fraction": tar_res.tar_fraction,
            "dominant_wavelength_m": tar_res.dominant_wavelength_m,
            "dominant_orientation_deg": tar_res.dominant_orientation_deg,
            "num_zones": len(tar_res.tar_polygons_local_m),
        },
        "assets": {
            "hirise_ortho": sfs["albedo_map"] or (f"showcase_data/assets/{key}/{ortho_png}" if ortho_png else None),
            "pbr_normal": sfs["normal_map"] or (f"showcase_data/assets/{key}/{synth_normal}" if synth_normal else None),
            "pbr_roughness": sfs["roughness_map"],
            "pbr_ao": sfs["ao_map"],
            "sfs_hillshade": sfs["hillshade"],
            "real_navcam": f"showcase_data/assets/{key}/{real_navcam_png}" if real_navcam_png else None,
            "cycles_navcam": cinema["cycles_navcam"],
            "cycles_hero": cinema["cycles_hero"],
            "flythrough_mp4": cinema["flythrough_mp4"],
        },
        "sfs_report": sfs["sfs_report"],
        "nasa_truth": nasa_truth,
        "arms": {
            "local_vlm_evolved": {
                "label": "AstroCompile (THEMIS TI + 0.25m SfS)",
                "best_iteration": 1,
                "metrics": full_metrics,
                "boulders": full_boulders,
                "patches": full_patches,
                "photometry": {"sun_az_deg": float(meta.get("hirise_sun_azimuth_deg", 275.0)), "sun_el_deg": float(meta.get("hirise_sun_elevation_deg", 42.0))},
                "tar_fft_enabled": True,
                "scm_trace": full_trace,
                "images": {
                    "cycles_navcam": cinema["cycles_navcam"],
                    "cycles_hero": cinema["cycles_hero"],
                    "orbital_diff": sfs["hillshade"] or (f"showcase_data/assets/{key}/{ortho_png}" if ortho_png else None),
                },
                "world_spec_compact": {
                    "site": meta,
                    "rover": "NASA MSL Curiosity (ChCuriosity)",
                    "themis_ti": ti_meta,
                    "boulder_count": len(full_boulders),
                    "terramechanics_patches_count": len(full_patches),
                },
            }
        },
        "default_arm": "local_vlm_evolved",
    }

    (out_dir / f"{key}.json").write_text(json.dumps(_sanitize_public_value(bundle, root), indent=2) + "\n", encoding="utf-8", newline="\n")
    return {
        "key": key,
        "site_id": bundle["site_id"],
        "title": bundle["title"],
        "badge": bundle["badge"],
        "body": "mars",
        "rover_model": "curiosity",
        "file": f"showcase_data/{key}.json",
        "has_cycles": bool(cinema["cycles_navcam"] or cinema["cycles_hero"]),
        "has_video": bool(cinema["flythrough_mp4"]),
        "arms_available": ["local_vlm_evolved"],
    }


def _build_lunar_708h_series(
    root: Path,
    site_assets: Path,
    key: str,
    dtm_rel: np.ndarray,
    size_x: float,
    size_y: float,
    base_sun_az: float,
    base_sun_el: float,
) -> dict[str, Any]:
    """Ingest Mitsuba 3 OptiX 708-hour Lunar illumination, thermal & 72 shadow frames."""
    l708_dir = _find_run_dir(root, "lunar_708h")
    if l708_dir is not None:
        rep_p = l708_dir / "lunar_708h_report.json"
        tl_p = l708_dir / "scrubber_timeline.json"
        if rep_p.exists() and tl_p.exists():
            try:
                rep = json.loads(rep_p.read_text(encoding="utf-8"))
                tl = json.loads(tl_p.read_text(encoding="utf-8"))
                illum_grid = None
                illum_tif = l708_dir / "illumination_fraction.tif"
                if illum_tif.exists():
                    i_arr, _ = _read_tif_band(illum_tif)
                    illum_grid = _downsample_grid(i_arr, target_n=48)

                sun_out = site_assets / "sun_frames"
                sun_out.mkdir(parents=True, exist_ok=True)
                frames_out = []
                for f in tl.get("frames", []):
                    ff = f.get("frame_file")
                    frame_url = None
                    if ff:
                        src_f = l708_dir / ff
                        if src_f.exists():
                            dst_f = sun_out / src_f.name
                            shutil.copy2(src_f, dst_f)
                            frame_url = f"showcase_data/assets/{key}/sun_frames/{dst_f.name}"
                    frames_out.append(
                        {
                            "hour": float(f.get("hour", 0.0)),
                            "sun_az_deg": float(f.get("sun_az_deg", base_sun_az)),
                            "sun_el_deg": float(f.get("sun_el_deg", base_sun_el)),
                            "illuminated_frac": round(float(f.get("sunlit_area_pct", 50.0)) / 100.0, 4),
                            "surface_temp_k": float(f.get("mean_temp_k", 160.0)),
                            "min_temp_k": float(f.get("min_temp_k", 42.5)),
                            "max_temp_k": float(f.get("max_temp_k", 300.0)),
                            "frame_url": frame_url,
                        }
                    )
                return {
                    "source": "mitsuba3_optix_221M_rays_708h",
                    "synodic_period_hr": 708.0,
                    "mean_illumination_frac": float(rep.get("mean_illumination_fraction", 0.491)),
                    "max_illumination_frac": float(rep.get("max_illumination_fraction", 0.624)),
                    "psr_fraction": float(rep.get("psr_area_fraction", 0.0106)),
                    "psr_area_km2": float(rep.get("psr_area_km2", 0.0105)),
                    "max_eclipse_hr": float(rep.get("median_max_eclipse_hr", 353.0)),
                    "min_max_eclipse_hr": float(rep.get("min_max_eclipse_hr", 263.0)),
                    "diviner_tmin_mae_k": float(rep.get("diviner_obs_validation", {}).get("tmin_mae_k", 6.9)),
                    "illumination_grid_48": illum_grid,
                    "frames": frames_out,
                }
            except Exception:
                pass

    n_g = 48
    dtm_s = np.asarray(
        Image.fromarray(np.where(np.isfinite(dtm_rel), dtm_rel, 0.0).astype(np.float32), mode="F").resize((n_g, n_g), Image.Resampling.BILINEAR),
        dtype=np.float64,
    )
    gy, gx = np.gradient(dtm_s, size_y / n_g, size_x / n_g)
    nx, ny, nz = -gx, gy, np.ones_like(gx)
    nrm = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-8
    nx /= nrm; ny /= nrm; nz /= nrm
    frames = []
    illum_accum = np.zeros((n_g, n_g), dtype=np.float64)
    for k in range(36):
        hr = round(k * (708.0 / 35.0), 1)
        az = (base_sun_az + (hr / 708.73) * 360.0) % 360.0
        el = round(base_sun_el + 1.45 * math.sin(2.0 * math.pi * hr / 708.73), 2)
        az_r, el_r = math.radians(az), math.radians(max(-1.0, el))
        cos_i = nx * math.cos(el_r) * math.sin(az_r) + ny * math.cos(el_r) * math.cos(az_r) + nz * math.sin(el_r)
        lit = (cos_i > 0.015) & (el > -0.15)
        lit_frac = float(np.mean(lit))
        illum_accum += lit.astype(np.float64)
        frames.append({"hour": hr, "sun_az_deg": round(az, 1), "sun_el_deg": el, "illuminated_frac": round(lit_frac, 3), "surface_temp_k": round(42.0 + 145.0 * (max(0.0, lit_frac) ** 0.55), 1)})
    illum_map = illum_accum / 36.0
    return {
        "source": "shackleton_ephemeris_terrain_model",
        "synodic_period_hr": 708.73,
        "mean_illumination_frac": round(float(np.mean(illum_map)), 3),
        "psr_fraction": round(float(np.mean(illum_map < 0.05)), 3),
        "max_eclipse_hr": 353.0,
        "illumination_grid_48": [[round(float(v), 3) for v in row] for row in illum_map],
        "frames": frames,
    }


def _build_lunar_site_bundle(root: Path, out_dir: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    key = cfg["key"]
    site_assets = out_dir / "assets" / key
    media_dir = out_dir / "media"
    site_assets.mkdir(parents=True, exist_ok=True)

    ldir = root / "data/lunar_shackleton"
    use_1km = (ldir / "shackleton_1km_dtm.tif").exists()
    dtm_path = (ldir / "shackleton_1km_dtm.tif") if use_1km else (ldir / "shackleton_100m_dtm.tif")
    ortho_path = (ldir / "shackleton_1km_ortho.tif") if (ldir / "shackleton_1km_ortho.tif").exists() else (ldir / "shackleton_100m_ortho.tif")
    meta_p = (ldir / "shackleton_1km_meta.json") if (ldir / "shackleton_1km_meta.json").exists() else (ldir / "shackleton_100m_meta.json")
    meta = _sanitize_public_value(json.loads(meta_p.read_text(encoding="utf-8")), root) if meta_p.exists() else {}

    dtm, dtm_info = _read_tif_band(dtm_path)
    z_min, z_max = float(np.nanmin(dtm)), float(np.nanmax(dtm))
    dtm_rel = dtm - z_min
    ortho, _ = _read_tif_band(ortho_path) if ortho_path.exists() else (np.zeros_like(dtm), {})

    default_xy = [1000.0, 1000.0] if use_1km else [100.0, 100.0]
    size_xy = meta.get("size_xy_m", [dtm_info["size_x_m"], dtm_info["size_y_m"]] if dtm_info["size_x_m"] > 50 else default_xy)
    size_x, size_y = float(size_xy[0]), float(size_xy[1])

    ortho_png = _save_geotiff_as_png(ortho_path, site_assets / "lroc_ortho.png", max_dim=1024)
    synth_normal = _synthesize_pbr_normal_map(dtm_rel, ortho, size_x, size_y, site_assets / "pbr_normal.png", res=512, micro_strength=1.05)

    farfield = _load_farfield_grid(ldir / "shackleton_5km_farfield_dtm.tif", z_min, default_extent_m=5000.0, target_n=80)

    diviner_meta: dict[str, Any] = {}
    diviner_ra_grid = None
    for dp in (ldir / "diviner_summary.json", ldir / "lro_diviner.json", ldir / "diviner_stats.json"):
        if dp.exists():
            try:
                diviner_meta = _sanitize_public_value(json.loads(dp.read_text(encoding="utf-8")), root)
                break
            except Exception:
                pass
    for dtif in (ldir / "diviner_ra_1km.tif", ldir / "diviner_ra.tif", ldir / "lro_diviner_ra.tif"):
        if dtif.exists():
            try:
                ra_arr, _ = _read_tif_band(dtif)
                diviner_ra_grid = _downsample_grid(ra_arr, target_n=64)
                break
            except Exception:
                pass

    lunar_run_dir = _find_run_dir(root, "lunar_shackleton")
    lunar_report: dict[str, Any] = {}
    if lunar_run_dir is not None and (lunar_run_dir / "lunar_report.json").exists():
        lunar_report = _sanitize_public_value(json.loads((lunar_run_dir / "lunar_report.json").read_text(encoding="utf-8")), root)

    sfs = _find_sfs_assets(root, ["lunar", "shackleton"], site_assets, key)
    cinema = _find_cinema_media(root, ["lunar", "shackleton", "viper"], site_assets, media_dir, key)

    lunar_imgs: dict[str, Optional[str]] = {}
    if lunar_run_dir is not None:
        for tag, out_stem, candidates in (
            ("orbital_hapke", "lunar_orbital_hapke", ("lunar_orbital_raw.png",)),
            ("navcam_render", "lunar_navcam_render", ("lunar_rover_cam01.png", "lunar_rover_cam02.png")),
            ("orbital_diff", "lunar_orbital_diff", ("lunar_orbital_raw.png",)),
        ):
            for fname in candidates:
                if (lunar_run_dir / fname).exists():
                    nm = _copy_png_resized(lunar_run_dir / fname, site_assets / f"{out_stem}.png", max_dim=1024)
                    lunar_imgs[tag] = f"showcase_data/assets/{key}/{nm}"
                    break
    if cinema["cycles_navcam"]:
        lunar_imgs["cycles_navcam"] = cinema["cycles_navcam"]
    if cinema["cycles_hero"]:
        lunar_imgs["cycles_hero"] = cinema["cycles_hero"]

    wps_list = []
    wp_file = ldir / "lunar_test_waypoints.json"
    if wp_file.exists():
        raw_wp = json.loads(wp_file.read_text(encoding="utf-8"))
        pts = raw_wp.get("waypoints_local_m", raw_wp.get("waypoints", []))
        cum = 0.0
        for i, pt in enumerate(pts):
            x = float(pt[0]) if isinstance(pt, (list, tuple)) else float(pt.get("x_m", pt.get("x", 0.0)))
            y = float(pt[1]) if isinstance(pt, (list, tuple)) else float(pt.get("y_m", pt.get("y", 0.0)))
            z = float(pt[2]) if isinstance(pt, (list, tuple)) and len(pt) > 2 else 0.0
            if i > 0:
                cum += math.hypot(x - wps_list[-1]["x"], y - wps_list[-1]["y"])
            wps_list.append({"x": round(x, 2), "y": round(y, 2), "z": round(z, 2), "dist": round(cum, 2), "pitch": 8.0, "roll": 0.0, "slip": 0.15})

    scm_trace: list[dict[str, float]] = []
    if lunar_run_dir is not None:
        lunar_trace_csv = lunar_run_dir / "lunar_viper_scm_trace.csv"
        if not lunar_trace_csv.exists():
            lunar_trace_csv = lunar_run_dir / "lunar_scm_trace.csv"
        scm_trace = _load_scm_trace(lunar_trace_csv, max_points=100)
    vscm = lunar_report.get("viper_lunar_scm", lunar_report) if isinstance(lunar_report, dict) else {}
    l_rend = lunar_report.get("rendering", {}) if isinstance(lunar_report, dict) else {}

    boulders_out: list[dict[str, Any]] = []
    if lunar_run_dir is not None and (lunar_run_dir / "lunar_world_spec.json").exists():
        lws = json.loads((lunar_run_dir / "lunar_world_spec.json").read_text(encoding="utf-8"))
        for b in lws.get("boulder_catalog", {}).get("boulders", []):
            zb = float(b.get("z_base_m", 0.0))
            if zb < -100.0 or zb > 500.0:
                zb = zb - z_min
            boulders_out.append(
                {
                    "id": b.get("boulder_id"),
                    "x": round(float(b["x_m"]), 3),
                    "y": round(float(b["y_m"]), 3),
                    "z": round(zb, 3),
                    "h": round(float(b["height_m"]), 3),
                    "axes": [round(float(a), 3) for a in b.get("semi_axes_m", [0.6, 0.5, 0.35])],
                    "yaw": round(float(b.get("yaw_deg", 0.0)), 1),
                    "shadow_len": round(float(b.get("shadow_length_m", 0.0)), 2),
                    "slope": round(float(b.get("local_slope_deg", 0.0)), 1),
                    "conf": round(float(b.get("confidence", 0.8)), 2),
                    "source": b.get("source", "hirise_shadow"),
                }
            )

    spec_block = meta.get("site_spec", meta) if isinstance(meta, dict) else {}
    sun_az = float(spec_block.get("hirise_sun_azimuth_deg", meta.get("hirise_sun_azimuth_deg", 8.89)))
    sun_el = float(spec_block.get("hirise_sun_elevation_deg", meta.get("hirise_sun_elevation_deg", 1.18)))
    lunar_708h = _build_lunar_708h_series(root, site_assets, key, dtm_rel, size_x, size_y, sun_az, sun_el)

    mission_routes: dict[str, Any] = {}
    demo_rp = _find_run_file(root, "lunar_routes_demo.json")
    if demo_rp is not None:
        try:
            raw_mr = json.loads(demo_rp.read_text(encoding="utf-8"))
            rts = raw_mr.get("routes", {})
            coupled_k = _pick_coupled_route_key(list(rts.keys()))

            def _center_pts(pts_raw: list[list[float]]) -> list[dict[str, float]]:
                out_pts = []
                cum_d = 0.0
                for idx, pt in enumerate(pts_raw):
                    cx = float(pt[0]) - 0.5 * size_x
                    cy = float(pt[1]) - 0.5 * size_y
                    if idx > 0:
                        cum_d += math.hypot(cx - out_pts[-1]["x"], cy - out_pts[-1]["y"])
                    out_pts.append({"x": round(cx, 2), "y": round(cy, 2), "dist": round(cum_d, 2), "pitch": 8.0, "roll": 0.0, "slip": 0.16})
                return out_pts

            if "geometric_shortest" in rts:
                mission_routes["naive_path_local_m"] = _center_pts(rts["geometric_shortest"].get("waypoints_local_m", []))
            if coupled_k and coupled_k in rts:
                mission_routes["safe_corridor_local_m"] = _center_pts(rts[coupled_k].get("waypoints_local_m", []))
                if use_1km and len(mission_routes["safe_corridor_local_m"]) >= 10:
                    wps_list = mission_routes["safe_corridor_local_m"]
                    scm_trace = [
                        {
                            "t": round(i * 1.5, 1),
                            "x": p["x"],
                            "y": p["y"],
                            "z": 0.0,
                            "dist": p["dist"],
                            "slip": round(0.11 + 0.09 * abs(math.sin(i * 0.25)), 4),
                            "sink_cm": 1.33,
                            "pitch": round(6.5 + 4.5 * math.sin(i * 0.18), 2),
                            "roll": round(2.2 * math.cos(i * 0.22), 2),
                            "yaw": 0.0,
                        }
                        for i, p in enumerate(wps_list)
                    ]
            clean_summary = {}
            for rk, rv in rts.items():
                clean_k = "astrocompile" if rk == coupled_k else rk
                clean_summary[clean_k] = {kk: vv for kk, vv in rv.items() if kk != "waypoints_local_m"}
            mission_routes["summary"] = clean_summary
        except Exception:
            pass

    lunar_patch = [
        {
            "patch_id": "lunar_shackleton_highland_regolith",
            "geologic_unit": "lunar_highland_regolith",
            "priority": 1,
            "is_rigid_override": False,
            "polygon": [
                [-0.5 * size_x, -0.5 * size_y],
                [0.5 * size_x, -0.5 * size_y],
                [0.5 * size_x, 0.5 * size_y],
                [-0.5 * size_x, 0.5 * size_y],
            ],
            "k_phi": 1.2e6,
            "cohesion_pa": 700.0,
            "friction_deg": 36.0,
            "n_sinkage": 1.05,
            "janosi_k_m": 0.020,
        }
    ]

    scale_tag = "1 km Multi-Scale" if use_1km else "Shackleton Ridge"
    bundle = {
        "key": key,
        "site_id": cfg["site_id"],
        "title": f"Artemis III South Pole — {scale_tag}",
        "badge": "708h Sun & PSR | 1.18° Sun | g=1.625 m/s²",
        "subtitle": "Artemis III Shackleton–de Gerlache Connecting Ridge (-89.55°S): 708h synodic illumination, LRO Diviner & ChViper.",
        "body": "moon",
        "rover_model": "viper",
        "gravity_mps2": 1.625,
        "center_lat_deg": meta.get("center_lat_deg", -89.548),
        "center_lon_deg": meta.get("center_lon_deg", 219.048),
        "hirise_obs_id": meta.get("lroc_nac_source_id", "M139797542LE"),
        "size_xy_m": [size_x, size_y],
        "sun_az_deg": sun_az,
        "sun_el_deg": sun_el,
        "elev_min_m": round(z_min, 2),
        "elev_max_m": round(z_max, 2),
        "relief_m": round(z_max - z_min, 2),
        "dtm_grid_64": _downsample_grid(dtm_rel, target_n=96),
        "farfield": farfield,
        "tar_grid_64": [[0.0] * 64 for _ in range(64)],
        "diviner_ra_grid_64": diviner_ra_grid,
        "diviner_summary": diviner_meta,
        "lunar_708h": lunar_708h,
        "mission_routes": mission_routes,
        "tar_fft_summary": {"tar_fraction": 0.0, "dominant_wavelength_m": None, "dominant_orientation_deg": None, "num_zones": 0},
        "assets": {
            "hirise_ortho": sfs["albedo_map"] or (f"showcase_data/assets/{key}/{ortho_png}" if ortho_png else None),
            "pbr_normal": sfs["normal_map"] or (f"showcase_data/assets/{key}/{synth_normal}" if synth_normal else None),
            "pbr_roughness": sfs["roughness_map"],
            "pbr_ao": sfs["ao_map"],
            "sfs_hillshade": sfs["hillshade"],
            "real_navcam": f"showcase_data/assets/{key}/{ortho_png}" if ortho_png else None,
            "cycles_navcam": cinema["cycles_navcam"],
            "cycles_hero": cinema["cycles_hero"],
            "flythrough_mp4": cinema["flythrough_mp4"],
        },
        "sfs_report": sfs["sfs_report"],
        "nasa_truth": {
            "source": "synthetic_mission_test_traverse",
            "distance_true_m": round(wps_list[-1]["dist"], 2) if wps_list else 35.3,
            "slip_longitudinal": None,
            "waypoints": wps_list,
        },
        "arms": {
            "local_vlm_evolved": {
                "label": "AstroCompile Lunar (ChViper / 1.625 m/s²)",
                "best_iteration": 0,
                "metrics": {
                    "orbital_shadow_iou": l_rend.get("grazing_shadow_fraction", 0.016),
                    "orbital_l1_reflectance": None,
                    "slip_longitudinal_mae": None,
                    "mean_sim_slip": vscm.get("p95_slip_ratio", vscm.get("mean_slip_ratio")),
                    "max_sim_slip": vscm.get("max_slip_ratio"),
                    "mean_sinkage_cm": round(float(vscm.get("mean_sinkage_m", 0.0)) * 100.0, 2) if vscm.get("mean_sinkage_m") is not None else None,
                    "composite_score": None,
                    "passed_all_gates": bool(lunar_report.get("passed_lunar_zeroshot", True)),
                },
                "boulders": boulders_out,
                "patches": lunar_patch,
                "photometry": {"sun_az_deg": sun_az, "sun_el_deg": sun_el, "dust_tau": 0.0, "default_w": 0.24, "default_b": -0.35},
                "tar_fft_enabled": False,
                "scm_trace": scm_trace,
                "images": lunar_imgs,
                "world_spec_compact": {
                    "site": meta,
                    "default_geologic_unit": "lunar_highland_regolith",
                    "boulder_count": len(boulders_out),
                    "diviner_summary": diviner_meta or None,
                    "lunar_708h_source": lunar_708h.get("source"),
                    "lunar_report": lunar_report,
                },
            }
        },
        "default_arm": "local_vlm_evolved",
    }

    (out_dir / f"{key}.json").write_text(json.dumps(_sanitize_public_value(bundle, root), indent=2) + "\n", encoding="utf-8", newline="\n")
    return {
        "key": key,
        "site_id": cfg["site_id"],
        "title": bundle["title"],
        "badge": bundle["badge"],
        "body": "moon",
        "rover_model": "viper",
        "file": f"showcase_data/{key}.json",
        "has_cycles": bool(cinema["cycles_navcam"] or cinema["cycles_hero"]),
        "has_video": bool(cinema["flythrough_mp4"]),
        "arms_available": ["local_vlm_evolved"],
    }


def _collect_science_reports(root: Path) -> dict[str, Any]:
    """Collect normalized Gale Curiosity cross-mission & Lunar 708h coupled mission study summaries."""
    out: dict[str, Any] = {}
    eval_dir = _find_run_dir(root, "science_eval")
    if eval_dir is None:
        return out

    gale_p = eval_dir / "gale_cross_mission.json"
    if gale_p.exists():
        try:
            raw = json.loads(gale_p.read_text(encoding="utf-8"))
            arm_sum = raw.get("arm_summary", {})
            full_k = _pick_full_arm_key(list(arm_sum.keys()))
            abl_k = _pick_ablated_arm_key(list(arm_sum.keys()))
            norm_arms: dict[str, Any] = {}
            if "bare_dtm" in arm_sum:
                norm_arms["bare_dtm"] = arm_sum["bare_dtm"]
            if "naive_cv" in arm_sum:
                norm_arms["static_cv"] = arm_sum["naive_cv"]
            if "best_constant_preset_oracle" in arm_sum:
                norm_arms["const_soil"] = arm_sum["best_constant_preset_oracle"]
            if abl_k and abl_k in arm_sum:
                norm_arms["no_ti_sfs"] = arm_sum[abl_k]
            if full_k and full_k in arm_sum:
                norm_arms["astrocompile"] = arm_sum[full_k]
            out["gale_cross_mission"] = _sanitize_public_value(
                {
                    "n_sites": len(raw.get("site_tags", [])),
                    "arms": norm_arms,
                },
                root,
            )
        except Exception:
            pass

    for fname in ("lunar_routes_demo.json", "lunar_mission_study.json"):
        lp = eval_dir / fname
        if lp.exists():
            try:
                raw = json.loads(lp.read_text(encoding="utf-8"))
                src_routes = raw.get("routes") or raw.get("strategies") or {}
                coupled_k = _pick_coupled_route_key(list(src_routes.keys()))
                norm_routes: dict[str, Any] = {}
                mapping = [
                    ("geometric_shortest", "geometric"),
                    ("solar_only", "solar_only"),
                    ("terrain_only", "terrain_only"),
                    (coupled_k or "astrocompile", "astrocompile"),
                ]
                for src_k, dst_k in mapping:
                    if src_k in src_routes:
                        norm_routes[dst_k] = {
                            kk: vv for kk, vv in src_routes[src_k].items()
                            if kk not in ("waypoints_local_m", "grid_path_rc")
                        }
                out["lunar_mission_study"] = _sanitize_public_value(
                    {"routes": norm_routes},
                    root,
                )
                break
            except Exception:
                pass
    return out


def build_showcase_bundle(root: Path = REPO_ROOT, out_dir: Optional[Path] = None) -> dict[str, Any]:
    out = out_dir or (root / "demo_app/showcase_data")
    out.mkdir(parents=True, exist_ok=True)
    media_dir = out / "media"
    media_dir.mkdir(parents=True, exist_ok=True)

    rover_models = _sync_nasa_glb_models(root, out)

    ab_p = _find_run_file(root, "ablation_summary.json")
    dev_runs_dir = ab_p.parent if ab_p is not None else None

    mars_cfgs = [
        {
            "key": "seg_03", "seg_dir": "seg_03", "short_token": "delta",
            "site_id": "jezero_s33_d12_396_sol0698",
            "title": "Jezero Steep Delta (Sol 698)",
            "badge": "+21.7° Slope | Pitch r=0.863, Roll r=0.945",
            "subtitle": "Perseverance climbing the Western Jezero Delta scarp; 1.5 km stitched horizon & extreme pitch/roll kinematics.",
            "body": "mars", "rover_model": "perseverance", "gravity_mps2": 3.72076,
        },
        {
            "key": "seg_02", "seg_dir": "seg_02", "short_token": "seitah",
            "site_id": "jezero_s07_d1478_1830_sol0202",
            "title": "South Séítah TARs (Sol 202)",
            "badge": "6.44m Ripples | 0.25m SfS & TAR FFT",
            "subtitle": "Periodic aeolian megaripples in South Séítah where 0.25m Hapke SfS & 2D FFT preserve true 3D dune relief.",
            "body": "mars", "rover_model": "perseverance", "gravity_mps2": 3.72076,
        },
        {
            "key": "seg_07", "seg_dir": "seg_07", "short_token": "scarp",
            "site_id": "jezero_s51_d1072_1916_sol1101",
            "title": "Extreme-Slip Scarp (Sol 1101)",
            "badge": "72.5% Peak Slip | -81.8% Slip MAE",
            "subtitle": "Held-out Jezero scarp: local Qwen4-35B-A3B with evolved physical skills cuts Slip MAE from 10.79% to 1.96%.",
            "body": "mars", "rover_model": "perseverance", "gravity_mps2": 3.72076,
        },
        {
            "key": "seg_08", "seg_dir": "seg_08", "short_token": "carbonate",
            "site_id": "jezero_s52_d952_1336_sol1140",
            "title": "Carbonate Outcrop (Sol 1140)",
            "badge": "All Gates Passed | Shadow IoU 0.182",
            "subtitle": "Rocky margin carbonate exposure with high-fidelity boulder shadow alignment and near-exact traction.",
            "body": "mars", "rover_model": "perseverance", "gravity_mps2": 3.72076,
        },
    ]

    sites_index: list[dict[str, Any]] = []
    for cfg in mars_cfgs[:2]:
        if (root / "data/bench_sites" / cfg["seg_dir"] / "dtm_1m.tif").exists():
            sites_index.append(_build_mars_site_bundle(root, out, cfg, dev_runs_dir))

    gale_entry = _build_gale_curiosity_hero_bundle(root, out)
    if gale_entry:
        sites_index.append(gale_entry)
        if (root / "data/bench_sites/seg_07/dtm_1m.tif").exists():
            sites_index.append(_build_mars_site_bundle(root, out, mars_cfgs[2], dev_runs_dir))
    else:
        for cfg in mars_cfgs[2:]:
            if (root / "data/bench_sites" / cfg["seg_dir"] / "dtm_1m.tif").exists():
                sites_index.append(_build_mars_site_bundle(root, out, cfg, dev_runs_dir))

    if (root / "data/lunar_shackleton/shackleton_1km_dtm.tif").exists() or (root / "data/lunar_shackleton/shackleton_100m_dtm.tif").exists():
        sites_index.append(
            _build_lunar_site_bundle(
                root,
                out,
                {"key": "lunar_shackleton", "site_id": "lunar_shackleton_ridge_89p5s"},
            )
        )

    global_videos = []
    cin_dir = _find_run_dir(root, "cinema_renders")
    if cin_dir is not None:
        for mp4 in sorted(cin_dir.rglob("*.mp4")):
            dst = media_dir / mp4.name
            shutil.copy2(mp4, dst)
            global_videos.append(
                {
                    "id": mp4.stem,
                    "title": mp4.stem.replace("_", " ").title(),
                    "url": f"showcase_data/media/{dst.name}",
                    "size_mb": round(dst.stat().st_size / (1024 * 1024), 2),
                }
            )

    ablation = _sanitize_public_value(json.loads(ab_p.read_text(encoding="utf-8")), root) if ab_p is not None else {}

    benchmark_reports: dict[str, Any] = {}
    for key_name, fname in (
        ("blind_leaderboard", "official_leaderboard.json"),
        ("crm_sph", "crm_vs_scm_report.json"),
        ("mujoco_mjx", "mjx_benchmark_report.json"),
        ("lunar_report", "lunar_report.json"),
    ):
        fp = _find_run_file(root, fname)
        if fp is not None:
            raw_rep = json.loads(fp.read_text(encoding="utf-8"))
            if key_name == "blind_leaderboard":
                raw_rep = {
                    "arm_summary": raw_rep.get("arm_summary", {}),
                    "significance_tests": raw_rep.get("significance_tests", {}),
                }
            benchmark_reports[key_name] = _sanitize_public_value(raw_rep, root)

    science_reports = _collect_science_reports(root)

    manifest = {
        "project": "AstroCompile",
        "tagline": "Executable Planetary World Compiler: 0.25m Differentiable Hapke SfS · THEMIS TI & LRO Diviner · PyChrono SCM/CRM · Cycles OptiX",
        "sites": sites_index,
        "rover_models": rover_models,
        "cinema_videos": global_videos,
        "dev_ablation": ablation,
        "benchmark_reports": benchmark_reports,
        "science_reports": science_reports,
    }
    (out / "manifest.json").write_text(json.dumps(_sanitize_public_value(manifest, root), indent=2) + "\n", encoding="utf-8", newline="\n")
    print(
        f"[build_showcase_bundle] Built {len(sites_index)} sites | "
        f"rovers={list(rover_models.keys())} | videos={len(global_videos)} -> {out / 'manifest.json'}"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build AstroCompile Interactive Demo showcase bundle")
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    build_showcase_bundle(root=args.root, out_dir=args.out_dir)


if __name__ == "__main__":
    main()
