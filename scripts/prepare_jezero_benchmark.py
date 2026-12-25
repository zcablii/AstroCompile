#!/usr/bin/env python3
"""Prepare the 20-site Jezero-Twin-Bench Mars benchmark + CRISM + Navcam CAHVOR + Sealed Blind Split.

Executes live on L40 (zero root `/` writes, zero `pro` references, pure public-domain NASA/USGS/ASU data):
  1. Crops ALL 20 spatially disjoint 150m x 150m Jezero sites (`seg_01`..`seg_20`):
       - `data/bench_sites/seg_XX/dtm_1m.tif` (150x150 float32, 1.0m true-ground-meter Mars Eqc)
       - `data/bench_sites/seg_XX/ortho_25cm.tif` (600x600 uint8, 0.25m single-orbit HiRISE ortho)
       - `data/bench_sites/seg_XX/crism_summary.npz` & `crism_summary.json` (real pixel-level CRISM MTRDR)
       - `data/bench_sites/seg_XX/site_meta.json` (strictly ORBITAL-ONLY for blind_test seg_11..20!)
  2. Writes separated ground truth with HARD ZERO-LEAKAGE SEAL:
       - `data/bench_splits/train_evolve_gt/` (segments 1-10 parquet + per-segment truth JSON + real Navcam CAHVOR)
       - `data/bench_splits/blind_test_gt_sealed/` (`chmod 700` dir, `chmod 600` files, SHA-256 manifest, seg 11-20 ONLY!)
  3. Fetches real Mars 2020 Navcam RDR/EDR PNG + exact CAHVOR/CAHVORE + observed horizon skyline mask
     for >= 5 diverse `train_evolve` segments (including `jezero_s07_d1478_1830_sol0202` and steep delta
     `jezero_s33_d12_396_sol0698`!).
  4. Fetches 1 real zero-shot Lunar South Pole Shackleton Crater (`~89.5 deg S`, `SHACKRDGE02`) 100m x 100m
     LROC NAC DTM + Ortho + exact grazing-sun solar metadata into `data/lunar_shackleton/`.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import stat
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from astrocompile.paths import CACHE_DIR as CACHE_ROOT
if CACHE_ROOT.exists():
    os.environ.setdefault("TMPDIR", str(CACHE_ROOT / "tmp"))
    os.environ.setdefault("MPLCONFIGDIR", str(CACHE_ROOT / "tmp" / "mpl"))
    (CACHE_ROOT / "tmp" / "mpl").mkdir(parents=True, exist_ok=True)

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from astrocompile.data.crism_sampler import (
    CRISM_PRIORITY_ORDER,
    ensure_crism_core_bands_cached,
    sample_crism_for_site,
    save_crism_site_sample,
)
from astrocompile.data.hirise_crism import (
    JEZERO_HIRISE_ORTHO_CATALOG,
    crop_jezero_hirise_pilot_tile,
)
from astrocompile.data.lunar_lroc import fetch_lunar_shackleton_pilot_tile
from astrocompile.data.navcam_pds import _load_places_lookup, fetch_navcam_for_segment
from astrocompile.schemas import DriveSegmentTruth, SiteSpec


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _candidate_orthos_for_point(lat_deg: float, lon_deg: float, preferred: str | None) -> list[str]:
    out: list[str] = []
    if preferred and preferred in JEZERO_HIRISE_ORTHO_CATALOG:
        out.append(preferred)
    for k, e in JEZERO_HIRISE_ORTHO_CATALOG.items():
        if k in out:
            continue
        if e["lat_min"] - 0.005 <= lat_deg <= e["lat_max"] + 0.005 and e["lon_min"] - 0.005 <= lon_deg <= e["lon_max"] + 0.005:
            out.append(k)
    return out


def _row_to_truth_dict(row: pd.Series) -> dict[str, Any]:
    truth = DriveSegmentTruth(
        segment_id=str(row["segment_id"]),
        segment_index=int(row["segment_index"]),
        mission=str(row["mission"]),
        body=str(row["body"]),
        sol_start=int(row["sol_start"]),
        sol_end=int(row["sol_end"]),
        rmc_start=str(row["rmc_start"]),
        rmc_end=str(row["rmc_end"]),
        waypoints_local_m=[tuple(x) for x in json.loads(row["waypoints_local_m_json"])],
        distance_odom_m=float(row["distance_odom_m"]),
        distance_true_m=float(row["distance_true_m"]),
        slip_longitudinal=float(row["slip_longitudinal"]),
        slip_lateral_m=float(row["slip_lateral_m"]),
        vo_converged=bool(row["vo_converged"]),
        pitch_deg_series=json.loads(row["pitch_deg_series_json"]),
        roll_deg_series=json.loads(row["roll_deg_series_json"]),
        yaw_deg_series=json.loads(row["yaw_deg_series_json"]),
        provenance_url=str(row["provenance_url"]),
        quality_tier=str(row["quality_tier"]),
    )
    d = truth.model_dump()
    d["data_split"] = str(row["data_split"])
    d["site"] = int(row["site"])
    d["center_lat_deg"] = float(row["center_lat_deg"])
    d["center_lon_deg"] = float(row["center_lon_deg"])
    d["elev_min_m"] = float(row["elev_min_m"])
    d["elev_max_m"] = float(row["elev_max_m"])
    d["elev_relief_m"] = float(row["elev_relief_m"])
    d["n_vo_steps"] = int(row["n_vo_steps"])
    d["slip_step_max"] = float(row["slip_step_max"])
    d["pitch_min_deg"] = float(row["pitch_min_deg"])
    d["pitch_max_deg"] = float(row["pitch_max_deg"])
    d["roll_min_deg"] = float(row["roll_min_deg"])
    d["roll_max_deg"] = float(row["roll_max_deg"])
    d["step_slips"] = json.loads(row["step_slips_json"])
    return d


def parse_args() -> argparse.Namespace:
    data_root = REPO_ROOT / "data"
    p = argparse.ArgumentParser(
        description="Build full 20-site Jezero-Twin-Bench + CRISM + Navcam CAHVOR + Sealed Blind Split + Lunar Shackleton."
    )
    p.add_argument(
        "--segments-parquet",
        type=Path,
        default=data_root / "jezero_segments_20.parquet",
        help="Input verified 20-segment Mars 2020 PLACES parquet.",
    )
    p.add_argument(
        "--data-root",
        type=Path,
        default=data_root,
        help="Root data directory under astrocompile/data.",
    )
    p.add_argument("--tile-size-m", type=float, default=150.0, help="Square Jezero site crop side [m] (default 150m).")
    p.add_argument("--lunar-tile-size-m", type=float, default=100.0, help="Lunar Shackleton crop side [m].")
    p.add_argument("--skip-existing-tiles", action="store_true", help="Reuse already cropped valid site GeoTIFFs.")
    p.add_argument("--skip-lunar", action="store_true", help="Skip Lunar Shackleton crop.")
    p.add_argument("--skip-navcam", action="store_true", help="Skip Mars 2020 Navcam CAHVOR download.")
    return p.parse_args()


def main() -> int:
    t0 = time.time()
    args = parse_args()
    data_root: Path = args.data_root
    raw_dir = data_root / "raw"
    hirise_raw = raw_dir / "hirise_jezero_trn"
    crism_raw = raw_dir / "crism_mtrdr"
    places_m20_dir = raw_dir / "pds_places_m20"

    bench_sites_dir = data_root / "bench_sites"
    train_gt_dir = data_root / "bench_splits" / "train_evolve_gt"
    blind_sealed_dir = data_root / "bench_splits" / "blind_test_gt_sealed"
    navcam_dir = train_gt_dir / "navcam"
    lunar_dir = data_root / "lunar_shackleton"

    bench_sites_dir.mkdir(parents=True, exist_ok=True)
    train_gt_dir.mkdir(parents=True, exist_ok=True)
    # If sealed dir exists from a previous run with chmod 700, owner still has rwx; ensure writable before resealing
    blind_sealed_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(blind_sealed_dir, 0o700)
    for existing in blind_sealed_dir.glob("*"):
        if existing.is_file():
            os.chmod(existing, 0o600)

    df = pd.read_parquet(args.segments_parquet).sort_values("segment_index").reset_index(drop=True)
    if len(df) != 20:
        raise RuntimeError(f"Expected 20 segments in {args.segments_parquet}, found {len(df)}")

    # 1. Pre-load real CRISM MTRDR 6-band Range-Read caches once (~27 MB download, ~12 MB compressed cache!)
    print("[Bench 20] 1/5 Caching real NASA PDS CRISM MTRDR 6-band summary cubes (Range-Read)...")
    loaded_crism: dict[str, Any] = {}
    lat_corridor = (float(df["center_lat_deg"].min()) - 0.02, float(df["center_lat_deg"].max()) + 0.02)
    for oid in ("FRT00005C5E", "HRL000040FF"):
        t_c = time.time()
        proj, bands = ensure_crism_core_bands_cached(oid, crism_raw, lat_window_deg=lat_corridor)
        loaded_crism[oid] = (proj, bands)
        print(f"  -> {oid} ({proj.product_id}): {proj.lines}x{proj.samples} @ {proj.map_scale_m:.0f}m/px corridor-cached in {time.time()-t_c:.1f}s", flush=True)

    # 2. Crop ALL 20 spatially disjoint 150m x 150m Jezero sites + aligned CRISM grids + orbital-safe metadata
    print(f"\n[Bench 20] 2/5 Cropping 20 x {args.tile_size_m:.0f}m Jezero HiRISE DTM/Ortho + CRISM grids...")
    site_summaries: list[dict[str, Any]] = []
    train_truths: list[dict[str, Any]] = []
    blind_truths: list[dict[str, Any]] = []

    from concurrent.futures import ThreadPoolExecutor

    from astrocompile.data.hirise_crism import (
        HiRISECropResult,
        JEZERO_HIRISE_DTM_MOSAIC_URL,
        fetch_hirise_pds_solar_metadata,
        select_hirise_ortho_for_point,
    )
    import numpy as _np
    import rasterio as _rio

    def _load_existing_crop(sdir: Path, lat_l: float, lon_l: float, sx: float) -> Any:
        dt = sdir / "dtm_1m.tif"
        ot = sdir / "ortho_25cm.tif"
        if not (dt.exists() and ot.exists() and dt.stat().st_size > 1000 and ot.stat().st_size > 1000):
            return None
        with _rio.open(dt) as ds, _rio.open(ot) as os_:
            dtm_arr = ds.read(1)
            ort_arr = os_.read(1)
            if not _np.isfinite(dtm_arr).all() or (dtm_arr <= -9000.0).any():
                return None
            if int((ort_arr == 0).sum()) > 0.02 * ort_arr.size:
                return None
            tags_d = ds.tags()
            tags_o = os_.tags()
            obs_id = tags_o.get("HIRISE_OBS_ID") or "ESP_045994_1985"
            obs_key = obs_id if obs_id in JEZERO_HIRISE_ORTHO_CATALOG else select_hirise_ortho_for_point(lat_l, lon_l)
            solar = fetch_hirise_pds_solar_metadata(obs_key, cache_dir=hirise_raw)
            gy, gx = _np.gradient(dtm_arr.astype(_np.float64), 1.0, 1.0)
            slp = _np.degrees(_np.arctan(_np.hypot(gx, gy)))
            p5, p50, p95 = _np.percentile(ort_arr, [5, 50, 95])
            return HiRISECropResult(
                dtm_path=str(dt),
                ortho_path=str(ot),
                dtm_source_url=tags_d.get("ASTROCOMPILE_SOURCE_URL", JEZERO_HIRISE_DTM_MOSAIC_URL),
                ortho_source_url=tags_o.get("ASTROCOMPILE_SOURCE_URL", JEZERO_HIRISE_ORTHO_CATALOG[obs_key]["ortho_url"]),
                ortho_obs_id=solar.obs_id,
                solar=solar,
                center_lat_deg=round(lat_l, 6),
                center_lon_deg=round(lon_l, 6),
                size_xy_m=(sx, sx),
                dtm_shape=(int(dtm_arr.shape[0]), int(dtm_arr.shape[1])),
                ortho_shape=(int(ort_arr.shape[0]), int(ort_arr.shape[1])),
                dtm_resolution_m=1.0,
                ortho_resolution_m=0.25,
                crs_proj4=ds.crs.to_proj4() if ds.crs else "",
                bounds_local_eqc_m=(round(ds.bounds.left, 3), round(ds.bounds.bottom, 3), round(ds.bounds.right, 3), round(ds.bounds.top, 3)),
                dtm_stats={
                    "min_m": round(float(dtm_arr.min()), 4), "max_m": round(float(dtm_arr.max()), 4),
                    "mean_m": round(float(dtm_arr.mean()), 4), "std_m": round(float(dtm_arr.std()), 4),
                    "relief_m": round(float(dtm_arr.max() - dtm_arr.min()), 4),
                    "slope_mean_deg": round(float(slp.mean()), 3), "slope_p95_deg": round(float(_np.percentile(slp, 95)), 3),
                    "slope_max_deg": round(float(slp.max()), 3), "nodata_pixels": 0,
                },
                ortho_stats={
                    "min_dn": float(ort_arr.min()), "max_dn": float(ort_arr.max()),
                    "mean_dn": round(float(ort_arr.mean()), 3), "std_dn": round(float(ort_arr.std()), 3),
                    "p05_dn": round(float(p5), 2), "p50_dn": round(float(p50), 2), "p95_dn": round(float(p95), 2),
                    "nodata_pixels": int((ort_arr == 0).sum()),
                },
                dtm_sha256=_sha256_file(dt),
                ortho_sha256=_sha256_file(ot),
            )

    def _crop_one_row(row_dict: dict[str, Any]) -> tuple[int, Any]:
        idx_l = int(row_dict["segment_index"])
        lat_l = float(row_dict["center_lat_deg"])
        lon_l = float(row_dict["center_lon_deg"])
        seg_tag_l = f"seg_{idx_l:02d}"
        sdir = bench_sites_dir / seg_tag_l
        sdir.mkdir(parents=True, exist_ok=True)
        if args.skip_existing_tiles:
            cached = _load_existing_crop(sdir, lat_l, lon_l, args.tile_size_m)
            if cached is not None:
                return idx_l, cached
        try:
            pref_l = select_hirise_ortho_for_point(lat_l, lon_l)
        except ValueError:
            pref_l = str(row_dict["hirise_ortho_key"]) or None
        cands_l = _candidate_orthos_for_point(lat_l, lon_l, pref_l)
        last_e = None
        for obs_key in cands_l:
            try:
                res = crop_jezero_hirise_pilot_tile(
                    center_lat_deg=lat_l,
                    center_lon_deg=lon_l,
                    out_dtm_path=sdir / "dtm_1m.tif",
                    out_ortho_path=sdir / "ortho_25cm.tif",
                    size_xy_m=(args.tile_size_m, args.tile_size_m),
                    dtm_resolution_m=1.0,
                    ortho_resolution_m=0.25,
                    ortho_obs_key=obs_key,
                    raw_cache_dir=hirise_raw,
                )
                return idx_l, res
            except Exception as exc:
                last_e = exc
        raise RuntimeError(f"Failed HiRISE crop for {seg_tag_l}: {last_e}") from last_e

    row_dicts = [r.to_dict() for _, r in df.iterrows()]
    crop_by_idx: dict[int, Any] = {}
    with ThreadPoolExecutor(max_workers=2) as ex:
        for idx_done, res_done in ex.map(_crop_one_row, row_dicts):
            crop_by_idx[idx_done] = res_done
            print(f"  [HiRISE cropped] seg_{idx_done:02d} ({res_done.ortho_obs_id}) relief={res_done.dtm_stats['relief_m']:.2f}m std={res_done.ortho_stats['std_dn']:.1f}", flush=True)

    for _, row in df.iterrows():
        idx = int(row["segment_index"])
        split = str(row["data_split"])
        seg_id = str(row["segment_id"])
        lat = float(row["center_lat_deg"])
        lon = float(row["center_lon_deg"])
        is_blind = split == "blind_test" or (11 <= idx <= 20)

        seg_tag = f"seg_{idx:02d}"
        site_dir = bench_sites_dir / seg_tag
        site_dir.mkdir(parents=True, exist_ok=True)
        dtm_out = site_dir / "dtm_1m.tif"
        ort_out = site_dir / "ortho_25cm.tif"
        meta_out = site_dir / "site_meta.json"
        crop_res = crop_by_idx[idx]

        # Sample real CRISM MTRDR summary parameters aligned 1:1 to DTM (150x150)
        crism_sample = sample_crism_for_site(
            site_id=f"mars_tile_{idx:03d}" if is_blind else seg_id,
            center_lat_deg=lat,
            center_lon_deg=lon,
            size_xy_m=(args.tile_size_m, args.tile_size_m),
            grid_shape=crop_res.dtm_shape,
            cache_dir=crism_raw,
            priority_obs=("FRT00005C5E", "HRL000040FF"),
            loaded_cubes=loaded_crism,
        )
        crism_npz, crism_json = save_crism_site_sample(crism_sample, site_dir)

        # Build SiteSpec: strictly anonymized & stripped of sol/ground-truth on blind_test!
        public_site_id = f"mars_tile_{idx:03d}" if is_blind else seg_id
        site_spec = SiteSpec(
            site_id=public_site_id,
            body="mars",
            gravity_mps2=3.72076,
            center_lat_deg=crop_res.center_lat_deg,
            center_lon_deg=crop_res.center_lon_deg,
            size_xy_m=crop_res.size_xy_m,
            dtm_resolution_m=crop_res.dtm_resolution_m,
            ortho_resolution_m=crop_res.ortho_resolution_m,
            hirise_sun_azimuth_deg=crop_res.solar.hirise_sun_azimuth_deg,
            hirise_sun_elevation_deg=crop_res.solar.hirise_sun_elevation_deg,
            hirise_incidence_deg=crop_res.solar.incidence_angle_deg,
            dust_optical_depth_tau=0.45,
            pds_sol_range=None if is_blind else (int(row["sol_start"]), int(row["sol_end"])),
            segment_index=idx,
            data_split="blind_test" if is_blind else "train_evolve",
        )

        # Strictly ORBITAL-ONLY site_meta.json (ZERO slip/attitude/waypoints/Navcam in bench_sites!)
        site_meta: dict[str, Any] = {
            "seg_tag": seg_tag,
            "segment_index": idx,
            "site_id": public_site_id,
            "data_split": site_spec.data_split,
            "body": "mars",
            "gravity_mps2": 3.72076,
            "center_lat_deg": crop_res.center_lat_deg,
            "center_lon_deg": crop_res.center_lon_deg,
            "size_xy_m": list(crop_res.size_xy_m),
            "dtm_resolution_m": crop_res.dtm_resolution_m,
            "ortho_resolution_m": crop_res.ortho_resolution_m,
            "hirise_obs_id": crop_res.ortho_obs_id,
            "hirise_sun_azimuth_deg": crop_res.solar.hirise_sun_azimuth_deg,
            "hirise_sun_elevation_deg": crop_res.solar.hirise_sun_elevation_deg,
            "hirise_incidence_deg": crop_res.solar.incidence_angle_deg,
            "shadow_azimuth_deg": crop_res.solar.shadow_azimuth_deg,
            "emission_angle_deg": crop_res.solar.emission_angle_deg,
            "phase_angle_deg": crop_res.solar.phase_angle_deg,
            "solar_longitude_ls_deg": crop_res.solar.solar_longitude_ls_deg,
            "local_time_mars_hr": crop_res.solar.local_time_mars_hr,
            "dtm_path": str(dtm_out),
            "ortho_path": str(ort_out),
            "crism_npz_path": str(crism_npz),
            "crism_json_path": str(crism_json),
            "dtm_source_url": crop_res.dtm_source_url,
            "ortho_source_url": crop_res.ortho_source_url,
            "pds_lbl_url": crop_res.solar.pds_lbl_url,
            "crs_proj4": crop_res.crs_proj4,
            "bounds_local_eqc_m": list(crop_res.bounds_local_eqc_m),
            "dtm_shape": list(crop_res.dtm_shape),
            "ortho_shape": list(crop_res.ortho_shape),
            "dtm_stats": crop_res.dtm_stats,
            "ortho_stats": crop_res.ortho_stats,
            "dtm_sha256": crop_res.dtm_sha256,
            "ortho_sha256": crop_res.ortho_sha256,
            "crism_product_id": crism_sample.crism_product_id,
            "crism_obs_id": crism_sample.obs_id,
            "crism_coverage_frac": crism_sample.coverage_frac,
            "crism_summary_means": {
                k: v["mean"] for k, v in crism_sample.band_stats.items() if "mean" in v
            },
            "site_spec": site_spec.model_dump(),
        }
        meta_out.write_text(json.dumps(site_meta, indent=2) + "\n", encoding="utf-8")

        truth_dict = _row_to_truth_dict(row)
        truth_dict["seg_tag"] = seg_tag
        if is_blind:
            blind_truths.append(truth_dict)
        else:
            train_truths.append(truth_dict)

        site_summaries.append(
            {
                "seg_tag": seg_tag,
                "segment_index": idx,
                "site_id": public_site_id,
                "data_split": site_spec.data_split,
                "hirise_obs_id": crop_res.ortho_obs_id,
                "dtm_relief_m": crop_res.dtm_stats["relief_m"],
                "dtm_slope_mean_deg": crop_res.dtm_stats["slope_mean_deg"],
                "ortho_std_dn": crop_res.ortho_stats["std_dn"],
                "sun_az_deg": crop_res.solar.hirise_sun_azimuth_deg,
                "sun_el_deg": crop_res.solar.hirise_sun_elevation_deg,
                "crism_obs_id": crism_sample.obs_id,
                "crism_product_id": crism_sample.crism_product_id,
                "crism_coverage_frac": crism_sample.coverage_frac,
                "site_dir": str(site_dir),
            }
        )
        print(
            f"  [{seg_tag}/{split:12s}] {crop_res.ortho_obs_id} | relief={crop_res.dtm_stats['relief_m']:5.2f}m "
            f"slope={crop_res.dtm_stats['slope_mean_deg']:4.1f}d std={crop_res.ortho_stats['std_dn']:4.1f} | "
            f"CRISM={str(crism_sample.obs_id):11s} cov={crism_sample.coverage_frac*100:5.1f}%"
        )

    # 3. Write separated ground truth & HARD SEAL blind_test_gt_sealed/ with chmod 700 / 600 + SHA-256 manifest
    print("\n[Bench 20] 3/5 Writing train_evolve_gt/ and sealing blind_test_gt_sealed/ (chmod 700)...")
    df_train = df[df["data_split"] == "train_evolve"].copy()
    df_blind = df[df["data_split"] == "blind_test"].copy()
    assert len(df_train) == 10 and len(df_blind) == 10

    df_train.to_parquet(train_gt_dir / "train_evolve_segments.parquet", engine="pyarrow", index=False)
    for td in train_truths:
        (train_gt_dir / f"{td['seg_tag']}_truth.json").write_text(
            json.dumps(td, indent=2) + "\n", encoding="utf-8"
        )

    sealed_files: list[Path] = []
    blind_pq = blind_sealed_dir / "blind_test_segments.parquet"
    df_blind.to_parquet(blind_pq, engine="pyarrow", index=False)
    sealed_files.append(blind_pq)
    for bd in blind_truths:
        p = blind_sealed_dir / f"{bd['seg_tag']}_truth.json"
        p.write_text(json.dumps(bd, indent=2) + "\n", encoding="utf-8")
        sealed_files.append(p)

    seal_manifest = {
        "sealed_utc": datetime.now(timezone.utc).isoformat(),
        "policy": "STRICT ZERO-LEAKAGE BLIND TEST GROUND TRUTH (segments 11-20). SEALED UNTIL OFFICIAL EVALUATION.",
        "segment_indices": [int(x) for x in df_blind["segment_index"].tolist()],
        "files": {
            p.name: {"bytes": p.stat().st_size, "sha256": _sha256_file(p)}
            for p in sorted(sealed_files)
        },
    }
    seal_manifest_path = blind_sealed_dir / "manifest_sha256.json"
    seal_manifest_path.write_text(json.dumps(seal_manifest, indent=2) + "\n", encoding="utf-8")
    sealed_files.append(seal_manifest_path)

    for p in sealed_files:
        os.chmod(p, 0o600)
    os.chmod(blind_sealed_dir, 0o700)
    dir_mode = oct(stat.S_IMODE(blind_sealed_dir.stat().st_mode))
    print(f"  -> Sealed {len(sealed_files)} files in {blind_sealed_dir} (mode={dir_mode})")

    # 4. Fetch real Mars 2020 Navcam RDR/EDR + CAHVOR + observed horizon skyline for train_evolve segments
    navcam_records: list[dict[str, Any]] = []
    if not args.skip_navcam:
        print("\n[Bench 20] 4/5 Fetching real Mars 2020 Navcam + CAHVOR + horizon skylines (train_evolve ONLY)...")
        places_lookup = _load_places_lookup(places_m20_dir)
        for td in train_truths:
            seg_tag = td["seg_tag"]
            out_nav = navcam_dir / seg_tag
            rec = fetch_navcam_for_segment(
                segment_record=td,
                out_dir=out_nav,
                places_dir=places_m20_dir,
                places_lookup=places_lookup,
            )
            if rec is not None:
                navcam_records.append(dataclasses.asdict(rec))
                print(
                    f"  -> [{seg_tag}] {rec.image_id} ({rec.image_width_px}x{rec.image_height_px}) "
                    f"sol={rec.sol} S{rec.site}_D{rec.drive} mastEl={rec.mast_el_deg:+.1f}d "
                    f"sky={rec.sky_fraction*100:.1f}% h_row={rec.horizon_row_mean_px:.1f}px "
                    f"conf={rec.horizon_confidence:.2f}"
                )
            else:
                print(f"  -> [{seg_tag}] No full-frame horizon Navcam in sol window (skipped honestly)")

        # Verify mandatory Navcam CAHVOR calibration targets
        nav_seg_ids = {r["segment_id"] for r in navcam_records}
        for req_id in ("jezero_s07_d1478_1830_sol0202", "jezero_s33_d12_396_sol0698"):
            if req_id not in nav_seg_ids:
                raise RuntimeError(f"Mandatory train_evolve Navcam missing for {req_id}!")
        if len(navcam_records) < 5:
            raise RuntimeError(f"Expected >=5 real train_evolve Navcam records, got {len(navcam_records)}")

        (train_gt_dir / "navcam_index.json").write_text(
            json.dumps(navcam_records, indent=2) + "\n", encoding="utf-8"
        )

    # 5. Fetch real zero-shot Lunar South Pole Shackleton Crater LROC NAC tile
    lunar_summary: dict[str, Any] | None = None
    if not args.skip_lunar:
        print("\n[Bench 20] 5/5 Fetching real Lunar South Pole Shackleton Crater LROC NAC 100m tile...")
        lres = fetch_lunar_shackleton_pilot_tile(
            out_dir=lunar_dir,
            size_xy_m=(args.lunar_tile_size_m, args.lunar_tile_size_m),
            dtm_resolution_m=1.0,
            ortho_resolution_m=0.5,
        )
        lunar_summary = dataclasses.asdict(lres)
        print(
            f"  -> {lres.site_id} ({lres.center_lat_deg:.4f}S, {lres.center_lon_deg:.4f}E): "
            f"DTM {lres.dtm_shape} relief={lres.dtm_stats['relief_m']:.2f}m slope_mean={lres.dtm_stats['slope_mean_deg']:.2f}d | "
            f"Ortho {lres.ortho_shape} std={lres.ortho_stats['std_dn']:.1f} | "
            f"sun_el={lres.solar_elevation_deg:.2f}d sun_az_grid={lres.solar_azimuth_grid_cw_up_deg:.2f}d"
        )

    # Save orbital-safe master manifest (ZERO blind_test ground truth values inside!)
    n_crism_covered = sum(1 for s in site_summaries if s["crism_coverage_frac"] > 0.0)
    manifest = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "wall_time_s": round(time.time() - t0, 2),
        "n_sites_total": len(site_summaries),
        "n_train_evolve": len(train_truths),
        "n_blind_test": len(blind_truths),
        "tile_size_m": args.tile_size_m,
        "crism_sites_covered": n_crism_covered,
        "crism_sites_uncovered": len(site_summaries) - n_crism_covered,
        "train_evolve_navcam_count": len(navcam_records),
        "train_evolve_navcam_segments": [r["segment_id"] for r in navcam_records],
        "blind_test_seal": {
            "path": str(blind_sealed_dir),
            "mode_octal": dir_mode,
            "sealed_file_count": len(sealed_files),
            "manifest_sha256_path": str(seal_manifest_path),
        },
        "sites": site_summaries,
        "lunar_shackleton": lunar_summary,
    }
    manifest_path = data_root / "bench_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"\n[Bench 20] DONE in {manifest['wall_time_s']}s -> {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
