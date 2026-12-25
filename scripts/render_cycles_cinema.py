#!/usr/bin/env python3
"""AstroCompile CLI: Cinema-Grade Blender 4.2 Cycles OPTIX Hero Stills & 30fps MP4s.

Renders film-grade 1920x1080 stills (Mars Jezero seg_03 delta, seg_02 South Seitah TAR dunes,
Gale Crater Curiosity Bagnold Dunes if available, and Artemis III Lunar South Pole Shackleton)
plus 2 real 10-second 30fps H.264 showcase MP4 flythrough videos on idle L40 GPU.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from astrocompile.sim.blender_cinema import CinemaRenderConfig, render_cinema_site
from astrocompile.sim.mitsuba_hapke import ensure_cache_env


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Render AstroCompile cinema stills and MP4 flythroughs.")
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "runs" / "v2" / "cinema_renders")
    p.add_argument("--still-spp", type=int, default=96)
    p.add_argument("--video-spp", type=int, default=32)
    p.add_argument("--skip-videos", action="store_true")
    p.add_argument("--only", nargs="+", default=None, help="Subset of targets: seg_03 seg_02 lunar gale")
    return p.parse_args()


def _load_boulders(spec_path: Path) -> list:
    if spec_path.exists():
        d = json.loads(spec_path.read_text(encoding="utf-8"))
        return d.get("boulder_catalog", {}).get("boulders", [])
    return []


def _load_jezero_waypoints(seg_tag: str) -> list[tuple[float, float]]:
    gt_path = REPO_ROOT / "data" / "bench_splits" / "train_evolve_gt" / f"{seg_tag}_truth.json"
    if gt_path.exists():
        gt = json.loads(gt_path.read_text(encoding="utf-8"))
        return [(float(p[0]), float(p[1])) for p in gt.get("waypoints_local_m", [])]
    return []


def _find_navcam_files(seg_tag: str) -> tuple[Path | None, Path | None]:
    ndir = REPO_ROOT / "data" / "bench_splits" / "train_evolve_gt" / "navcam" / seg_tag
    if not ndir.exists():
        ndir = REPO_ROOT / "data" / "bench_sites" / seg_tag
    cah = next(iter(sorted(ndir.glob("*cahvor*.json"))), None) if ndir.exists() else None
    img = next(iter(sorted(ndir.glob("*navcam*.png"))), None) if ndir.exists() else None
    if img is None:
        cand = REPO_ROOT / "demo_app" / "showcase_data" / "assets" / seg_tag / "real_navcam.png"
        if cand.exists():
            img = cand
    return cah, img


def main() -> int:
    ensure_cache_env()
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    targets = set(args.only) if args.only else {"seg_03", "seg_02", "lunar", "gale"}

    reports = []

    # 1. Mars Hero 1: Jezero Steep Delta (seg_03) + Perseverance + 10s 30fps MP4 Flythrough
    if "seg_03" in targets:
        sdir = REPO_ROOT / "data" / "bench_sites" / "seg_03"
        meta = json.loads((sdir / "site_meta.json").read_text(encoding="utf-8"))
        spec = REPO_ROOT / "runs" / "local_vlm_evolved" / "jezero_s33_d12_396_sol0698" / "best_world_spec.json"
        cah, real_nav = _find_navcam_files("seg_03")
        cfg = CinemaRenderConfig(
            body="mars",
            rover_name="perseverance",
            sun_az_deg=float(meta["hirise_sun_azimuth_deg"]),
            sun_el_deg=float(meta["hirise_sun_elevation_deg"]),
            still_spp=args.still_spp,
            video_spp=args.video_spp,
            gravel_count=12000,
        )
        print("[Cinema v2] Rendering Mars Jezero Steep Delta (seg_03) + Perseverance...")
        rep = render_cinema_site(
            dtm_path=sdir / "dtm_1m.tif",
            ortho_path=sdir / "ortho_25cm.tif",
            out_dir=args.out_dir,
            site_id="mars_jezero_seg03",
            config=cfg,
            sfs_dir=REPO_ROOT / "runs" / "v2" / "hapke_sfs" / "seg_03",
            farfield_dtm_path=sdir / "farfield_dtm_1500m.tif",
            boulders=_load_boulders(spec),
            waypoints_xy=_load_jezero_waypoints("seg_03"),
            cahvor_json_path=cah,
            real_navcam_png=real_nav,
            render_video=not args.skip_videos,
            video_filename="mars_jezero_cinema_flythrough.mp4",
        )
        reports.append(rep)
        print(f"  -> Done seg_03 in {rep['wall_time_s']}s: {rep['artifacts']}")

    # 2. Mars Hero 2: South Seitah 0.25m SfS TAR Megaripples (seg_02) + Perseverance
    if "seg_02" in targets:
        sdir = REPO_ROOT / "data" / "bench_sites" / "seg_02"
        meta = json.loads((sdir / "site_meta.json").read_text(encoding="utf-8"))
        spec = REPO_ROOT / "runs" / "local_vlm_evolved" / "jezero_s07_d1478_1830_sol0202" / "best_world_spec.json"
        cah, real_nav = _find_navcam_files("seg_02")
        cfg = CinemaRenderConfig(
            body="mars",
            rover_name="perseverance",
            sun_az_deg=float(meta["hirise_sun_azimuth_deg"]),
            sun_el_deg=float(meta["hirise_sun_elevation_deg"]),
            still_spp=args.still_spp,
            gravel_count=12000,
        )
        print("[Cinema v2] Rendering Mars South Seitah TAR Dunes (seg_02) + Perseverance...")
        rep = render_cinema_site(
            dtm_path=sdir / "dtm_1m.tif",
            ortho_path=sdir / "ortho_25cm.tif",
            out_dir=args.out_dir,
            site_id="mars_seitah_seg02",
            config=cfg,
            sfs_dir=REPO_ROOT / "runs" / "v2" / "hapke_sfs" / "seg_02",
            farfield_dtm_path=sdir / "farfield_dtm_1500m.tif",
            boulders=_load_boulders(spec),
            waypoints_xy=_load_jezero_waypoints("seg_02"),
            cahvor_json_path=cah,
            real_navcam_png=real_nav,
            render_video=False,
        )
        reports.append(rep)
        print(f"  -> Done seg_02 in {rep['wall_time_s']}s: {rep['artifacts']}")

    # 3. Lunar Hero: Artemis III Shackleton South Pole (-89.55 S, 1.18 deg sun) + VIPER + 10s 30fps MP4
    if "lunar" in targets:
        ldir = REPO_ROOT / "data" / "lunar_shackleton"
        dtm_l = ldir / "shackleton_100m_dtm.tif"
        ortho_l = ldir / "shackleton_100m_ortho.tif"
        ff_l = ldir / "shackleton_5km_farfield_dtm.tif"
        if not ff_l.exists():
            ff_l = ldir / "shackleton_1km_dtm.tif"
        meta = json.loads((ldir / "shackleton_100m_meta.json").read_text(encoding="utf-8"))
        wp_d = json.loads((ldir / "lunar_test_waypoints.json").read_text(encoding="utf-8"))
        wps_l = [(float(p[0]), float(p[1])) for p in wp_d.get("waypoints_local_m", [])]
        spec_l = REPO_ROOT / "runs" / "lunar_shackleton" / "lunar_world_spec.json"
        cfg = CinemaRenderConfig(
            body="moon",
            rover_name="viper",
            sun_az_deg=float(meta["hirise_sun_azimuth_deg"]),
            sun_el_deg=float(meta["hirise_sun_elevation_deg"]),
            still_spp=args.still_spp,
            video_spp=args.video_spp,
            gravel_count=9500,
            enable_volumetric_haze=False,
        )
        print("[Cinema v2] Rendering Artemis III Lunar South Pole Shackleton + VIPER...")
        rep = render_cinema_site(
            dtm_path=dtm_l,
            ortho_path=ortho_l,
            out_dir=args.out_dir,
            site_id="lunar_shackleton",
            config=cfg,
            sfs_dir=REPO_ROOT / "runs" / "v2" / "hapke_sfs" / "lunar_shackleton",
            farfield_dtm_path=ff_l if ff_l.exists() else None,
            boulders=_load_boulders(spec_l),
            waypoints_xy=wps_l,
            render_video=not args.skip_videos,
            video_filename="lunar_shackleton_cinema_flythrough.mp4",
        )
        reports.append(rep)
        print(f"  -> Done lunar in {rep['wall_time_s']}s: {rep['artifacts']}")

    # 4. Cross-Mission Hero: Gale Crater MSL Curiosity (if data/gale_curiosity/ is available)
    gale_root = REPO_ROOT / "data" / "gale_curiosity" / "sites"
    if "gale" in targets and gale_root.exists():
        gale_dirs = sorted([d for d in gale_root.iterdir() if d.is_dir() and (d / "dtm_1m.tif").exists()])
        if gale_dirs:
            # Prefer a Bagnold Dunes / high-slip sand trap site if tagged in metadata
            gdir = gale_dirs[0]
            for cand in gale_dirs:
                mp = cand / "site_meta.json"
                if mp.exists() and any(k in mp.read_text(encoding="utf-8").lower() for k in ("bagnold", "dune", "namib", "sand")):
                    gdir = cand
                    break
            gmeta = json.loads((gdir / "site_meta.json").read_text(encoding="utf-8"))
            gss = gmeta.get("site_spec", gmeta)
            gt_f = REPO_ROOT / "data" / "gale_curiosity" / "gt" / f"{gdir.name}_truth.json"
            gwps = []
            if gt_f.exists():
                gwps = [(float(p[0]), float(p[1])) for p in json.loads(gt_f.read_text(encoding="utf-8")).get("waypoints_local_m", [])]
            cfg = CinemaRenderConfig(
                body="mars",
                rover_name="curiosity",
                sun_az_deg=float(gss.get("hirise_sun_azimuth_deg", 265.0)),
                sun_el_deg=float(gss.get("hirise_sun_elevation_deg", 40.0)),
                still_spp=args.still_spp,
                gravel_count=11000,
            )
            # Also detect shadow-inverted boulders from Gale HiRISE ortho so Curiosity sits in authentic Gale boulder field!
            from astrocompile.sdk.shadow_inversion import detect_boulders_from_hirise_ortho
            from astrocompile.sim.chrono_scm import DTMGrid
            from astrocompile.sim.mitsuba_hapke import load_ortho_gray
            g_boulders = []
            try:
                g_dtm_grid = DTMGrid.from_geotiff(gdir / "dtm_1m.tif")
                g_ortho = load_ortho_gray(gdir / "ortho_25cm.tif")
                cat = detect_boulders_from_hirise_ortho(
                    ortho=g_ortho,
                    sun_az_deg=float(gss.get("hirise_sun_azimuth_deg", 300.88)),
                    sun_el_deg=float(gss.get("hirise_sun_elevation_deg", 32.54)),
                    site_id=gdir.name,
                    ortho_res_m=0.25,
                    dtm=g_dtm_grid.elevation_local_m,
                    dtm_res_m=float(g_dtm_grid.dx_m),
                    x_origin_m=-0.5 * g_dtm_grid.size_x_m,
                    y_origin_m=-0.5 * g_dtm_grid.size_y_m,
                    filter_ripples=True,
                )
                g_boulders = cat.boulders
            except Exception as exc:
                print(f"  [warn] Gale boulder inversion skipped ({exc})")
            print(f"[Cinema v2] Rendering Cross-Mission Gale Crater ({gdir.name}) + Curiosity ({len(g_boulders)} boulders)...")
            ff_g = gdir / "farfield_dtm_1500m.tif"
            rep = render_cinema_site(
                dtm_path=gdir / "dtm_1m.tif",
                ortho_path=gdir / "ortho_25cm.tif",
                out_dir=args.out_dir,
                site_id=f"mars_gale_{gdir.name}",
                config=cfg,
                sfs_dir=REPO_ROOT / "runs" / "v2" / "hapke_sfs" / gdir.name,
                farfield_dtm_path=ff_g if ff_g.exists() else None,
                boulders=g_boulders,
                waypoints_xy=gwps,
                render_video=False,
            )
            reports.append(rep)
            print(f"  -> Done Gale {gdir.name} in {rep['wall_time_s']}s: {rep['artifacts']}")

    # Aggregate ALL site *_cinema_report.json files under out_dir so incremental runs stay complete
    all_reports = []
    for rp in sorted(args.out_dir.glob("*_cinema_report.json")):
        all_reports.append(json.loads(rp.read_text(encoding="utf-8")))
    summary_p = args.out_dir / "cinema_summary.json"
    summary_p.write_text(json.dumps({"n_sites": len(all_reports), "renders": all_reports}, indent=2) + "\n", encoding="utf-8")
    print(f"[Cinema v2 SUMMARY] Saved {summary_p} ({len(all_reports)} sites aggregated)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
