#!/usr/bin/env python3
"""Build the 10-site NASA MSL Curiosity Gale Crater cross-mission benchmark.

Creates:
  - `data/gale_curiosity/sites/gale_01..gale_20/`
    (strictly orbital inputs: `dtm_1m.tif`, `ortho_25cm.tif`, `farfield_dtm_1500m.tif`,
     `themis_ti.tif`, `themis_ti.json`, `site_meta.json`)
  - `data/gale_curiosity/gt/`
    (separated ground truth: `gale_01_truth.json..gale_10_truth.json`,
     `gale_curiosity_segments.parquet`, real Curiosity Navcam/Mastcam CAHVOR frames)
  - `data/gale_curiosity/gale_curiosity_manifest.json`
"""

from __future__ import annotations

import argparse
from pathlib import Path

from astrocompile.data.gale_curiosity import build_gale_curiosity_benchmark


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build 10-site Gale Crater MSL Curiosity cross-mission benchmark."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="AstroCompile repository root.",
    )
    parser.add_argument("--tile-size-m", type=float, default=150.0)
    parser.add_argument("--farfield-size-m", type=float, default=1500.0)
    parser.add_argument("--skip-existing-tiles", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest = build_gale_curiosity_benchmark(
        repo_root=args.root,
        tile_size_m=args.tile_size_m,
        farfield_size_m=args.farfield_size_m,
        skip_existing_tiles=args.skip_existing_tiles,
    )
    print("=" * 78)
    print(
        f"Gale Crater MSL Curiosity Benchmark Complete ({manifest['wall_time_s']}s): "
        f"{manifest['n_sites']} disjoint sites | {manifest['navcam_mastcam_count']} Navcam/Mastcam CAHVOR frames"
    )
    print(
        f"  Slip mean range: {manifest['slip_mean_range'][0]*100:.1f}% .. {manifest['slip_mean_range'][1]*100:.1f}% "
        f"(hazards >=20%: {manifest['n_high_slip_hazards_ge20pct']}/{manifest['n_sites']})"
    )
    print(
        f"  THEMIS TI range: {manifest['themis_ti_range_tiu'][0]:.1f} .. {manifest['themis_ti_range_tiu'][1]:.1f} tiu"
    )
    print("=" * 78)
    for s in manifest["sites"]:
        print(
            f"  [{s['seg_tag']}] {s['region_name'][:36]:36s} | Sol {s['sol_range'][0]:4d} "
            f"| n={s['n_vo_steps']:2d} d={s['distance_true_m']:4.1f}m "
            f"| slip={s['slip_longitudinal']*100:5.1f}% (max {s['slip_step_max']*100:5.1f}%) "
            f"| TI={s['themis_ti_mean']:5.1f} | cam={s['navcam_instrument']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
