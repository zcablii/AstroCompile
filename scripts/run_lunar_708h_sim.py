#!/usr/bin/env python3
"""AstroCompile CLI: 708-Hour Lunar South Pole Synodic Illumination & Thermal Ray-Tracing."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from astrocompile.sim.lunar_mission_sim import Lunar708hConfig, run_lunar_708h_synodic_sim
from astrocompile.sim.mitsuba_hapke import ensure_cache_env


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run 708-hour Artemis III Shackleton synodic solar & thermal sim.")
    p.add_argument("--lunar-dir", type=Path, default=REPO_ROOT / "data" / "lunar_shackleton")
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "runs" / "v2" / "lunar_708h")
    p.add_argument("--eval-grid-size", type=int, default=250)
    p.add_argument("--num-hours", type=int, default=708)
    return p.parse_args()


def _discover_first(root: Path, candidates: tuple[str, ...]) -> Path | None:
    for name in candidates:
        p = root / name
        if p.exists():
            return p
    return None


def main() -> int:
    ensure_cache_env()
    args = parse_args()
    ldir = args.lunar_dir

    inner_dtm = _discover_first(ldir, ("shackleton_1km_dtm.tif", "shackleton_1000m_dtm.tif", "shackleton_100m_dtm.tif"))
    if inner_dtm is None:
        raise FileNotFoundError(f"No Shackleton DTM found under {ldir}")

    ff_dtm = _discover_first(ldir, ("shackleton_5km_farfield_dtm.tif", "shackleton_farfield_5km_dtm.tif", "farfield_dtm_5000m.tif"))
    div_h = _discover_first(
        ldir,
        ("diviner_h_param_1km.tif", "diviner_h_param.tif", "diviner_h.tif", "shackleton_1km_diviner_h.tif", "diviner_h_1km.tif"),
    )

    meta_path = _discover_first(ldir, ("shackleton_1km_meta.json", "lunar_science_meta.json", "shackleton_100m_meta.json"))
    lat, lon, sub_lon = -89.548189, 219.048419, 8.89
    if meta_path is not None:
        m = json.loads(meta_path.read_text(encoding="utf-8"))
        ss = m.get("site_spec", m)
        lat = float(ss.get("center_lat_deg", lat))
        lon = float(ss.get("center_lon_deg", lon))
        sub_lon = float(ss.get("hirise_sun_azimuth_deg", sub_lon))

    cfg = Lunar708hConfig(
        center_lat_deg=lat,
        center_lon_deg=lon,
        start_sub_solar_lon_deg=sub_lon,
        eval_grid_size=args.eval_grid_size,
        num_hours=args.num_hours,
    )
    print(f"[Lunar 708h] inner={inner_dtm.name}, farfield={ff_dtm.name if ff_dtm else None}, diviner_h={div_h.name if div_h else None}")
    rep = run_lunar_708h_synodic_sim(
        inner_dtm_path=inner_dtm,
        out_dir=args.out_dir,
        farfield_dtm_path=ff_dtm,
        diviner_h_path=div_h,
        site_id="lunar_shackleton_1km",
        config=cfg,
    )
    print(
        f"[Lunar 708h DONE] passed={rep.passed_lunar_708h_gate} | PSR={rep.psr_area_fraction*100:.1f}% ({rep.psr_area_km2:.3f} km^2) | "
        f"illum mean={rep.mean_illumination_fraction*100:.1f}%, max={rep.max_illumination_fraction*100:.1f}%, PEL>=70%={rep.peak_of_eternal_light_frac_gt70pct*100:.1f}% | "
        f"eclipse med={rep.median_max_eclipse_hr:.0f}h, min={rep.min_max_eclipse_hr:.0f}h | "
        f"Temp [{rep.temp_min_global_k:.1f}, {rep.temp_max_global_k:.1f}]K (PSR={rep.psr_mean_temp_k}K) | "
        f"RT={rep.raytrace_wall_time_s:.2f}s ({rep.process_vram_mb:.0f}MB)"
    )
    return 0 if rep.passed_lunar_708h_gate else 1


if __name__ == "__main__":
    raise SystemExit(main())
