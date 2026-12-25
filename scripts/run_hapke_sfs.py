#!/usr/bin/env python3
"""AstroCompile CLI: Differentiable 0.25m Inverse Hapke Shape-from-Shading (SfS).

Runs GPU-accelerated Mitsuba 3 / Dr.Jit (`cuda_ad_rgb`) differentiable photoclinometry on one or
more planetary sites (Jezero bench sites, Gale Curiosity sites, or Lunar Shackleton), reconstructing
0.25m/px 3D micro-topography (TAR megaripples, bedrock ledges, micro-craters) and PBR textures.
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

from astrocompile.sdk.shadow_inversion import segment_tar_megaripples_fft
from astrocompile.sim.hapke_sfs import HapkeSfSConfig, run_differentiable_hapke_sfs
from astrocompile.sim.mitsuba_hapke import ensure_cache_env, load_ortho_gray


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run differentiable 0.25m Hapke Shape-from-Shading on L40 GPU.")
    p.add_argument(
        "--sites",
        nargs="+",
        default=["seg_02", "seg_03", "seg_07", "seg_08"],
        help="Site tags under data/bench_sites (or explicit paths to site directories).",
    )
    p.add_argument(
        "--out-root",
        type=Path,
        default=REPO_ROOT / "runs" / "v2" / "hapke_sfs",
    )
    p.add_argument("--stage1-iters", type=int, default=110)
    p.add_argument("--stage2-iters", type=int, default=80)
    return p.parse_args()


def _resolve_site(tag: str) -> tuple[str, Path, Path, Path, dict]:
    cand = Path(tag)
    if cand.is_dir():
        sdir = cand
        stag = cand.name
    else:
        sdir = REPO_ROOT / "data" / "bench_sites" / tag
        stag = tag
    if (sdir / "site_meta.json").exists():
        meta = json.loads((sdir / "site_meta.json").read_text(encoding="utf-8"))
        dtm = sdir / "dtm_1m.tif"
        ortho = sdir / "ortho_25cm.tif"
    elif (sdir / "shackleton_100m_meta.json").exists():
        meta = json.loads((sdir / "shackleton_100m_meta.json").read_text(encoding="utf-8"))
        dtm = sdir / "shackleton_100m_dtm.tif"
        ortho = sdir / "shackleton_100m_ortho.tif"
    else:
        raise FileNotFoundError(f"Could not find site metadata in {sdir}")
    return stag, sdir, dtm, ortho, meta


def main() -> int:
    ensure_cache_env()
    args = parse_args()
    args.out_root.mkdir(parents=True, exist_ok=True)

    summaries = []
    all_ok = True
    for tag in args.sites:
        stag, sdir, dtm_path, ortho_path, meta = _resolve_site(tag)
        ss = meta.get("site_spec", meta)
        body = str(ss.get("body", "mars"))
        sun_az = float(ss["hirise_sun_azimuth_deg"])
        sun_el = float(ss["hirise_sun_elevation_deg"])
        em_ang = float(meta.get("emission_angle_deg", 0.0) or 0.0)

        # Compute 2D FFT TAR mask so we also quantify reconstructed 3D TAR megaripple relief!
        tar_mask = None
        if body == "mars":
            ortho_arr = load_ortho_gray(ortho_path)
            tar_res = segment_tar_megaripples_fft(
                ortho_arr,
                ortho_res_m=float(ss.get("ortho_resolution_m", 0.25)),
            )
            if tar_res.tar_fraction >= 0.02:
                tar_mask = tar_res.tar_mask

        cfg = HapkeSfSConfig(
            body=body,
            sun_az_deg=sun_az,
            sun_el_deg=sun_el,
            emission_angle_deg=em_ang,
            hapke_w_init=0.48 if body == "mars" else 0.28,
            hapke_b=-0.28 if body == "mars" else -0.35,
            sky_fill_ratio=0.045 if body == "mars" else 0.003,
            stage1_iters=args.stage1_iters,
            stage2_iters=args.stage2_iters,
        )
        out_dir = args.out_root / stag
        print(f"[Hapke SfS] Running {stag} ({ss.get('site_id', stag)}) | body={body} sun_az={sun_az:.2f} sun_el={sun_el:.2f}...")
        rep = run_differentiable_hapke_sfs(
            dtm_path=dtm_path,
            ortho_path=ortho_path,
            out_dir=out_dir,
            site_id=f"{stag}_{ss.get('site_id', stag)}",
            config=cfg,
            tar_mask=tar_mask,
        )
        all_ok = all_ok and rep.passed_sfs_gate
        summaries.append(rep.to_dict())
        print(
            f"  -> passed={rep.passed_sfs_gate} | OptiX L1: {rep.mitsuba_l1_before:.4f} -> {rep.mitsuba_l1_after:.4f} "
            f"({rep.mitsuba_l1_reduction_pct:+.1f}%) | grad_r: {rep.mitsuba_grad_corr_before:.3f} -> {rep.mitsuba_grad_corr_after:.3f} | "
            f"SSIM: {rep.mitsuba_ssim_before:.3f} -> {rep.mitsuba_ssim_after:.3f} | "
            f"dz_rms={rep.dz_rms_m*100:.1f}cm | tar_p95={rep.tar_zone_p95_relief_m}m | "
            f"1m_drift={rep.stereo_1m_drift_rms_m*100:.2f}cm | opt={rep.opt_wall_time_s:.2f}s ({rep.process_vram_mb:.0f}MB)"
        )

    # Aggregate ALL site sfs_report.json files under out_root so incremental runs stay complete
    all_reports = []
    for rp in sorted(args.out_root.glob("*/sfs_report.json")):
        all_reports.append(json.loads(rp.read_text(encoding="utf-8")))
    summary_path = args.out_root / "sfs_summary.json"
    summary_path.write_text(
        json.dumps(
            {"n_sites": len(all_reports), "all_passed": all(r.get("passed_sfs_gate") for r in all_reports), "sites": all_reports},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"[Hapke SfS SUMMARY] Saved {summary_path} ({len(all_reports)} sites, all_passed={all_ok})")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
