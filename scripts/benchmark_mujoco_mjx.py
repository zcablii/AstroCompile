#!/usr/bin/env python3
"""Export a compiled Mars WorldSpec to MuJoCo MJX and benchmark a 256-env vectorized GPU rollout."""

from __future__ import annotations

import os

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from astrocompile.sim.mitsuba_hapke import ensure_cache_env
from astrocompile.sim.mujoco_mjx import benchmark_mjx_parallel_gpu, export_mujoco_mjx


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export AstroCompile WorldSpec to MuJoCo MJX and benchmark 256-env GPU rollout.")
    p.add_argument(
        "--world-spec",
        type=Path,
        default=Path(os.environ.get("ASTROCOMPILE_RUNS_DIR", str(Path(__file__).resolve().parents[1] / "runs"))) / "local_vlm_evolved" / "jezero_s33_d12_396_sol0698" / "best_world_spec.json",
    )
    p.add_argument(
        "--dtm-path",
        type=Path,
        default=Path(os.environ.get("ASTROCOMPILE_DATA_DIR", str(Path(__file__).resolve().parents[1] / "data"))) / "bench_sites" / "seg_03" / "dtm_1m.tif",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path(os.environ.get("ASTROCOMPILE_RUNS_DIR", str(Path(__file__).resolve().parents[1] / "runs"))) / "mujoco_mjx",
    )
    p.add_argument("--num-envs", type=int, default=256)
    p.add_argument("--num-steps", type=int, default=200)
    p.add_argument("--hfield-res-m", type=float, default=1.0)
    return p.parse_args()


def main() -> int:
    ensure_cache_env()
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[MJX Export] Compiling {args.world_spec} + {args.dtm_path} -> {args.out_dir}")
    export_meta = export_mujoco_mjx(
        world_spec=args.world_spec,
        dtm_path=args.dtm_path,
        out_dir=args.out_dir,
        heightfield_res_m=args.hfield_res_m,
    )
    print(f"  Exported MJCF: {export_meta['mjcf_xml_path']} (hfield={export_meta['hfield_shape']}, boulders={export_meta['boulders_exported']})")

    print(f"[MJX GPU Rollout] Running {args.num_envs} parallel envs x {args.num_steps} steps on GPU GPU...")
    bench = benchmark_mjx_parallel_gpu(
        mjcf_xml_path=export_meta["mjcf_xml_path"],
        num_envs=args.num_envs,
        num_steps=args.num_steps,
    )
    report = {
        "export": export_meta,
        "benchmark": bench,
        "passed": bool(bench["passed_mjx_gate"]),
    }
    out_json = args.out_dir / "mjx_benchmark_report.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(
        f"[MJX DONE] passed={report['passed']} | device={bench['jax_device']} | "
        f"{bench['num_envs']} envs x {bench['num_steps']} steps in {bench['steady_rollout_s']:.3f}s "
        f"(JIT={bench['jit_compile_s']:.2f}s) => {bench['env_steps_per_sec']:,.1f} env-steps/s "
        f"({bench['aggregate_realtime_factor']:,.1f}x realtime) | VRAM={bench['process_vram_mb']:.0f} MB | "
        f"NaNs={bench['nan_count']} | med_disp={bench['median_xy_displacement_m']:.2f}m"
    )
    print(f"  Report: {out_json}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
