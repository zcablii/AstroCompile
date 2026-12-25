"""MuJoCo / MJX GPU-parallel RL world exporter for AstroCompile.

Compiles any ``WorldSpec`` + real planetary GeoTIFF DTM into an executable MuJoCo MJCF XML +
normalized heightfield PNG + 3D boulder collision geoms + 6-wheel Rocker-Bogie-style planetary
rover rig (Mars ``3.72076 m/s^2`` or Moon ``1.625 m/s^2``), and benchmarks batched GPU rollouts
via ``jax.jit(jax.vmap(mjx.step))`` on a single CUDA GPU (low VRAM footprint).
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .chrono_scm import DTMGrid, SOIL_PRESETS, extract_boulder_dict, extract_soil_params
from .mitsuba_hapke import ensure_cache_env, query_active_gpu_info, query_process_vram_mb


def _soil_to_mjcf_contact(soil_params: Any) -> tuple[tuple[float, float, float], tuple[float, float]]:
    """Map Bekker-Wong / Mohr-Coulomb soil parameters to equivalent MuJoCo (friction, solref).

    - Sliding friction ``mu`` derived from Mohr-Coulomb ``tan(phi)`` modulated by Janosi shear compliance
    - Contact stiffness/damping time-constant ``solref=(timeconst, dampratio)`` scaled from ``k_phi``
      (firmer bedrock/pavement -> stiff short timeconst; soft TAR sand -> compliant longer timeconst).
    """
    sp = extract_soil_params(soil_params)
    phi_rad = math.radians(max(15.0, min(48.0, sp.friction_deg)))
    # Effective tractive friction scaled down gently by Janosi shear compliance
    mu_slide = float(np.clip(math.tan(phi_rad) * (0.015 / max(sp.janosi_k_m, 0.012)) ** 0.35, 0.28, 1.05))
    mu_tors = round(0.015 * mu_slide, 5)
    mu_roll = round(0.008 * mu_slide, 5)

    # Stiffer k_phi -> smaller solref timeconst (stiffer contact); softer TAR -> larger timeconst (sinkage compliance)
    log_k = math.log10(max(sp.k_phi, 1.0e5))
    # k_phi in [3e5, 1.2e7] -> log_k in [5.48, 7.08] -> timeconst in [0.065, 0.015]
    tc = float(np.clip(0.065 - 0.031 * (log_k - 5.48), 0.015, 0.075))
    damp = 1.05
    return (round(mu_slide, 4), mu_tors, mu_roll), (round(tc, 4), damp)


def export_mujoco_mjx(
    world_spec: Any,
    dtm_path: str | Path,
    out_dir: str | Path,
    heightfield_res_m: float = 0.5,
    max_boulders: int = 32,
    timestep_s: float = 0.01,
) -> dict[str, Any]:
    """Compile a compiled ``WorldSpec`` + GeoTIFF DTM into an executable MuJoCo MJX MJCF bundle."""
    import cv2

    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    if isinstance(world_spec, (str, Path)):
        world_dict = json.loads(Path(world_spec).read_text(encoding="utf-8"))
    elif hasattr(world_spec, "model_dump"):
        world_dict = world_spec.model_dump()
    elif hasattr(world_spec, "build_world_spec"):
        world_dict = world_spec.build_world_spec().model_dump()
    else:
        world_dict = dict(world_spec)

    site = world_dict.get("site", {})
    site_id = str(site.get("site_id", "astro_site"))
    body = str(site.get("body", "mars"))
    gravity = float(site.get("gravity_mps2", 1.625 if body == "moon" else 3.72076))

    dtm = DTMGrid.from_geotiff(dtm_path)
    z_local = dtm.elevation_local_m
    h_min = float(np.min(z_local))
    h_max = float(np.max(z_local))
    z_span = max(h_max - h_min, 0.1)

    # Resample heightfield cleanly for fast MJX GPU collision (keep <= 160x160 for blazing GPU throughput)
    nx = int(np.clip(round(dtm.size_x_m / max(heightfield_res_m, 0.25)), 32, 160))
    ny = int(np.clip(round(dtm.size_y_m / max(heightfield_res_m, 0.25)), 32, 160))
    z_resized = cv2.resize(z_local.astype(np.float32), (nx, ny), interpolation=cv2.INTER_LINEAR)
    # MuJoCo PNG heightfield: row 0 = +Y (North), col 0 = -X (West) -> matches our north-up DTM directly!
    norm = np.clip((z_resized - h_min) / z_span, 0.0, 1.0)
    hfield_u8 = np.round(norm * 255.0).astype(np.uint8)
    hfield_png = out_p / "terrain_hfield.png"
    cv2.imwrite(str(hfield_png), hfield_u8)

    # Map dominant soil parameters to equivalent MuJoCo contact friction & solref
    default_unit = str(world_dict.get("default_geologic_unit", "cohesive_regolith"))
    patches = world_dict.get("terramechanics_patches", [])
    soil_obj = patches[0] if patches else SOIL_PRESETS.get(default_unit, SOIL_PRESETS["cohesive_regolith"])
    friction, solref = _soil_to_mjcf_contact(soil_obj)

    # Spawn rover at site center (0, 0) cleanly above terrain
    spawn_x, spawn_y = 0.0, 0.0
    spawn_z = dtm.sample_height(spawn_x, spawn_y, local=True) + 0.55

    # Convert top-K 3D shadow-inverted boulders to MJX-friendly sphere/ellipsoid collision geoms
    raw_boulders = world_dict.get("boulder_catalog", {}).get("boulders", [])
    boulder_xml_lines: list[str] = []
    boulders_exported = 0
    for idx, b_raw in enumerate(raw_boulders):
        if boulders_exported >= max_boulders:
            break
        b = extract_boulder_dict(b_raw)
        bx, by = b["x_m"], b["y_m"]
        if abs(bx) > 0.46 * dtm.size_x_m or abs(by) > 0.46 * dtm.size_y_m:
            continue
        if math.hypot(bx - spawn_x, by - spawn_y) < 3.0:
            continue
        a, bb, c = b["semi_axes_m"]
        burial = max(0.0, min(0.7, b["burial_ratio"]))
        z_g = dtm.sample_height(bx, by, local=True)
        z_c = z_g + c * (1.0 - 2.0 * burial)
        # Use sphere collision proxy with equivalent radius for ultra-fast MJX GPU convex contact!
        r_eq = float(np.clip((a * bb * c) ** (1.0 / 3.0), 0.15, 2.5))
        boulder_xml_lines.append(
            f'    <geom name="boulder_{boulders_exported:02d}" type="sphere" '
            f'pos="{bx:.3f} {by:.3f} {z_c:.3f}" size="{r_eq:.3f}" '
            f'rgba="0.45 0.34 0.25 1" friction="0.80 0.01 0.005" solref="0.015 1.0"/>'
        )
        boulders_exported += 1

    # Build clean 6-wheel Mars/Moon rover MJCF (mass ~1025 kg Mars / ~430 kg Moon, 6 motorized wheels)
    chassis_mass = 280.0 if body == "moon" else 760.0
    wheel_mass = 25.0 if body == "moon" else 44.0
    wheel_r = 0.256
    wheel_w = 0.18
    # 6 wheel offsets (LF, RF, LM, RM, LB, RB) matching Perseverance/Curiosity geometry
    wheels = [
        ("lf", +1.10, +1.05, -0.22),
        ("rf", +1.10, -1.05, -0.22),
        ("lm", -0.05, +1.15, -0.22),
        ("rm", -0.05, -1.15, -0.22),
        ("lb", -1.15, +1.05, -0.22),
        ("rb", -1.15, -1.05, -0.22),
    ]
    wheel_bodies_xml = []
    actuator_xml = []
    for wname, wx, wy, wz in wheels:
        # Use sphere geoms for wheels too for maximum MJX GPU stability & throughput (exact radius=0.256m)
        wheel_bodies_xml.append(
            f'      <body name="wheel_{wname}" pos="{wx:.3f} {wy:.3f} {wz:.3f}">\n'
            f'        <joint name="j_wheel_{wname}" type="hinge" axis="0 1 0" damping="2.5"/>\n'
            f'        <inertial pos="0 0 0" mass="{wheel_mass:.1f}" diaginertia="1.8 2.8 1.8"/>\n'
            f'        <geom name="g_wheel_{wname}" type="sphere" size="{wheel_r:.3f}" '
            f'rgba="0.22 0.22 0.25 1" friction="{friction[0]} {friction[1]} {friction[2]}" '
            f'solref="{solref[0]} {solref[1]}"/>\n'
            f'      </body>'
        )
        actuator_xml.append(
            f'    <velocity name="act_{wname}" joint="j_wheel_{wname}" kv="85.0" ctrlrange="-5.0 5.0"/>'
        )

    mjcf_xml = f"""<mujoco model="astrocompile_{site_id}">
  <compiler angle="radian" coordinate="local" autolimits="true"/>
  <option timestep="{timestep_s:.4f}" gravity="0 0 {-abs(gravity):.5f}" integrator="Euler" solver="Newton" iterations="3" ls_iterations="4">
    <flag eulerdamp="disable"/>
  </option>

  <asset>
    <hfield name="mars_dtm" file="{hfield_png.name}" size="{0.5 * dtm.size_x_m:.3f} {0.5 * dtm.size_y_m:.3f} {z_span:.4f} 2.0"/>
  </asset>

  <worldbody>
    <light pos="0 0 80" dir="-0.5 -0.2 -0.8" diffuse="0.9 0.85 0.8"/>
    <geom name="terrain_hf" type="hfield" hfield="mars_dtm" pos="0 0 0"
          rgba="0.68 0.48 0.34 1"
          friction="{friction[0]} {friction[1]} {friction[2]}"
          solref="{solref[0]} {solref[1]}"/>
{chr(10).join(boulder_xml_lines)}

    <body name="rover_chassis" pos="{spawn_x:.3f} {spawn_y:.3f} {spawn_z:.3f}">
      <freejoint name="rover_root"/>
      <inertial pos="0 0 0.15" mass="{chassis_mass:.1f}" diaginertia="360 480 560"/>
      <geom name="chassis_box" type="box" size="1.15 0.72 0.28" pos="0 0 0.20"
            rgba="0.88 0.88 0.86 1" contype="0" conaffinity="0"/>
{chr(10).join(wheel_bodies_xml)}
    </body>
  </worldbody>

  <actuator>
{chr(10).join(actuator_xml)}
  </actuator>
</mujoco>
"""
    xml_path = out_p / f"{site_id}.xml"
    xml_path.write_text(mjcf_xml, encoding="utf-8", newline="\n")

    return {
        "site_id": site_id,
        "body": body,
        "gravity_mps2": gravity,
        "mjcf_xml_path": str(xml_path),
        "hfield_png_path": str(hfield_png),
        "hfield_shape": [ny, nx],
        "dtm_extent_m": [round(dtm.size_x_m, 2), round(dtm.size_y_m, 2)],
        "dtm_relief_m": round(z_span, 3),
        "boulders_exported": boulders_exported,
        "soil_unit_mapped": default_unit,
        "mjcf_friction": list(friction),
        "mjcf_solref": list(solref),
        "rover_total_mass_kg": round(chassis_mass + 6.0 * wheel_mass, 1),
    }


def benchmark_mjx_parallel_gpu(
    mjcf_xml_path: str | Path,
    num_envs: int = 256,
    num_steps: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    """Run a live batched GPU rollout (``jax.jit(jax.vmap(mjx.step))``) and measure throughput & VRAM."""
    ensure_cache_env()
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

    import jax
    import jax.numpy as jnp
    import mujoco
    from mujoco import mjx

    devices = jax.devices()
    gpu_devices = [d for d in devices if d.platform in ("gpu", "cuda")]
    if not gpu_devices:
        raise RuntimeError(f"No CUDA GPU visible to JAX! jax.devices()={devices}")

    mj_model = mujoco.MjModel.from_xml_path(str(mjcf_xml_path))
    mj_data = mujoco.MjData(mj_model)
    mujoco.mj_forward(mj_model, mj_data)

    mx = mjx.put_model(mj_model)
    dx_base = mjx.put_data(mj_model, mj_data)

    # Randomize initial spawn (x, y) perturbations across all N=256 parallel environments + diverse motor commands
    rng = np.random.default_rng(seed)
    qpos_batch = np.repeat(np.asarray(dx_base.qpos)[None, :], num_envs, axis=0)
    qpos_batch[:, 0] += rng.uniform(-12.0, 12.0, size=num_envs)
    qpos_batch[:, 1] += rng.uniform(-12.0, 12.0, size=num_envs)
    qpos_batch[:, 2] += 0.35  # safe clearance above variable terrain heightfield
    # Diverse forward/turning wheel velocity commands across the 256 RL agents
    ctrl_batch = np.zeros((num_envs, mj_model.nu), dtype=np.float32)
    base_omega = rng.uniform(1.5, 3.8, size=(num_envs, 1))
    turn_bias = rng.uniform(-0.8, 0.8, size=(num_envs, 1))
    # Left wheels (0, 2, 4), Right wheels (1, 3, 5)
    ctrl_batch[:, [0, 2, 4]] = base_omega - turn_bias
    ctrl_batch[:, [1, 3, 5]] = base_omega + turn_bias

    qpos_j = jnp.asarray(qpos_batch)
    ctrl_j = jnp.asarray(ctrl_batch)

    def _make_env(q0: Any, u0: Any) -> Any:
        return dx_base.replace(qpos=q0, ctrl=u0)

    dx_batch = jax.vmap(_make_env)(qpos_j, ctrl_j)

    @jax.jit
    def _rollout_chunk(state: Any) -> Any:
        def _body(carry: Any, _: Any) -> tuple[Any, None]:
            return jax.vmap(mjx.step, in_axes=(None, 0))(mx, carry), None

        out, _ = jax.lax.scan(_body, state, None, length=num_steps)
        return out

    # 1. JIT compilation warmup
    t_jit0 = time.perf_counter()
    dx_warm = _rollout_chunk(dx_batch)
    jax.block_until_ready(dx_warm.qpos)
    jit_compile_s = time.perf_counter() - t_jit0

    # 2. Steady-state timed parallel GPU rollout
    t_run0 = time.perf_counter()
    dx_final = _rollout_chunk(dx_warm)
    jax.block_until_ready(dx_final.qpos)
    rollout_s = time.perf_counter() - t_run0

    proc_vram_mb = query_process_vram_mb()
    gpu_info = query_active_gpu_info()

    qpos_start = np.asarray(dx_warm.qpos)
    qpos_end = np.asarray(dx_final.qpos)
    qvel_end = np.asarray(dx_final.qvel)

    nan_qpos = int(np.sum(~np.isfinite(qpos_end)))
    nan_qvel = int(np.sum(~np.isfinite(qvel_end)))
    disp_xy = np.hypot(qpos_end[:, 0] - qpos_start[:, 0], qpos_end[:, 1] - qpos_start[:, 1])

    total_env_steps = int(num_envs * num_steps)
    steps_per_sec = float(total_env_steps / max(rollout_s, 1e-6))
    sim_time_per_env_s = float(num_steps * mj_model.opt.timestep)
    realtime_speedup = float((num_envs * sim_time_per_env_s) / max(rollout_s, 1e-6))

    passed = (
        nan_qpos == 0
        and nan_qvel == 0
        and proc_vram_mb < 16384.0
        and steps_per_sec > 1000.0
        and float(np.median(disp_xy)) > 0.05
    )

    return {
        "mjcf_xml_path": str(mjcf_xml_path),
        "jax_version": str(jax.__version__),
        "mujoco_version": str(mujoco.__version__),
        "jax_device": str(gpu_devices[0]),
        "gpu_info": gpu_info,
        "process_vram_mb": round(proc_vram_mb, 2),
        "num_envs": int(num_envs),
        "num_steps": int(num_steps),
        "total_env_steps": total_env_steps,
        "timestep_s": float(mj_model.opt.timestep),
        "jit_compile_s": round(jit_compile_s, 3),
        "steady_rollout_s": round(rollout_s, 4),
        "env_steps_per_sec": round(steps_per_sec, 1),
        "aggregate_realtime_factor": round(realtime_speedup, 1),
        "nan_count": int(nan_qpos + nan_qvel),
        "median_xy_displacement_m": round(float(np.median(disp_xy)), 3),
        "p95_xy_displacement_m": round(float(np.percentile(disp_xy, 95)), 3),
        "mean_final_z_m": round(float(np.mean(qpos_end[:, 2])), 3),
        "passed_mjx_gate": bool(passed),
    }
