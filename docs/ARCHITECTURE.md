# AstroCompile Architecture

AstroCompile is an end-to-end planetary world compiler that translates public orbital remote-sensing products (Mars HiRISE, CTX, CRISM, THEMIS Thermal Inertia; Lunar LROC NAC, LOLA, Diviner Radiometer) into executable, terramechanics-verified, cinema-grade 3D planetary environments for physics simulation, reinforcement learning, and mission planning.

---

## System Overview

```text
Orbital Remote Sensing (Public NASA / USGS / ASU Archives)
  Mars:  HiRISE 1 m DTM + 0.25 m Ortho + 1.5 km CTX + 100 m THEMIS TI + CRISM
  Moon:  LROC NAC 2 m DTM/Ortho + 5 km LOLA Horizon + LRO Diviner RA & H-param
        │
        ▼
[1] Differentiable 0.25 m Inverse Hapke Shape-from-Shading (src/astrocompile/sim/hapke_sfs.py)
    - Mitsuba 3 (cuda_ad_rgb) + Dr.Jit Adam jointly optimizes micro-height residual
      dz(x, y) and spatially varying Hapke single-scattering albedo w(x, y)
    - Anchored to the 1 m stereo DTM (mean RMS drift 3.77 cm across 31 sites)
    - Recovers 3D TAR megaripples (0.16–0.32 m relief) and exports PBR normal/albedo maps
        │
        ▼
[2] Typed Planetary SDK & Orbital Physics Inversion (src/astrocompile/sdk/, skills/)
    - 2D FFT Transverse Aeolian Ridge (TAR) ripple detector & wavevector isolator
    - Slope-corrected directional shadow-casting boulder height/diameter inversion
    - Continuous THEMIS Thermal Inertia + SfS micro-roughness + CRISM spatial soil mapping
    - Pydantic-validated WorldSpec bounded strictly by JPL/NASA terramechanics envelopes
      (7 planetary geologic units: exposed_bedrock, fractured_pavement, cohesive_regolith,
       loose_aeolian_sand, tar_megaripple, dust_mantled_slope, lunar_highland_regolith)
        │
        ▼
[3] Closed-Loop Geo-Critic & Harness Evolving (src/astrocompile/agents/)
    - Transactional, reversible WorldPatch critic loop (7 typed patch actions)
    - Harness Evolving distills frontier multimodal reasoning into deterministic Python
      skills + lightweight local open-weight VLM refinement (Qwen4-35B-A3B, zero API cost)
        │
        ▼
[4] Multi-Backend Executable Verification & Rendering (src/astrocompile/sim/)
    ├── Oracle 1: Mitsuba 3 OptiX Orbital Hapke Shadow & Reflectance Verification
    ├── Oracle 2: CAHVOR / CAHVORE Surface Mastcam & Navcam Rendering Verification
    ├── Oracle 3: PyChrono 6-Wheel Perseverance / Curiosity & 4-Wheel VIPER SCM Dynamics
    ├── Dual-Fidelity Cross-Check: Native GPU Chrono::CRM Drucker-Prager SPH (CUDA sm_89)
    ├── High-Throughput RL Export: MuJoCo MJX 256-Env Vectorized GPU Rollouts (JAX/XLA)
    ├── Lunar Synodic Ray-Tracing: 708-Hour (221.25M-Ray) Illumination & Diviner Thermal Solver
    └── Cinema Visualization: Headless Blender 4.2 Cycles OptiX Stills/MP4s + WebGL Three.js Demo
```

---

## Package Structure

| Path | Responsibility |
| :--- | :--- |
| `src/astrocompile/paths.py` | Relative path & environment-variable configuration (`ASTROCOMPILE_ROOT`, `ASTROCOMPILE_VLM_URL`, `ASTROCOMPILE_CACHE_DIR`). |
| `src/astrocompile/schemas.py` | Pydantic schemas for `SiteSpec`, `BoulderSpec`, `SoilPatchSpec`, `WorldSpec`, `WorldPatch`, `TripleOracleReport`, and `SOIL_PHYSICS_BOUNDS`. |
| `src/astrocompile/data/` | HTTP Range-Read stream ingestors for HiRISE/CRISM (`hirise_crism.py`, `crism_sampler.py`), THEMIS TI (`themis_ti.py`), NASA PDS PLACES rover telemetry (`pds_places.py`), Gale Curiosity (`gale_curiosity.py`), Navcam CAHVOR (`navcam_pds.py`), and LROC/LOLA/Diviner lunar data (`lunar_lroc.py`, `lunar_science.py`). |
| `src/astrocompile/sdk/` | Deterministic world compilation primitives: slope-corrected shadow inversion and 2D FFT TAR segmentation (`shadow_inversion.py`), CRISM/THEMIS-to-Bekker mapping (`terramechanics.py`), transactional builder (`world_builder.py`), and zero-leakage path guard (`blind_guard.py`). |
| `src/astrocompile/skills/` | Baseline (`base_skills.py`), Jezero harness-evolved (`evolved_mars_skills.py`), and full THEMIS TI + 0.25 m SfS spatially heterogeneous orbital inversion (`orbital_physics_inversion.py`). |
| `src/astrocompile/agents/` | OpenAI-compatible VLM client (`vlm_client.py`), closed-loop compiler (`compiler_loop.py`), and skill distillation harness (`harness_evolver.py`). |
| `src/astrocompile/sim/` | Differentiable 0.25 m Hapke SfS (`hapke_sfs.py`), Mitsuba 3 Hapke/CAHVOR renderer (`mitsuba_hapke.py`), PyChrono Bekker-Wong SCM (`chrono_scm.py`), Triple Oracle (`triple_oracle.py`), MuJoCo MJX exporter (`mujoco_mjx.py`), 708-hour lunar illumination/thermal engine (`lunar_mission_sim.py`), and Blender 4.2 Cycles cinema renderer (`blender_cinema.py`). |
| `demo_app/` | Interactive browser-based Three.js planetary twin viewer with grounded NASA 3D GLB rovers, PBR micro-relief terrain, counterfactual terramechanics solver, Cycles video theater, and 708-hour lunar solar clock. |

---

## Coordinate & Physics Conventions

- **Terrain Local Frame**: Right-handed ENU (`+X` East, `+Y` North, `+Z` Up), with DTM elevation sampled directly from HiRISE/LROC GeoTIFF rasters in meters.
- **Rover 3D Assets (`data/assets_3d/`)**: Standardized uncompressed glTF 2.0 (`.glb`) assets grounded strictly at wheel contact (`Y = 0.000 m` in glTF Y-up / `Z = 0.000 m` in Blender Z-up; forward `-Z` in glTF / `+Y` in Blender).
- **Terramechanics Formulation**: Coupled Bekker-Wong normal pressure-sinkage ($p = (k_c/b + k_\phi) z^n$) and Janosi-Hanamoto exponential shear-displacement ($\tau = (c + p\tan\phi)(1 - e^{-j/K})$) solved via `Chrono::Vehicle` `SCMTerrain` and verified against GPU continuum `Chrono::CRM` SPH under exact planetary gravity ($3.721\ \text{m/s}^2$ Mars, $1.625\ \text{m/s}^2$ Moon).
