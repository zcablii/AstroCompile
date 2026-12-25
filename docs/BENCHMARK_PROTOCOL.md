# AstroCompile Benchmark & Zero-Leakage Evaluation Protocol

AstroCompile evaluates orbital-to-physics world compilation across **40 real Mars rover drives** spanning two independent missions (NASA Mars 2020 Perseverance in Jezero Crater and NASA MSL Curiosity in Gale Crater, separated by 3,700 km) and a **1.0 km × 1.0 km Artemis III Lunar South Pole** region on the Shackleton–de Gerlache Connecting Ridge.

---

## 1. Benchmark Cohorts

### 1.1 Jezero-Twin-Bench (Perseverance, Mars — 20 Drives)
- **Source Data**: NASA PDS4 Mars 2020 PLACES telemetry (`m20_rover_places`, real onboard Visual Odometry wheel slip, attitude pitch/roll, and stereo waypoints), USGS/UArizona HiRISE 1 m stereo DTMs and 0.25 m calibrated orthophotos, CTX 1.5 km far-field topography, USGS/ASU 100 m THEMIS Quantitative Thermal Inertia, CRISM MTRDR summary products (where covered), and PDS4 Navcam CAHVOR engineering frames.
- **Disjoint Spatial Split**:
  - **Development / Harness-Evolving Split (`seg_01`–`seg_10`)**: 10 Mars 2020 segments used to develop deterministic domain skills and perform frontier-teacher distillation.
  - **Sealed Blind-Test Split (`seg_11`–`seg_20`)**: 10 geographically disjoint Mars 2020 segments whose ground-truth VO slip, attitude, and Navcam telemetry are cryptographically sealed prior to compilation.

### 1.2 Gale Crater Cross-Mission Benchmark (Curiosity, Mars — 20 Drives)
- **Source Data**: 20 spatially disjoint NASA PDS4 MSL PLACES drives (`gale_01`–`gale_20`, 700 real VO steps across Sols 123–3919, 16 real Navcam/Mastcam CAHVOR frames) spanning high-slip Bagnold Dunes / Hidden Valley sand traps (9/20 hazard drives with VO slip $\ge 20\%$) and indurated Murray mudstone / Vera Rubin Ridge bedrock (11/20 drives), paired with Gale HiRISE 1 m DTM, 0.25 m ortho, 1.5 km far-field DEM, 0.25 m Differentiable Hapke SfS, and 100% 100 m THEMIS TI coverage (372.0–663.7 tiu).
- **Zero-Shot Transfer Protocol**: The full orbital physics inversion module (`src/astrocompile/skills/orbital_physics_inversion.py`) is held strictly frozen with zero Gale-specific parameter tuning and evaluated directly on `PyChrono ChCuriosity` against `Bare DTM`, `Static Shadow-CV`, `Best-Constant-Soil Oracle`, and `AstroCompile (w/o TI & SfS)`.

### 1.3 Artemis III Lunar South Pole (Shackleton Ridge, Moon — 1.0 km × 1.0 km)
- **Source Data**: NASA/ASU LROC NAC 2 m DTM & orthophoto (`NAC_DTM_SHACKRDGE02`), stitched 5 km LOLA south-polar horizon DEM (accounting for lunar spherical curvature), and 16-slice NASA PDS LRO Diviner Radiometer Rock Abundance (`RA`), thermal inertia (`H`-parameter), and seasonal bolometric $T_{\min}/T_{\max}$ maps.
- **Scientific Disclosure**: Because no Artemis surface rover telemetry yet exists, all Shackleton traverses are synthetic mission-planning trajectories evaluated over real orbital topography, Diviner thermal/rock observations, 708-hour ray-traced solar illumination (221.25M rays, independently validated against observed Diviner $T_{\min}$ to MAE 6.90 K), and live `PyChrono ChViper` low-gravity ($1.625\ \text{m/s}^2$) SCM verification.

---

## 2. Cryptographic Zero-Leakage Protocol

1. **Filesystem Isolation**: Blind-test ground truth (`data/bench_splits/blind_test_gt_sealed/`) is separated at dataset construction time and enforced with OS permissions (`chmod 700` directory, `chmod 600` files) and a runtime path guard (`src/astrocompile/sdk/blind_guard.py`) that blocks any access to sealed paths during compilation.
2. **Pre-Unseal Compilation Lock**: All 40 blind-test `WorldSpec` JSON artifacts (4 arms × 10 sites) and the frozen evolved skill module are SHA-256 hashed into an immutable manifest (`compiled_specs_sha256.json`) strictly **before** ground-truth unsealing.
3. **One-Shot Audited Evaluation**: `scripts/eval_jezero_blind.py` verifies every SHA-256 digest in both the compiled-spec manifest (41/41 files) and sealed ground-truth manifest (11/11 files) prior to executing `PyChrono` SCM dynamics and logging the immutable `official_leaderboard.json`.
4. **Statistical Testing**: All pairwise method comparisons report non-parametric paired two-sided **10,000-resample Bootstrap** p-values with 95% confidence intervals, paired two-sided **Wilcoxon signed-rank** p-values, and per-site win/tie/loss counts.

---

## 3. Dual-Fidelity Physics & GPU Scaling Verification

- **Chrono::CRM GPU SPH Cross-Check (`scripts/verify_crm_sph.py`)**: Compares fast Bekker-Wong `SCMTerrain` against native CUDA continuum Drucker-Prager SPH (`7,130` granular particles + `2,373` BCE wheel markers) across 5 compiled cohesive-regolith sites plus a loose South Séítah TAR megaripple flank (10.5°), reporting rank correlation ($\rho = 1.000$), cohesive-regolith slip correlation ($r = 0.9973$), wheel sinkage MAE ($1.64\ \text{mm}$), and $125.9\times$ computational speedup while transparently documenting nonlinear shear-band divergence on loose TAR flanks.
- **MuJoCo MJX Export (`scripts/benchmark_mujoco_mjx.py`)**: Exports compiled worlds (heightfield, 3D boulders, calibrated contact friction/compliance) to MJCF and benchmarks 256 parallel GPU environments via `jax.jit(jax.vmap(mjx.step))` (`7,677.2` env-steps/s, `626 MB` VRAM, `0` NaNs).
