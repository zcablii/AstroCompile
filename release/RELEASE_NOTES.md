# AstroCompile 1.0.0 — Public Release Notes

**Release Date**: 2026-12-25  
**Author**: Yuxuan Li, Nanyang Technological University (NTU), Singapore (`yuxuan.li.17@alumni.ucl.ac.uk`)  
**License**: PolyForm Noncommercial License 1.0.0 (`LICENSE`, code) + CC BY-NC-SA 4.0 (`LICENSE-DATA`, datasets/renders) + Commercial License (`COMMERCIAL_LICENSE.md`) / 100% Public Domain upstream NASA, USGS, ASU, UCLA, WUSTL PDS Data & NASA 3D CAD Assets (`THIRD_PARTY_NOTICES.md`)  
**Benchmark Suite**: **`AstroBench-40`** (20 Perseverance Jezero sites + 20 MSL Curiosity Gale Crater sites + `1.0 km × 1.0 km` Artemis III Shackleton Ridge)

---

## Highlights

### 1. Differentiable `0.25 m` Hapke Shape-from-Shading & Headless Cycles OptiX Rendering
* **Differentiable Photoclino-Inversion (`src/astrocompile/sim/hapke_sfs.py`)**: Jointly optimizes `0.25 m/px` micro-relief and spatially varying Hapke single-scattering albedo via `Mitsuba 3` `cuda_ad_rgb` `dr.backward` across **31 planetary sites** (`-47.2%` to `-76.2%` Mars OptiX L1 error reduction, mean `-64.6%`, `3.77 cm` mean `1 m` stereo drift, preserving `0.156–0.320 m` 3D TAR megaripples).
* **Headless Blender 4.2 LTS Cycles `OPTIX` (`src/astrocompile/sim/blender_cinema.py`)**: Compiles any `WorldSpec` + `0.25 m` SfS DTM + stitched `1.5 km`/`5 km` far-field horizon into seam-free `1920×1080` hero stills and `10 s 30 fps` H.264 flythrough MP4s featuring Voronoi-fractured angular rocks, Golombek 3–25 cm cobble scatter, wheel grouser tracks, grounded public-domain NASA 3D CAD rovers (`Perseverance`, `Curiosity`, `VIPER`, `Ingenuity`), and physically based Martian atmospheric scattering / Lunar vacuum skies.

### 2. Dual-Rover Mars Validation — Jezero Perseverance & Gale Crater MSL Curiosity (`AstroBench-40`)
* **Global Mars `100 m` Quantitative THEMIS Thermal Inertia (`src/astrocompile/data/themis_ti.py`)**: Streams USGS/ASU 32-bit Quantitative THEMIS TI (`10.1029/2005JE002583`) + MGS TES Bolometric Albedo (`10.1029/2000JE001370`) via `/vsicurl/` across **40/40 Mars sites (100% coverage)**.
* **Zero-Leakage Jezero Blind Test (`N = 10`, Perseverance)**: Single-shot cryptographic unseal (`chmod 700/600` + SHA-256 locked) achieves **`-54.6%` Wheel Slip MAE reduction** over base local VLM (`0.1243` vs. `0.2741`, `9/10` wins, Bootstrap $p = 0.0002$, Wilcoxon $p = 0.0098$) at `$0` external API cost via local `Qwen/Qwen4-35B-A3B`.
* **Zero-Shot Cross-Mission Gale Crater Benchmark (`N = 20`, MSL Curiosity, 3,700 km away)**: Frozen zero-peeking compilation cuts Slip MAE by **`-42.0%` vs. `Static Shadow-CV`** ($p = 0.0064$) and **`-32.4%` vs. `Bare DTM`** ($p = 0.0458$), detects **`7/9` (`77.8%`) real sand traps** (`F1 = 0.700`, `+22.5%` vs. hindsight `Best-Constant-Soil Oracle`, `+31.3%` vs. ablating TI & SfS), ranks **#1 in Roll $r = +0.671$**, and cuts Orbital L1 by **`-63.1%`** ($p < 10^{-4}$).
* **Multi-Fidelity Physics Verification**: Native CUDA `12.2` `Chrono::CRM` GPU SPH vs. `SCMTerrain` achieves Spearman $\rho = 1.0000$, regolith slip $r = 0.9973$, sinkage MAE `1.64 mm`, and `125.9×` SCM speedup; `MuJoCo MJX` `256`-env GPU rollout achieves `7,677.2 env-steps/s` in `626 MB` VRAM.

### 3. Artemis III `1.0 km × 1.0 km` Shackleton Ridge 708-Hour Mission Science
* **Multi-Scale Polar Twin (`src/astrocompile/data/lunar_science.py`)**: `1 km` LROC NAC (`2 m/px`, `369.7 m` relief) + `5 km` NASA PGDA LOLA `5 m` far-field PSR horizon (`1,066.7 m` relief) + **16-slice NASA PDS LRO Diviner** South Pole `240 m` temperatures (`60.4–271.4 K`, `H = 0.0837 m`, `RA = 1.12%`).
* **708-Hour Ray-Tracing & Coupled Routing (`lunar_mission_sim.py`, `run_lunar_mission_study.py`)**: `221.25M` OptiX rays independently validated against Diviner ($T_{\min}$ MAE `6.90 K`); discovers the **only VIPER battery-survivable corridor** (`353.2 h ≤ 354.4 h`, `+5.81%` SoC reserve, `-32.1%` p95 slip vs. shortest path, live `ChViper` SCM verified; synthetic traverse disclosed).

### 4. Interactive 3D Planetary Web Demo & Self-Contained Release Archives
* **Web Demo (`demo_app/`)**: Stitched full-horizon Three.js planetary viewport with official NASA `.glb` rovers, `0.25 m` SfS PBR normal maps, Voronoi-fractured rocks, Cycles 1080p swipe comparisons & MP4 theater, and an interactive **708-hour Lunar sun-time scrubber**.
* **Verified Public Archives**:
  * `release/astrocompile-1.0.0-code.tar.gz` — clean dual-licensed repository release (zero caches, raw blobs, or sealed GT payloads).
  * `dist/astrocompile-1.0.0-py3-none-any.whl` & `dist/astrocompile-1.0.0.tar.gz` — PEP-517 Python wheel & source distribution.
  * `paper/AstroCompile.pdf` (`<= 5.0 MB`) & `release/arxiv/astrocompile_arxiv_submission.tar.gz` — unified compact paper & clean-room verified arXiv upload tarball.
  * `release/astrocompile-1.0.0-paper-submission.zip` — 100% self-contained ArXiv / *Science Robotics* LaTeX + figures + PDF bundle, clean-room compile verified (`0` errors, `0` warnings).
  * `release/RELEASE_MANIFEST.json` — SHA-256 digests and verified member counts for both archives.

---

## Quick Verification

```bash
python scripts/package_release.py --test-cleanroom
python scripts/verify_release.py
```
