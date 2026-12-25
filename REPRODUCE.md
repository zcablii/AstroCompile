# Deterministic Reproduction Guide (`REPRODUCE.md`)

This guide provides exact, end-to-end commands to reproduce every benchmark dataset, `0.25 m` differentiable Hapke Shape-from-Shading run, zero-leakage Jezero blind evaluation, 20-site Gale Crater MSL Curiosity cross-mission study, dual-fidelity `Chrono::CRM` GPU SPH cross-check, `256`-environment `MuJoCo MJX` export, `1 km × 1 km` Artemis III Shackleton 708-hour illumination and coupled routing simulation, headless Blender 4.2 Cycles OptiX renders, interactive 3D Web Demo, publication figures, LaTeX PDFs, and release archives in **AstroCompile**.

---

## 0. Hardware & Environment Prerequisites

* **Primary Physics, Ray-Tracing & Rendering Workstation**: Linux x86_64 (Ubuntu 22.04+, `glibc >= 2.35`), an **NVIDIA L40 (46 GB)** or comparable OptiX-capable Ada/Ampere GPU (CUDA `12.2`, `libnvoptix.so.1`), and multi-core x86_64 CPU.
* **Local Open-Weight VLM Server** (`$0` external API cost): Two **NVIDIA RTX 3090 (24 GB)** GPUs (or any `>= 26 GB` VRAM GPU host) serving `Qwen/Qwen4-35B-A3B` (`UD-Q4_K_M` + `mmproj-F16`) via an OpenAI-compatible HTTP endpoint (`ASTROCOMPILE_VLM_URL`, defaulting to `http://127.0.0.1:8091/v1`).
* **Optional Environment Variables** (resolved by `src/astrocompile/paths.py`):
  ```bash
  export ASTROCOMPILE_ROOT="$(pwd)"
  export ASTROCOMPILE_VLM_URL="http://127.0.0.1:8091/v1"
  export ASTROCOMPILE_VLM_MODEL="Qwen/Qwen4-35B-A3B"
  export ASTROCOMPILE_VLM_API_KEY="local-qwen4"
  ```

---

## 1. Install Environment & Verify Unit Tests

```bash
cd "$ASTROCOMPILE_ROOT"
conda env create -f environments/astrocompile.yml
conda activate astrocompile
pip install --no-deps -e .

# Verify all 26 core unit & integration tests (bounds, zero-leakage, shadow inversion, TAR FFT, orbital inversion)
pytest tests/ -v
```

---

## 2. Build Complete `AstroBench-40` Planetary Datasets (100% HTTP Range-Read)

```bash
# 2a. 20-site Jezero-Twin-Bench (HiRISE 1 m DTM / 0.25 m Ortho, 6-band CRISM, 9 Navcam CAHVORE, chmod 700/600 blind seal)
python scripts/prepare_jezero_benchmark.py --skip-existing-tiles

# 2b. Global Mars 100 m Quantitative THEMIS Thermal Inertia + MGS TES Albedo (all 20 Jezero sites)
python -m astrocompile.data.themis_ti --sites-root data/bench_sites --glob "seg_*"

# 2c. 20-site NASA MSL Curiosity Gale Crater Benchmark (32,672 VO steps -> 20 disjoint sites,
#     150 m HiRISE 1 m DTM / 0.25 m Ortho, 1.5 km far-field skirts, THEMIS TI, 16 Navcam/Mastcam CAHVOR frames)
python scripts/prepare_gale_benchmark.py --skip-existing-tiles

# 2d. Artemis III 1.0 km x 1.0 km Shackleton LROC NAC + 5.0 km LOLA 5 m far-field DEM + 16-slice NASA PDS Diviner
python -m astrocompile.data.lunar_science --lunar-dir data/lunar_shackleton

# 2e. Official public-domain NASA 3D GLB rovers (Perseverance, Curiosity, VIPER, Ingenuity -> data/assets_3d/)
python scripts/prepare_rover_assets.py
```

---

## 3. Launch Local Open-Weight VLM (`Qwen/Qwen4-35B-A3B`)

Start an OpenAI-compatible `llama.cpp` server hosting `Qwen/Qwen4-35B-A3B`:

```bash
bash scripts/serve_local_vlm.sh start
curl -s "${ASTROCOMPILE_VLM_URL%/v1}/health"   # Expected: {"status":"ok"}
```

---

## 4. Differentiable `0.25 m` Hapke Shape-from-Shading & Headless Blender Cycles OptiX

```bash
# 4a. Differentiable 0.25 m Hapke SfS across all 31 sites (10 Jezero dev + 20 Gale + Lunar Shackleton)
python scripts/run_hapke_sfs.py \
  --sites seg_01 seg_02 seg_03 seg_04 seg_05 seg_06 seg_07 seg_08 seg_09 seg_10 \
    lunar_shackleton \
    data/gale_curiosity/sites/gale_01 data/gale_curiosity/sites/gale_02 \
    data/gale_curiosity/sites/gale_03 data/gale_curiosity/sites/gale_04 \
    data/gale_curiosity/sites/gale_05 data/gale_curiosity/sites/gale_06 \
    data/gale_curiosity/sites/gale_07 data/gale_curiosity/sites/gale_08 \
    data/gale_curiosity/sites/gale_09 data/gale_curiosity/sites/gale_10 \
    data/gale_curiosity/sites/gale_11 data/gale_curiosity/sites/gale_12 \
    data/gale_curiosity/sites/gale_13 data/gale_curiosity/sites/gale_14 \
    data/gale_curiosity/sites/gale_15 data/gale_curiosity/sites/gale_16 \
    data/gale_curiosity/sites/gale_17 data/gale_curiosity/sites/gale_18 \
    data/gale_curiosity/sites/gale_19 data/gale_curiosity/sites/gale_20

# 4b. Headless Blender 4.2 LTS Cycles OptiX 1080p hero stills, NASA comparisons & 10s 30fps MP4s
python scripts/render_cycles_cinema.py --still-spp 96 --video-spp 32
```

---

## 5. Dual-Rover Mars Benchmarks, Dual-Fidelity GPU SPH & `MuJoCo MJX`

```bash
# 5a. Zero-leakage orbital-only compilation of Jezero blind sites (seg_11..20 x 4 arms) + SHA-256 lock
python scripts/compile_mars_worlds.py --max-iters 3 --lock-manifest

# 5b. Single-shot cryptographic unseal evaluation on Jezero blind test (dry-run first)
python scripts/eval_jezero_blind.py --dry-run
python scripts/eval_jezero_blind.py --unseal-audit-token <AUDIT_TOKEN> --workers 8

# 5c. Frozen zero-peeking 5-arm Cross-Mission Gale Crater Curiosity evaluation (N=20, ChCuriosity)
python scripts/eval_gale_cross_mission.py \
  --benchmark gale_curiosity \
  --vlm-base-url "$ASTROCOMPILE_VLM_URL" \
  --vlm-iters 2 --workers 6

# 5d. Native CUDA 12.2 Chrono::CRM GPU SPH vs. SCM verification & 256-env MuJoCo MJX benchmark
bash scripts/build_chrono_crm.sh   # skip if native Chrono::CRM is already built
python scripts/verify_crm_sph.py --max-gpus 3
python scripts/benchmark_mujoco_mjx.py --num-envs 256 --num-steps 200
```

---

## 6. Artemis III `1 km` Shackleton 708-Hour Ray-Tracing & Coupled Mission Study

```bash
# 6a. 708-hour hourly synodic solar illumination & thermal ray-tracing (221.25M OptiX rays)
python scripts/run_lunar_708h_sim.py \
  --lunar-dir data/lunar_shackleton \
  --eval-grid-size 250 --num-hours 708

# 6b. Coupled Illumination x Thermal x Low-Gravity Terramechanics route optimization & ChViper check
python scripts/run_lunar_mission_study.py --lunar-data-dir data/lunar_shackleton
```

---

## 7. Publication Figures, Interactive Web Demo, LaTeX PDFs & Release Verification

```bash
# 7a. Generate all 10 self-contained 300-DPI publication figures into paper/figures/
python scripts/generate_figures.py

# 7b. Rebuild & serve the interactive 3D Web Demo
python demo_app/build_showcase_bundle.py
python demo_app/server.py --port 8765

# 7c. Build SHA-256 provenance macros & compile unified AstroCompile.pdf (<= 5 MB) + split journal PDFs
python paper/build_macros.py
cd paper
latexmk -pdf -g -interaction=nonstopmode -halt-on-error astrocompile_full.tex
latexmk -pdf -g -interaction=nonstopmode -halt-on-error main.tex
latexmk -pdf -g -interaction=nonstopmode -halt-on-error supplement.tex
cd ..

# 7d. Build PyPI wheel/sdist, package clean code & paper archives (incl. clean-room test), and run 9-gate audit
python -c "import setuptools.build_meta as m; m.build_wheel('dist'); m.build_sdist('dist')"
python scripts/package_release.py --test-cleanroom
python scripts/verify_release.py
```

All 9 gates in `scripts/verify_release.py` must exit `0` with `OVERALL: PASS (9 PASS, 0 PENDING, 0 FAIL)`.
