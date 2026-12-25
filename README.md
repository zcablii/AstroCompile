<div align="center">

# 🪐 AstroCompile

### Compiling Orbital Satellite Remote Sensing into Photorealistic, Terramechanics-Verified Mars & Moon Worlds

**Yuxuan Li** · Nanyang Technological University (NTU), Singapore

[![Live 3D Demo](https://img.shields.io/badge/🌐_Live_3D_Demo-zcablii.github.io%2FAstroCompile-0ea5e9?style=for-the-badge)](https://zcablii.github.io/AstroCompile/)
[![HF Space](https://img.shields.io/badge/🤗_Interactive_Space-GreatBird%2FAstroCompile-f59e0b?style=for-the-badge)](https://huggingface.co/spaces/GreatBird/AstroCompile)
[![HF Dataset](https://img.shields.io/badge/📊_Dataset-AstroCompile--Bench-10b981?style=for-the-badge)](https://huggingface.co/datasets/GreatBird/AstroCompile-Bench)
[![Full Paper PDF](https://img.shields.io/badge/📄_Full_Paper_PDF-%3C5_MB-ef4444?style=for-the-badge)](https://zcablii.github.io/AstroCompile/AstroCompile.pdf)

[![Code License: PolyForm-NC 1.0.0](https://img.shields.io/badge/Code-PolyForm--NC_1.0.0-6366f1.svg)](LICENSE)
[![Data License: CC BY-NC-SA 4.0](https://img.shields.io/badge/Data-CC_BY--NC--SA_4.0-8b5cf6.svg)](LICENSE-DATA)
[![Commercial License](https://img.shields.io/badge/Commercial_License-Available-f97316.svg)](COMMERCIAL_LICENSE.md)
[![Data: NASA/USGS Public Domain](https://img.shields.io/badge/Upstream_Data-100%25_NASA%2FUSGS_Public_Domain-22c55e.svg)](THIRD_PARTY_NOTICES.md)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776ab.svg)](pyproject.toml)

<br/>

<img src="docs/assets/astrocompile_hero_teaser.gif" alt="AstroCompile Mars Jezero, Gale Crater & Artemis III Lunar Shackleton Hero Teaser" width="94%"/>

<p><em><strong>Zero ground calibration. Zero external API cost.</strong> From 100% public-domain NASA &amp; USGS orbital remote sensing directly to <code>0.25 m</code> differentiable Hapke Shape-from-Shading micro-relief, headless Cycles OptiX photorealism, and multi-engine drivable rover physics (<code>PyChrono SCM</code>, CUDA <code>Chrono::CRM</code> GPU SPH, and <code>256</code>-env <code>MuJoCo MJX</code>).</em></p>

</div>

---

## Why AstroCompile?

Modern planetary robotics faces a fundamental sim-to-real bottleneck: **orbital satellites image entire worlds, yet rovers get trapped by decimeter-scale sand ripples, loose regolith shear bands, and hidden polar shadows invisible in standard `1–5 m` DTMs.** Hand-authoring photorealistic, physically calibrated planetary terrains takes weeks per site and does not generalize across landing ellipses.

**AstroCompile** is a closed-loop **Planetary World Compiler** paired with **`AstroBench-40`**—a 40-site dual-rover Mars benchmark (20 Mars 2020 *Perseverance* drives in Jezero Crater + 20 MSL *Curiosity* drives in Gale Crater **3,700 km away**) and a **`1.0 km × 1.0 km` Artemis III Shackleton Ridge** 708-hour Lunar South Pole twin:

* **🛰️ 100% Orbital-Only Input**: Streams public-domain HiRISE (`0.25 m` ortho / `1 m` DTM), CTX (`20 m` far-field), global `100 m` Quantitative THEMIS Thermal Inertia, CRISM `18 m` mineral cubes, LROC NAC stereo DTMs, LOLA `5 m` South Pole topography, and 16-slice LRO Diviner radiometry via HTTP Range-Read.
* **🔬 Differentiable `0.25 m` Hapke Shape-from-Shading**: Jointly recovers sub-meter dune & rock micro-relief and spatially varying Hapke albedo with `Mitsuba 3` `cuda_ad_rgb` (`-64.6%` mean Mars OptiX L1 error, `3.77 cm` stereo drift across **31/31** sites).
* **🤖 Autonomous Local VLM Compilation (`$0` API Cost)**: Distills orbital-physics inversion skills into a locally served `Qwen/Qwen4-35B-A3B` agent harness, cutting blind-test Mars wheel-slip MAE by **`-54.6%`** (`9/10` wins, $p = 0.0002$) under strict cryptographic single-shot unsealing.
* **⚙️ Multi-Fidelity Drivable Export**: Compiles a single typed `WorldSpec` IR into `PyChrono` `SCMTerrain` (`ChCuriosity` / `ChViper`), native CUDA `Chrono::CRM` GPU SPH ($\rho = 1.0000$, `125.9×` SCM speedup), `256`-env `MuJoCo MJX` (`7,677.2 env-steps/s` in `626 MB` VRAM), headless `Blender 4.2` Cycles `OPTIX` 1080p cinema renders, and a zero-backend **Three.js Interactive 3D Lab**.

<p align="center">
  <img src="paper/figures/fig1_cinema_gallery.png" alt="Real NASA Navcam vs AstroCompile Cycles OptiX Multi-World Photorealism Gallery" width="96%"/>
</p>
<p align="center"><em>Multi-world orbital-to-drivable gallery across Jezero Crater (Perseverance), Gale Crater (Curiosity), and the Artemis III Shackleton–de Gerlache Connecting Ridge (VIPER): matched real NASA rover imagery vs. AstroCompile Cycles OptiX renders, 0.25 m differentiable Hapke SfS micro-relief, Voronoi-fractured angular rocks, Golombek cobble scatter, and grounded official public-domain NASA 3D CAD rovers.</em></p>

---

## Verified Benchmark Highlights (`AstroBench-40`)

### 1. Zero-Leakage Jezero Crater Blind Test (`N = 10` Perseverance Drives, `seg_11..seg_20`)

All 10 blind-test drives lie on the steep, zero-CRISM (`coverage_frac = 0.0`) Jezero Western Rim across 6 spatially disjoint Perseverance sites (`Sites 59–63, 77`, zero overlap with development `Sites 5–56`). Ground truth was cryptographically sealed (`chmod 700/600` + SHA-256 manifest `ae02f1be...`) prior to compilation (`40/40` pre-unseal compiled blind specs `02f63fe0...`) and unsealed exactly once (`official_leaderboard.json` `7ae05934...`).

| Method | $N$ | Wheel Slip MAE $\downarrow$ (mean $\pm$ std) | Median Slip MAE $\downarrow$ | Paired Significance vs. AstroCompile (10k Boot / Wilcox) | Pitch $r$ $\uparrow$ | NaNs |
| :--- | :-: | :---: | :---: | :---: | :---: | :-: |
| **`Bare DTM`** | 10 | `0.2554 ± 0.1519` | `0.2146` | `-51.3%` (`9/10` wins, $p = 0.0046$ / $0.0273$) | `+0.309` | 0 |
| **`Static Shadow-CV`** | 10 | `0.2670 ± 0.1500` | `0.2146` | `-53.4%` (`9/10` wins, $p = 0.0004$ / $0.0098$) | `+0.225` | 0 |
| **`Base Local VLM`** (`Qwen4-35B-A3B`) | 10 | `0.2741 ± 0.1603` | `0.2146` | `-54.6%` (`9/10` wins, $p = 0.0002$ / $0.0098$) | `+0.273` | 0 |
| **`AstroCompile`** (`Qwen4` + Frozen Skills) | 10 | **`0.1243 ± 0.0959`** | **`0.0946`** | **#1 (`-54.6%` vs. Base VLM, `$0` API)** | **`+0.335`** | **0** |

### 2. Zero-Shot Cross-Mission Validation — Gale Crater MSL Curiosity (`N = 20`, 3,700 km Away)

Evaluating frozen, zero-peeking **AstroCompile** (fusing global `100 m` Quantitative THEMIS Thermal Inertia `372.0–663.7 tiu` + `0.25 m` Differentiable Hapke SfS + local `Qwen4-35B-A3B` on **`PyChrono ChCuriosity`**) across **20 disjoint MSL Curiosity PDS sites** (`gale_01..gale_20`, Sol `123..3919`, 700 real VO steps, `1.4%..52.6%` slip, `9/20` sand-trap hazards $\ge 20\%$, 16 real Navcam/Mastcam CAHVOR frames):

| Method | $N$ | Slip MAE $\downarrow$ (mean $\pm$ std) | Sand-Trap F1 ($\ge 20\%$) $\uparrow$ | Trap Recall $\uparrow$ | Trap AUC $\uparrow$ | Roll $r$ $\uparrow$ | Orbital L1 $\downarrow$ | NaNs |
| :--- | :-: | :---: | :---: | :---: | :---: | :---: | :---: | :-: |
| **`Bare DTM`** | 20 | `0.1717 ± 0.1695` | `0.261` | `3/9` (`33.3%`) | `0.414` | `+0.606` | `0.1584` | 0 |
| **`Static Shadow-CV`** | 20 | `0.2001 ± 0.1456` | `0.261` | `3/9` (`33.3%`) | `0.495` | `+0.558` | `0.1584` | 0 |
| **`Best-Constant-Soil Oracle`** *(hindsight ceiling)* | 20 | **`0.1031 ± 0.0964`** | `0.571` | `4/9` (`44.4%`) | `0.758` | `+0.656` | `0.1584` | 0 |
| **`AstroCompile (w/o TI & SfS)`** | 20 | `0.1111 ± 0.0977` | `0.533` | `4/9` (`44.4%`) | `0.768` | `+0.627` | `0.1584` | 0 |
| **`AstroCompile` (Full TI + SfS + VLM)** | 20 | `0.1161 ± 0.1097`* | **`0.700`** (`+31.3%` vs. w/o TI/SfS) | **`7/9` (`77.8%`)** | **`0.808`** | **`+0.671`** | **`0.0585` (`-63.1%`)** | **0** |

> **\*Honest Zero-Peeking Transfer Note**: Without any retuning on Gale Crater, full AstroCompile cuts Slip MAE by **`-42.0%` vs. `Static Shadow-CV`** ($p = 0.0064$) and **`-32.4%` vs. `Bare DTM`** ($p = 0.0458$, `13/20` wins against both). A hindsight constant-soil oracle achieves lower mean Slip MAE (`0.1031`) by assuming uniformly stiff ground, but misses **5 of 9 real sand traps** (`44.4%` recall, F1 `0.571`). Full AstroCompile detects **`7/9` (`77.8%`) real traps** (**`+22.5%` F1 vs. hindsight constant oracle**, **`+31.3%` F1 vs. ablating TI & SfS**), ranks **#1 in Roll $r = +0.671$**, and cuts **Orbital Photometric L1 by `-63.1%`** (`20/20` wins, $p < 10^{-4}$).

### 3. `0.25 m` Differentiable SfS, Artemis III `1 km` 708h Lunar Science, GPU SPH & `MuJoCo MJX`

| Subsystem / Benchmark | Verified Quantitative Result | Hardware / Notes |
| :--- | :--- | :--- |
| **`0.25 m` Differentiable Hapke SfS (`31/31` sites)** | `Mitsuba 3` `cuda_ad_rgb` `dr.backward` `4×` upsampling: **OptiX L1 `-47.2%` to `-76.2%` (mean `-64.6%`)** on Mars (`31/31` passed), `1 m` stereo drift `3.77 cm` mean (`4.97 cm` max), preserves `0.156–0.320 m` 3D TAR megaripples | Single NVIDIA L40 (46 GB) GPU (`1.1–2.0 s/site`, `<806 MB` VRAM) |
| **Artemis III `1 km` Shackleton + 708h Synodic Sim** | `221.25M` `Mitsuba 3` OptiX rays across `1 km` LROC NAC (`2 m/px`, `369.7 m` relief) + `5 km` LOLA far-field (`1,066.7 m` relief) + **16-slice NASA PDS Diviner** (`60.4–271.4 K`, `H = 0.0837 m`, `RA = 1.12%`); independent Diviner $T_{\min}$ validation MAE **`6.90 K`**; coupled planner discovers the **sole VIPER battery-survivable corridor** (`353.2 h ≤ 354.4 h`, `+5.81%` SoC reserve, `-32.1%` p95 slip vs. shortest path, live `ChViper` verified, `0` NaNs) *(synthetic traverse disclosed)* | Single NVIDIA L40 GPU (`27.8 s` total, `674 MB` VRAM) |
| **Dual-Fidelity `Chrono::CRM` GPU SPH vs. SCM** | 6 Mars strips (`7,130` SPH particles): **Spearman $\rho = 1.0000$**, regolith slip **$r = 0.9973$**, sinkage **$r = 0.9985$ (MAE `1.64 mm`)**, **`125.9×`** SCM speedup; captures loose TAR shear-band slip (`68.5%` SPH vs. `34.8%` SCM) | Native CUDA `12.2` `Chrono 9.0.1` (`0` NaNs) |
| **`MuJoCo MJX` 256-Env GPU RL Export** (`seg_03`) | **`7,677.2 env-steps/s`** (`76.8×` aggregate realtime), **`626 MB`** VRAM, `0` NaNs | Single NVIDIA L40 GPU (`JAX 0.4.35`, `MuJoCo 3.3.7`) |

---

## Quickstart

### 1. Try the Zero-Backend Interactive 3D Planetary Lab Online
No GPU or install required — launch directly in your browser:
* **Product Site & Interactive 3D Lab**: [https://zcablii.github.io/AstroCompile/](https://zcablii.github.io/AstroCompile/)
* **Hugging Face Space**: [https://huggingface.co/spaces/GreatBird/AstroCompile](https://huggingface.co/spaces/GreatBird/AstroCompile)
* **Full Unified Paper PDF (< 5 MB)**: [https://zcablii.github.io/AstroCompile/AstroCompile.pdf](https://zcablii.github.io/AstroCompile/AstroCompile.pdf)

### 2. Install the Python Package (`pip` or Conda)

```bash
# Option A: Full reproducible Conda + CUDA environment (recommended for PyChrono / Mitsuba 3 / MJX)
git clone https://github.com/zcablii/AstroCompile.git
cd AstroCompile
conda env create -f environments/astrocompile.yml
conda activate astrocompile
pip install --no-deps -e .
pytest tests/ -v

# Option B: Install directly from wheel / PyPI (noncommercial research use)
pip install astrocompile
```

### 3. Run the Local Interactive 3D Demo & Automated Release Verifier

```bash
# Serve the interactive 3D planetary workbench locally (works statically too!)
python demo_app/server.py --port 8765
# Open http://localhost:8765

# Verify unit tests, cryptographic anchors, paper PDFs, provenance & zero-leak hygiene
python scripts/verify_release.py
```

For full step-by-step deterministic reproduction of all 40 Mars sites, `1 km` Artemis III Shackleton, `0.25 m` SfS, headless Blender Cycles OptiX cinema renders, Gale `N = 20`, 708-hour lunar routing, publication figures, and Paper LaTeX builds, see [`REPRODUCE.md`](REPRODUCE.md), [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md), and [`docs/BENCHMARK_PROTOCOL.md`](docs/BENCHMARK_PROTOCOL.md).

---

## Repository Layout

```text
AstroCompile/
├── LICENSE                                # PolyForm Noncommercial License 1.0.0 (Code)
├── LICENSE-DATA                           # CC BY-NC-SA 4.0 (Datasets, Benchmarks & Renders)
├── COMMERCIAL_LICENSE.md                  # Paid Commercial / Enterprise / OEM Licensing Terms
├── THIRD_PARTY_NOTICES.md                 # Public-Domain NASA/USGS Data & Upstream OSS Notices
├── CITATION.cff                           # Machine-readable academic citation metadata
├── .zenodo.json                           # Zenodo DOI archival metadata
├── SECURITY.md                            # Security disclosure & integrity architecture
├── README.md                              # Project homepage, verified benchmarks & quickstart
├── REPRODUCE.md                           # Deterministic end-to-end reproduction guide
├── DATA_PROVENANCE.json                   # Upstream public URLs/DOIs + live SHA-256 ledger
├── SUBMISSION_CHECKLIST.md                # Journal & conference reproducibility checklist
├── pyproject.toml                         # PEP-517 src-layout Python package configuration
├── environments/astrocompile.yml          # Reproducible Conda + pip specification
├── docs/
│   ├── ARCHITECTURE.md                    # Multi-engine IR & orbital compilation architecture
│   ├── BENCHMARK_PROTOCOL.md              # AstroBench-40 splits, zero-leakage & stats protocol
│   └── assets/                            # Hero teaser GIF & social preview card
├── src/astrocompile/
│   ├── paths.py                           # Environment-configurable relative root & VLM endpoints
│   ├── schemas.py                         # Pydantic v2 WorldSpec, WorldPatch, JPL bounds, BlindSplitGuard
│   ├── data/                              # Public-domain NASA/USGS/ASU/UCLA/WUSTL loaders
│   ├── sdk/                               # Shadow inversion, 2D FFT TAR, JPL terramechanics, WorldBuilder
│   ├── sim/                               # PyChrono SCM, Mitsuba 3 Hapke, 0.25m SfS, Cycles, MJX, 708h Lunar
│   ├── agents/                            # OpenAI-compatible local VLM Geo-Critic & Harness Evolver
│   └── skills/                            # Base primitives, frozen Jezero skills & TI+SfS orbital inversion
├── scripts/                               # Benchmark, SfS, Cycles, SPH, MJX, figure & release CLIs
├── demo_app/                              # Zero-backend Three.js 3D lab & product website
├── paper/                                 # Unified AstroCompile.pdf (<=5 MB), split LaTeX, macros & figures
├── release/                               # Verified code tarball, paper submission ZIP & arXiv bundle
└── tests/                                 # 26 unit & integration tests (bounds, zero-leakage, SfS/TI, TAR)
```

---

## Citation

If you use **AstroCompile**, **`AstroBench-40`**, or our differentiable Hapke SfS / orbital terramechanics benchmarks in academic work, please cite:

```bibtex
@article{li2026astrocompile,
  title       = {AstroCompile: Compiling Orbital Planetary Remote Sensing into Photorealistic, Terramechanics-Verified Drivable Worlds},
  author      = {Li, Yuxuan},
  institution = {Nanyang Technological University (NTU), Singapore},
  year        = {2026},
  url         = {https://github.com/zcablii/AstroCompile},
  note        = {Interactive 3D Demo: https://zcablii.github.io/AstroCompile/ | Dataset: https://huggingface.co/datasets/GreatBird/AstroCompile-Bench}
}
```

Machine-readable citation metadata is also provided in [`CITATION.cff`](CITATION.cff).

---

## License & Commercial Use

**AstroCompile** is dual-licensed by **Yuxuan Li (Nanyang Technological University, Singapore)**:

* **Academic, Research & Personal Noncommercial Use (100% Free)**:
  * **Source Code**: **[PolyForm Noncommercial License 1.0.0](LICENSE)**
  * **Benchmarks, Datasets, Evolved Skills & Cinema Renders**: **[CC BY-NC-SA 4.0](LICENSE-DATA)**
* **Commercial & Enterprise Use (Paid License Required)**:
  * Any commercial or enterprise use—including internal aerospace/robotics/autonomy R&D, commercial AI/VLM/RL model training or evaluation, SaaS/cloud simulation services, or commercial redistribution—requires a separate **Commercial License**.
  * See **[`COMMERCIAL_LICENSE.md`](COMMERCIAL_LICENSE.md)** or email **[yuxuan.li.17@alumni.ucl.ac.uk](mailto:yuxuan.li.17@alumni.ucl.ac.uk)** for Evaluation, Enterprise Internal R&D, and OEM/SaaS licensing.
* **Upstream Planetary Data & 3D Assets (100% Public Domain)**:
  * All NASA PDS4 telemetry, USGS/ASU THEMIS/HiRISE/CTX mosaics, MRO CRISM cubes, LRO LROC/LOLA/Diviner datasets, and NASA 3D rover CAD models (`Perseverance`, `Curiosity`, `VIPER`, `Ingenuity`) remain in the **Public Domain**. Complete attribution and SHA-256 provenance are documented in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) and [`DATA_PROVENANCE.json`](DATA_PROVENANCE.json).
