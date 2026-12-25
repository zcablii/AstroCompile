# Submission Reproducibility, Integrity & Ethics Checklist (`SUBMISSION_CHECKLIST.md`)

**Author**: Yuxuan Li, Nanyang Technological University (NTU), Singapore (`yuxuan.li.17@alumni.ucl.ac.uk`)  
**Target Venues**: *Science Robotics* / *Nature Astronomy* / CoRL / RSS / NeurIPS  
**Project**: **AstroCompile** & **`AstroBench-40`** (Jezero 20 + Gale Curiosity 20 + Artemis III `1 km` Shackleton)  
**Automated Verification**: `python scripts/verify_release.py` (9-gate strict audit) & `python scripts/package_release.py --test-cleanroom`

---

## 1. Data Availability, Global Coverage & Public-Domain Attribution

| Item | Status | Evidence / Exact Artifact |
| :--- | :---: | :--- |
| 100% open public-domain planetary data & NASA 3D CAD assets (zero proprietary imagery TOS risk) | **YES** | NASA PDS4 `mars2020_rover_places` (Rel. 17) & `msl_rover_places`, USGS/ASU `100 m` Quantitative THEMIS TI (`10.1029/2005JE002583`) & TES Albedo (`10.1029/2000JE001370`), USGS Jezero TRN & Gale Merged HiRISE/CTX COGs, CRISM MTRDR, LROC NAC `SHACKRDGE02`, NASA PGDA LOLA `5 m` South Pole DEM (`10.1016/j.pss.2020.105119`), NASA PDS LRO Diviner South Pole `240 m` PCP (`10.1029/2019JE006028`), `nasa/NASA-3D-Resources` GLBs. |
| Machine-readable upstream URLs, DOIs & live SHA-256 checksums | **YES** | [`DATA_PROVENANCE.json`](DATA_PROVENANCE.json) (all relative-path digests verified by `scripts/verify_release.py`). |
| Exact multi-mission sample sizes & spatial disjointness | **YES** | **Jezero (Perseverance)**: 8,440 VO steps -> 20 disjoint sites (`Sites 5–56` dev vs. `Sites 59–77` blind, **0 overlap**, 9 Navcam CAHVORE, 10 `1.5 km` CTX skirts). **Gale Crater (Curiosity, 3,700 km away)**: 32,672 VO steps -> **20 disjoint PDS sites** (`gale_01..20`, Sol `123..3919`, 700 VO steps, `1.4%..52.6%` slip, 9/20 hazards $\ge 20\%$, 16 real Navcam/Mastcam CAHVOR frames, 20 `1.5 km` skirts). **Global THEMIS TI**: **40/40 (100%)** Mars coverage. **Artemis III Lunar**: `1.0 km × 1.0 km` LROC NAC + `5.0 km` LOLA + 16-slice Diviner (`60.4–271.4 K`). |
| Missing/uncovered sensors & synthetic lunar traverse transparently disclosed (zero fabrication) | **YES** | Jezero `seg_09..20` outside CRISM swaths explicitly store `crism_product_id = null`, `coverage_frac = 0.0`, `NaN` arrays (resolved globally by 100% THEMIS TI). Bandfield (2011) cylindrical Diviner `dgdr_ra_128` cutoff at `80°S` is explicitly disclosed in `diviner_summary.json` (South Pole uses real `240 m` PDS `PCP_AVG_TBOL_POLS_240` + LROC `1.2 m` fusion). All Artemis III lunar routes carry `"is_ground_telemetry": false` and explicit synthetic-traverse disclosure. |

---

## 2. Cryptographic Zero-Leakage, Cross-Mission Rigor & Statistical Testing

| Item | Status | Evidence / Exact Measurement |
| :--- | :---: | :--- |
| Hard spatial split & cryptographic single-shot blind unseal on Jezero (`N = 10`) | **YES** | `blind_test_gt_sealed/` sealed (`chmod 700/600`, `11/11` SHA-256 `ae02f1be...`), evaluation-time frozen skill snapshot (`094ddc2a...`), `compiled_specs_sha256.json` (`40/40` compiled specs, `02f63fe0...`), `official_leaderboard.json` (`7ae05934...`): AstroCompile Slip MAE `0.1243 ± 0.0959` vs. Base Local VLM `0.2741` (`-54.6%`, `9/10` wins, 10k Bootstrap $p = 0.0002$, two-sided Wilcoxon $p = 0.0098$). |
| Frozen zero-peeking Cross-Mission Gale Curiosity (`N = 20`) anti-shortcut benchmark | **YES** | `orbital_physics_inversion.py` held 100% frozen (`059d001e...`) across all 20 Gale drives (`200` `ChCuriosity` SCM runs, `0` NaNs): Slip MAE `0.1161` (`-42.0%` vs. `Static Shadow-CV` $p=0.0064$, `-32.4%` vs. `Bare DTM` $p=0.0458$), Sand-Trap F1 **`0.700`** (`7/9 = 77.8%` recall vs. `4/9 = 44.4%` for hindsight `Best-Constant-Soil Oracle` F1 `0.571` & ablated `w/o TI & SfS` F1 `0.533`), AUC `0.808`, **#1 Roll $r = +0.671$**, Orbital L1 `-63.1%` (`20/20` wins, $p < 10^{-4}$). |
| Anti-reward-hacking physical bounds enforced | **YES** | `SOIL_PHYSICS_BOUNDS` in `src/astrocompile/schemas.py` locks all 6 Bekker-Wong/Janosi-Hanamoto parameters per unit to JPL/Wong (2010)/Heverly et al. (2013) ranges (aligned 1:1 with `paper/main.tex` and `paper/supplement.tex`). |

---

## 3. Multi-Engine Physics, Photorealism, Code & Manuscript Verification

| Item | Status | Evidence / Exact Artifact |
| :--- | :---: | :--- |
| Automated unit & integration test suite 100% green | **YES** | `pytest tests/ -v`: **26/26 passed** (bounds, zero-leakage, shadow inversion, TAR FFT, orbital inversion). |
| `0.25 m` Differentiable Inverse Hapke SfS verified across 31 sites | **YES** | **31/31 passed** (`-47.2%` to `-76.2%` Mars OptiX L1 drop, mean `-64.6%`, `3.77 cm` mean / `4.97 cm` max `1 m` stereo drift, `0.156–0.320 m` 3D TAR relief, `0` NaNs). |
| Dual-fidelity `Chrono::CRM` GPU SPH & `256`-env `MuJoCo MJX` | **YES** | Native CUDA `12.2` SPH vs. SCM: Spearman $\rho = 1.0000$, regolith slip $r = 0.9973$, sinkage $r = 0.9985$ (MAE `1.64 mm`), `125.9×` speedup. MJX: `7,677.2 env-steps/s`, `626 MB` VRAM, `0` NaNs. |
| Artemis III `1 km` 708h illumination ray-tracing + independent Diviner validation | **YES** | `221.25M` OptiX rays (`27.8 s`, `674 MB` VRAM, `0` NaNs); independent Diviner $T_{\min}$ MAE `6.90 K`; coupled AstroCompile corridor is the sole VIPER battery-survivable route (`353.2 h ≤ 354.4 h`, `+5.81%` SoC, `-32.1%` p95 slip, live `ChViper` SCM verified). |
| Self-contained LaTeX PDFs, SHA-256 macros & live-verified BibTeX | **YES** | `paper/main.pdf` & `paper/supplement.pdf` bound to `paper/generated_metrics.tex` (539 SHA-256 macros) & live-verified `paper/references.bib` (`53/53`, `unverified = 0`), `0` warnings, `0` `[?]`/`??`, clean-room compile tested from `release/astrocompile-1.0.0-paper-submission.zip`. |
| Clean dual-license release packaging & hygiene | **YES** | PolyForm-NC 1.0.0 (`LICENSE`) + CC BY-NC-SA 4.0 (`LICENSE-DATA`) + Commercial (`COMMERCIAL_LICENSE.md`) + `THIRD_PARTY_NOTICES.md`; unified `paper/AstroCompile.pdf` (`<= 5.0 MB`) & arXiv tarball; `scripts/package_release.py` clean-room verified; `scripts/verify_release.py` passes **9/9** (`0` CRLF, `0` leaked credentials, `0` hardcoded personal paths). |

---

## 4. Transparent Limitations & Ethics Statement

1. **Zero Human Subjects / PII / Dual-Use Harm**: All datasets are unmanned Mars and Lunar scientific missions.
2. **Honest Disclosure of Physical & Experimental Tradeoffs**:
   * **Gale `N = 20` zero-peeking Slip MAE vs. Hazard Detection**: On the 100% frozen 20-site Gale cohort, steep-grade overpredictions on `gale_13`/`gale_15` yield Slip MAE `0.1161` vs. the hindsight `Best-Constant-Soil Oracle` (`0.1031`, $p=0.5680$), whereas full AstroCompile substantially outperforms constant soil on **sand-trap hazard detection** (`7/9` vs. `4/9` recall, F1 `0.700` vs. `0.571`) and **photometric fidelity** (`-63.1%` L1, $p<10^{-4}$). No parameters were retuned on Gale.
   * **Jezero Blind `seg_13` & Macro-Scarp Pruning**: One path-boulder rollover on unseen `seg_13` (`90.0°` sentinel) skewed mean Pitch RMSE despite AstroCompile winning Pitch RMSE on 7/10 sites; conservative `>4.9 m` scarp-shadow pruning traded raw orbital shadow IoU (`0.0860` vs. `0.1640`) for `-54.6%` real slip error reduction.
   * **SCM Shear-Band Saturation in Very Loose TARs**: GPU SPH revealed semi-empirical SCM underpredicts extreme bulldozing slip in loose TAR sand (`34.8%` vs. `68.5%`), motivating our two-tier SCM + `Chrono::CRM` architecture.
   * **Lunar South Pole Traverse Provenance**: All Artemis III Shackleton routes are explicitly disclosed as synthetic mission-planning traverses (`"is_ground_telemetry": false`) over real NASA LROC/LOLA/Diviner orbital data.
