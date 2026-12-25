# Third-Party Notices & Public-Domain Planetary Data Attribution

**AstroCompile** integrates public-domain planetary remote sensing, telemetry, and 3D spacecraft CAD assets alongside open-source simulation, rendering, and machine learning software. AstroCompile's original code (`LICENSE`), datasets/renders (`LICENSE-DATA`), and commercial licensing terms (`COMMERCIAL_LICENSE.md`) do not alter the licensing of any upstream third-party component listed below.

---

## 1. Public-Domain Planetary Data & 3D Spacecraft Assets

All orbital remote sensing observations, rover telemetry archives, and NASA 3D rover CAD models used in **`AstroBench-40`** are **100% Public Domain** products of U.S. government agencies and affiliated NASA Planetary Data System (PDS) nodes:

| Dataset / Asset | Provider & Attribution | Citation / Identifier | License |
| :--- | :--- | :--- | :--- |
| **Mars 2020 Perseverance Rover PLACES (Release 17)** | NASA / JPL-Caltech & WUSTL PDS Geosciences Node | `urn:nasa:pds:mars2020_rover_places` | Public Domain (NASA PDS) |
| **Mars 2020 Perseverance Navcam RDR & CAHVORE Models** | NASA / JPL-Caltech & PDS Cartography & Imaging Sciences Node | `mars.nasa.gov/api/v1/raw_image_items/` | Public Domain (NASA PDS) |
| **MSL Curiosity Rover PLACES & Navcam/Mastcam RDR** | NASA / JPL-Caltech & PDS Cartography & Imaging Sciences Node | `urn:nasa:pds:msl_rover_places` | Public Domain (NASA PDS) |
| **Mars Odyssey THEMIS Quantitative Global Thermal Inertia Mosaic (100 m/px)** | USGS Astrogeology Science Center & Arizona State University | Fergason et al. (2006), DOI `10.1029/2005JE002583` | Public Domain (USGS / NASA PDS) |
| **MGS TES Global Bolometric Albedo Mosaic (7.41 km/px)** | USGS Astrogeology Science Center & Arizona State University | Christensen et al. (2001), DOI `10.1029/2000JE001370` | Public Domain (USGS / NASA PDS) |
| **Mars 2020 TRN Jezero HiRISE (1 m DTM, 0.25 m Ortho) & CTX (20 m DTM)** | USGS Astrogeology Science Center & University of Arizona HiRISE Team | `ESP_045994_1985`, `JEZ_ctx_B_soc_008` | Public Domain (USGS / NASA PDS) |
| **MSL Gale Crater Merged 1 m DEM & 0.25 m Orthophoto Mosaics** | USGS Astrogeology Science Center & University of Arizona HiRISE Team | `MSL_Gale_DEM_Mosaic_1m_v3`, `PSP_009650_1755`, `ESP_023957_1755` | Public Domain (USGS / NASA PDS) |
| **MRO CRISM MTRDR Hyperspectral Summary Products (18 m/px)** | Johns Hopkins University Applied Physics Laboratory & WUSTL PDS | `FRT00005C5E`, `FRT000047A3`, `HRL000040FF` | Public Domain (NASA PDS) |
| **LRO LROC NAC Stereo DTM & Orthophoto (`SHACKRDGE02`)** | NASA / GSFC & Arizona State University LROC Team | `LRO-L-LROC-5-RDR-V1.0` (`M139797542LE`) | Public Domain (NASA PDS) |
| **LRO LOLA South Pole 5 m/px Polar Stereographic DEM (`ldem_87s_5mpp`)** | NASA GSFC Planetary Geodesy Data Archive (PGDA) | Barker et al. (2021), DOI `10.1016/j.pss.2020.105119` | Public Domain (NASA GSFC) |
| **LRO Diviner Lunar Radiometer South Pole 240 m Polar Cumulative Products** | UCLA Diviner Science Team & WUSTL PDS Geosciences Node | Williams et al. (2019), DOI `10.1029/2019JE006028`; Hayne et al. (2017), DOI `10.1002/2017JE005387` | Public Domain (NASA PDS) |
| **Official NASA 3D Rover CAD Models (`Perseverance`, `Curiosity`, `VIPER`, `Ingenuity`)** | NASA `NASA-3D-Resources`, NASA Ames Research Center & Project Chrono | `https://github.com/nasa/NASA-3D-Resources` | Public Domain (NASA) |

Complete machine-readable upstream URLs, DOIs, and live SHA-256 verification digests are published in [`DATA_PROVENANCE.json`](DATA_PROVENANCE.json).

---

## 2. Upstream Open-Source Software & Foundation Models

AstroCompile invokes or builds upon the following third-party open-source packages and open-weight models, each remaining subject to its original license:

| Component | Upstream Project / Authors | Upstream License | Role in AstroCompile |
| :--- | :--- | :--- | :--- |
| **Project Chrono / PyChrono 9.0.1** (SCM & CUDA `Chrono::CRM` SPH) | Project Chrono Developers (UW-Madison / UParma) | BSD-3-Clause | Multi-body rover dynamics (`ChCuriosity`, `ChViper`, `SCMTerrain`) and GPU SPH cross-validation |
| **Mitsuba 3 & Dr.Jit** | Realistic Graphics Lab, EPFL | BSD-3-Clause | Differentiable `0.25 m` Hapke Shape-from-Shading (`cuda_ad_rgb`) and 708-hour OptiX solar ray-tracing |
| **MuJoCo & MuJoCo MJX** | Google DeepMind | Apache-2.0 | 256-environment GPU-accelerated reinforcement learning physics export |
| **Blender 4.2 LTS (Cycles OPTIX)** | Blender Foundation | GPL-3.0-or-later | Invoked out-of-process via headless CLI subprocess for photorealistic cinema stills & flythrough renders |
| **Qwen/Qwen4-35B-A3B** (and `llama.cpp`) | Alibaba Qwen Team / `llama.cpp` Contributors | Apache-2.0 / MIT | Locally served OpenAI-compatible open-weight vision-language model (`$0` external API cost) |
| **Three.js & Plotly.js** | Three.js Contributors / Plotly Technologies | MIT | Client-side WebGL 3D planetary viewer and interactive telemetry plots in `demo_app/` |
| **Scientific Python Stack** (`NumPy`, `SciPy`, `Rasterio`, `Shapely`, `GeoPandas`, `Trimesh`, `Pydantic`, `Pandas`, `PyArrow`, `OpenCV`, `scikit-image`, `pds4-tools`, `JAX`) | Respective open-source maintainers | BSD / MIT / Apache-2.0 | Geospatial I/O, planetary projections, schema validation, numerical optimization, and testing |

Note: Blender 4.2 LTS is executed strictly as an independent external command-line tool (`blender --background --python ...`) and is not linked into the `astrocompile` Python library.
