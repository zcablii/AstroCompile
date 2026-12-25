"""Centralized repository, data, cache, and service path resolution for AstroCompile.

All paths resolve dynamically relative to the repository root (or the ``ASTROCOMPILE_ROOT``
environment variable), ensuring zero hardcoded local filesystem paths or internal IPs.
"""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT: Path = Path(
    os.environ.get("ASTROCOMPILE_ROOT", str(Path(__file__).resolve().parents[2]))
).resolve()

DATA_DIR: Path = Path(os.environ.get("ASTROCOMPILE_DATA_DIR", str(REPO_ROOT / "data"))).resolve()
RUNS_DIR: Path = Path(os.environ.get("ASTROCOMPILE_RUNS_DIR", str(REPO_ROOT / "runs"))).resolve()
OPT_DIR: Path = Path(os.environ.get("ASTROCOMPILE_OPT_DIR", str(REPO_ROOT / "opt"))).resolve()
CACHE_DIR: Path = Path(
    os.environ.get("ASTROCOMPILE_CACHE_DIR", str(REPO_ROOT / ".cache"))
).resolve()

DEFAULT_BLENDER_BIN: Path = Path(
    os.environ.get("ASTROCOMPILE_BLENDER_BIN", str(OPT_DIR / "blender" / "blender"))
)
DEFAULT_ASSETS_3D_DIR: Path = DATA_DIR / "assets_3d"
DEFAULT_VLM_BASE_URL: str = os.environ.get(
    "ASTROCOMPILE_VLM_URL",
    os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8091/v1"),
)


def ensure_cache_env(env: dict[str, str] | None = None) -> dict[str, str]:
    """Ensure rendering/compilation cache directories exist inside ``CACHE_DIR``."""
    target = os.environ if env is None else env
    cache_root = Path(target.get("ASTROCOMPILE_CACHE_DIR", str(CACHE_DIR)))
    optix_dir = cache_root / "optix"
    tmp_dir = cache_root / "tmp"
    mpl_dir = cache_root / "matplotlib"
    blender_cfg = cache_root / "blender_config"
    for d in (optix_dir, tmp_dir, mpl_dir, blender_cfg):
        d.mkdir(parents=True, exist_ok=True)
    target.setdefault("OPTIX_CACHE_PATH", str(optix_dir))
    target.setdefault("DRJIT_CACHE_DIR", str(optix_dir))
    target.setdefault("TMPDIR", str(tmp_dir))
    target.setdefault("MPLCONFIGDIR", str(mpl_dir))
    target.setdefault("XDG_CACHE_HOME", str(cache_root))
    target.setdefault("XDG_CONFIG_HOME", str(blender_cfg))
    return target
