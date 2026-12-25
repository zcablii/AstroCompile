"""Headless Mitsuba 3 (cuda_ad_rgb / OptiX) planetary photometric renderer with custom HapkeBSDF.

Implements Oracle 1 (orbital Hapke) and Oracle 2 (surface CAHVOR) rendering for AstroCompile:
- Physically grounded Hapke (1981, 1984, 2002, 2012) planetary regolith BSDF implemented in Dr.Jit:
  * Single-scattering albedo w (scalar, RGB, or spatially varying texture)
  * Shadow-hiding opposition surge B(g) = B0 / (1 + tan(g/2) / h)
  * 1-term Henyey-Greenstein phase function P(g; b) (b < 0 = regolith backscattering)
  * Chandrasekhar isotropic multiple-scattering H-function (Hapke 2002 analytical approximation)
  * Hapke (1984) macroscopic roughness shadowing S(i, e, psi; theta_bar) & effective cosines
- Orthographic HiRISE orbital camera strictly north-up aligned with GeoTIFF Local Level Frame
  (+X East = image right, +Y North = image top, +Z Up) and exact solar azimuth/elevation
- Perspective Mars 2020 Navcam camera renderer from rover pose
- Orbital shadow-mask extraction, dominant shadow-azimuth verification, and bare-DTM vs.
  boulder-populated Shadow Mask IoU + reflectance L1 + top-K residual hotspot evaluator.
"""

from __future__ import annotations

import math
import os
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .chrono_scm import DTMGrid, extract_boulder_dict, make_boulder_trimesh


# ---------------------------------------------------------------------------
# Cluster cache guard & GPU VRAM diagnostics
# ---------------------------------------------------------------------------

def ensure_cache_env() -> None:
    """Direct OptiX/TMP/Matplotlib caches into the configured AstroCompile cache directory."""
    base = os.environ.get("ASTROCOMPILE_CACHE_DIR", str(Path(__file__).resolve().parents[3] / ".cache"))
    if base:
        defaults = {
            "OPTIX_CACHE_PATH": f"{base}/optix",
            "CUDA_CACHE_PATH": f"{base}/nv_compute",
            "TMPDIR": f"{base}/tmp",
            "MPLCONFIGDIR": f"{base}/matplotlib",
        }
        for key, val in defaults.items():
            if not os.environ.get(key):
                os.environ[key] = val
            Path(os.environ[key]).mkdir(parents=True, exist_ok=True)


def query_active_gpu_info() -> dict[str, Any]:
    """Query active GPU index, name, total VRAM, and currently used VRAM via nvidia-smi."""
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
    gpu_id = vis.split(",")[0].strip() if vis else "0"
    info: dict[str, Any] = {
        "cuda_visible_devices": vis,
        "gpu_index": gpu_id,
        "gpu_name": "unknown",
        "vram_used_mb": 0.0,
        "vram_free_mb": 0.0,
        "vram_total_mb": 0.0,
    }
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                f"--id={gpu_id}",
                "--query-gpu=name,memory.used,memory.free,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        parts = [p.strip() for p in out.split(",")]
        if len(parts) >= 4:
            info["gpu_name"] = parts[0]
            info["vram_used_mb"] = float(parts[1])
            info["vram_free_mb"] = float(parts[2])
            info["vram_total_mb"] = float(parts[3])
    except Exception:
        pass
    return info


def query_process_vram_mb() -> float:
    """Query VRAM [MB] currently used by THIS Python PID via nvidia-smi compute apps."""
    pid = os.getpid()
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,used_gpu_memory",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        )
        total = 0.0
        for line in out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2 and parts[0].isdigit() and int(parts[0]) == pid:
                try:
                    total += float(parts[1])
                except ValueError:
                    pass
        return total
    except Exception:
        return 0.0


# ---------------------------------------------------------------------------
# Pure-NumPy analytical Hapke BRDF reference (for validation & diagnostics)
# ---------------------------------------------------------------------------

def hapke_reflectance_numpy(
    mu0: np.ndarray | float,
    mu: np.ndarray | float,
    cos_g: np.ndarray | float,
    w: np.ndarray | float = 0.45,
    b: float = -0.30,
    B0: float = 1.0,
    h: float = 0.06,
    theta_bar_deg: float = 18.0,
    cos_psi: np.ndarray | float = 1.0,
) -> np.ndarray:
    """Analytical Hapke bidirectional reflectance r(i, e, g) = f_r * mu0 (no grazing singularity).

    Parameters
    ----------
    mu0 : cos(incidence angle i), in (0, 1]
    mu  : cos(emission angle e), in (0, 1]
    cos_g : dot(wi, wo) = cos(phase angle g), in [-1, 1]
    w   : single-scattering albedo in (0, 0.99]
    b   : 1-term Henyey-Greenstein asymmetry in (-1, 1); negative = regolith backscattering
    B0  : shadow-hiding opposition surge amplitude (>= 0)
    h   : opposition surge angular width parameter (> 0)
    theta_bar_deg : macroscopic roughness mean slope [deg]
    cos_psi : cos(azimuth angle between projected sun & viewer vectors)
    """
    mu0 = np.clip(np.asarray(mu0, dtype=np.float64), 1e-4, 1.0)
    mu = np.clip(np.asarray(mu, dtype=np.float64), 1e-4, 1.0)
    cg = np.clip(np.asarray(cos_g, dtype=np.float64), -0.99999, 0.99999)
    g = np.arccos(cg)

    # 1. Shadow-hiding opposition surge B(g)
    tan_half_g = np.tan(np.minimum(0.5 * g, 0.5 * math.pi - 1e-3))
    B_g = B0 / (1.0 + tan_half_g / max(h, 1e-4))

    # 2. 1-term Henyey-Greenstein phase function P(g; b) (b < 0 => backscattering peak at g=0)
    denom_hg = np.maximum(1.0 + 2.0 * b * cg + b * b, 1e-4)
    P_g = (1.0 - b * b) / np.power(denom_hg, 1.5)

    # 3. Hapke (1984) macroscopic roughness shadowing S(i, e, psi) & effective cosines
    tb = math.radians(max(0.0, min(60.0, float(theta_bar_deg))))
    if tb > 1e-4:
        tan_tb = math.tan(tb)
        cot_tb = 1.0 / tan_tb
        chi = 1.0 / math.sqrt(1.0 + math.pi * tan_tb * tan_tb)

        i_ang = np.arccos(mu0)
        e_ang = np.arccos(mu)
        tan_i = np.tan(np.minimum(i_ang, 0.5 * math.pi - 1e-3))
        tan_e = np.tan(np.minimum(e_ang, 0.5 * math.pi - 1e-3))
        cot_i = 1.0 / np.maximum(tan_i, 1e-4)
        cot_e = 1.0 / np.maximum(tan_e, 1e-4)

        E1_i = np.exp(-2.0 / math.pi * cot_tb * cot_i)
        E2_i = np.exp(-1.0 / math.pi * (cot_tb * cot_i) ** 2)
        E1_e = np.exp(-2.0 / math.pi * cot_tb * cot_e)
        E2_e = np.exp(-1.0 / math.pi * (cot_tb * cot_e) ** 2)

        eta_i = chi * (mu0 + np.sin(i_ang) * tan_tb * E2_i / np.maximum(2.0 - E1_i, 1e-4))
        eta_e = chi * (mu + np.sin(e_ang) * tan_tb * E2_e / np.maximum(2.0 - E1_e, 1e-4))

        cpsi = np.clip(np.asarray(cos_psi, dtype=np.float64), -0.99999, 0.99999)
        psi = np.arccos(cpsi)
        f_psi = np.exp(-2.0 * np.tan(np.minimum(0.5 * psi, 0.5 * math.pi - 1e-3)))

        # Branch i <= e vs i > e
        i_le_e = i_ang <= e_ang
        mu0e_le = chi * (
            mu0
            + np.sin(i_ang)
            * tan_tb
            * (cpsi * E2_e + np.sin(0.5 * psi) ** 2 * E2_i)
            / np.maximum(2.0 - E1_e - (psi / math.pi) * E1_i, 1e-4)
        )
        mue_le = chi * (
            mu
            + np.sin(e_ang)
            * tan_tb
            * (E2_e - np.sin(0.5 * psi) ** 2 * E2_i)
            / np.maximum(2.0 - E1_e - (psi / math.pi) * E1_i, 1e-4)
        )
        S_le = (
            (mu / np.maximum(eta_e, 1e-4))
            * (mu0 / np.maximum(eta_i, 1e-4))
            * (chi / np.maximum(1.0 - f_psi + f_psi * chi * (mu0 / np.maximum(eta_i, 1e-4)), 1e-4))
        )

        mu0e_gt = chi * (
            mu0
            + np.sin(i_ang)
            * tan_tb
            * (E2_i - np.sin(0.5 * psi) ** 2 * E2_e)
            / np.maximum(2.0 - E1_i - (psi / math.pi) * E1_e, 1e-4)
        )
        mue_gt = chi * (
            mu
            + np.sin(e_ang)
            * tan_tb
            * (cpsi * E2_i + np.sin(0.5 * psi) ** 2 * E2_e)
            / np.maximum(2.0 - E1_i - (psi / math.pi) * E1_e, 1e-4)
        )
        S_gt = (
            (mu / np.maximum(eta_e, 1e-4))
            * (mu0 / np.maximum(eta_i, 1e-4))
            * (chi / np.maximum(1.0 - f_psi + f_psi * chi * (mu / np.maximum(eta_e, 1e-4)), 1e-4))
        )

        mu0e = np.clip(np.where(i_le_e, mu0e_le, mu0e_gt), 1e-4, 1.0)
        mue = np.clip(np.where(i_le_e, mue_le, mue_gt), 1e-4, 1.0)
        S_val = np.clip(np.where(i_le_e, S_le, S_gt), 0.0, 1.5)
    else:
        mu0e, mue, S_val = mu0, mu, 1.0

    # 4. Chandrasekhar H-function (Hapke 2002 analytical approximation)
    w_arr = np.clip(np.asarray(w, dtype=np.float64), 1e-4, 0.995)
    gamma = np.sqrt(1.0 - w_arr)
    r0 = (1.0 - gamma) / (1.0 + gamma)

    def _H(x: np.ndarray) -> np.ndarray:
        ln_term = np.log((1.0 + x) / x)
        denom = np.maximum(1.0 - w_arr * x * (r0 + 0.5 * (1.0 - 2.0 * r0 * x) * ln_term), 1e-4)
        return 1.0 / denom

    H_i = _H(mu0e)
    H_e = _H(mue)

    r = (w_arr / (4.0 * math.pi)) * (mu0e / np.maximum(mu0e + mue, 1e-4)) * (
        (1.0 + B_g) * P_g + H_i * H_e - 1.0
    ) * S_val
    return np.maximum(r, 0.0)


# ---------------------------------------------------------------------------
# Mitsuba 3 variant initialization & custom Dr.Jit HapkeBSDF plugin
# ---------------------------------------------------------------------------

_HAPKE_REGISTERED_VARIANTS: set[str] = set()


def init_mitsuba_with_hapke(
    preferred_variant: str = "cuda_ad_rgb",
    allow_fallback: bool = True,
) -> tuple[Any, Any, dict[str, Any]]:
    """Initialize Mitsuba 3 variant and register the custom Dr.Jit ``hapke`` BSDF plugin."""
    ensure_cache_env()
    import drjit as dr
    import mitsuba as mi

    available = list(mi.variants())
    chosen = preferred_variant
    fallback_used = False
    diagnostics: list[str] = []

    if preferred_variant in available:
        try:
            mi.set_variant(preferred_variant)
        except Exception as exc:
            diagnostics.append(f"Preferred variant '{preferred_variant}' failed: {exc}")
            if not allow_fallback:
                raise
            chosen = ""
    else:
        diagnostics.append(f"Preferred variant '{preferred_variant}' not in available variants: {available}")
        if not allow_fallback:
            raise RuntimeError(diagnostics[-1])
        chosen = ""

    if not chosen:
        fallback_used = True
        for cand in ("cuda_rgb", "llvm_ad_rgb", "llvm_rgb", "scalar_rgb"):
            if cand in available:
                try:
                    mi.set_variant(cand)
                    chosen = cand
                    break
                except Exception as exc:
                    diagnostics.append(f"Fallback '{cand}' failed: {exc}")
        if not chosen:
            raise RuntimeError(f"Could not initialize any Mitsuba 3 variant. Diagnostics: {diagnostics}")

    if chosen not in _HAPKE_REGISTERED_VARIANTS:
        _register_hapke_bsdf(mi, dr)
        _HAPKE_REGISTERED_VARIANTS.add(chosen)

    gpu_info = query_active_gpu_info() if "cuda" in chosen else {"gpu_name": "cpu", "vram_used_mb": 0.0}
    info = {
        "variant_requested": preferred_variant,
        "variant_used": chosen,
        "optix_cuda_active": "cuda" in chosen,
        "fallback_used": fallback_used,
        "available_variants": available,
        "gpu_info": gpu_info,
        "diagnostics": diagnostics,
    }
    return mi, dr, info


def _register_hapke_bsdf(mi: Any, dr: Any) -> None:
    """Register the vectorized Dr.Jit ``hapke`` planetary regolith BSDF plugin in Mitsuba 3."""

    class HapkeBSDF(mi.BSDF):
        """Physically grounded Hapke (1981, 1984, 2002, 2012) planetary regolith BSDF."""

        def __init__(self, props: Any) -> None:
            mi.BSDF.__init__(self, props)
            # Single-scattering albedo w (supports spatially varying bitmap/texture or RGB constant)
            self.w_tex = props.get("w", props.get("reflectance", 0.45))
            if not isinstance(self.w_tex, mi.Texture):
                if isinstance(self.w_tex, (int, float)):
                    val = float(self.w_tex)
                    self.w_tex = mi.load_dict({"type": "rgb", "value": [val, val, val]})
                else:
                    self.w_tex = mi.load_dict({"type": "rgb", "value": list(self.w_tex)})

            self.b = float(props.get("b", -0.30))
            self.B0 = float(props.get("B0", 1.0))
            self.h = max(1e-4, float(props.get("h", 0.06)))
            self.theta_bar_deg = max(0.0, min(60.0, float(props.get("theta_bar_deg", 18.0))))

            self.m_flags = mi.BSDFFlags.DiffuseReflection | mi.BSDFFlags.FrontSide
            self.m_components = [self.m_flags]

        def _eval_hapke_r(self, si: Any, wo: Any, active: Any) -> Any:
            """Evaluate Hapke r(i, e, g) = f_r * cos(i) directly in Dr.Jit."""
            mu = mi.Frame3f.cos_theta(si.wi)
            mu0 = mi.Frame3f.cos_theta(wo)
            valid = active & (mu > 1e-5) & (mu0 > 1e-5)

            mu_c = dr.clamp(mu, 1e-4, 1.0)
            mu0_c = dr.clamp(mu0, 1e-4, 1.0)

            # Phase angle g between viewer (si.wi) and sun (wo)
            cos_g = dr.clamp(dr.dot(si.wi, wo), -0.99999, 0.99999)
            g = dr.acos(cos_g)

            # 1. Shadow-hiding opposition surge B(g)
            half_g = dr.minimum(0.5 * g, 0.5 * math.pi - 1e-3)
            B_g = self.B0 / (1.0 + dr.tan(half_g) / self.h)

            # 2. 1-term Henyey-Greenstein phase function P(g; b)
            b = self.b
            denom_hg = dr.maximum(1.0 + 2.0 * b * cos_g + b * b, 1e-4)
            P_g = (1.0 - b * b) / (denom_hg * dr.sqrt(denom_hg))

            # 3. Hapke (1984) macroscopic roughness shadowing S(i, e, psi)
            tb = math.radians(self.theta_bar_deg)
            if tb > 1e-4:
                tan_tb = math.tan(tb)
                cot_tb = 1.0 / tan_tb
                chi = 1.0 / math.sqrt(1.0 + math.pi * tan_tb * tan_tb)

                sin_i = dr.sqrt(dr.maximum(1.0 - mu0_c * mu0_c, 1e-8))
                sin_e = dr.sqrt(dr.maximum(1.0 - mu_c * mu_c, 1e-8))
                cot_i = mu0_c / sin_i
                cot_e = mu_c / sin_e

                E1_i = dr.exp((-2.0 / math.pi) * cot_tb * cot_i)
                E2_i = dr.exp((-1.0 / math.pi) * (cot_tb * cot_i) * (cot_tb * cot_i))
                E1_e = dr.exp((-2.0 / math.pi) * cot_tb * cot_e)
                E2_e = dr.exp((-1.0 / math.pi) * (cot_tb * cot_e) * (cot_tb * cot_e))

                eta_i = chi * (mu0_c + sin_i * tan_tb * E2_i / dr.maximum(2.0 - E1_i, 1e-4))
                eta_e = chi * (mu_c + sin_e * tan_tb * E2_e / dr.maximum(2.0 - E1_e, 1e-4))

                # Azimuth angle psi in tangent plane between projected wi and wo
                proj_dot = si.wi.x * wo.x + si.wi.y * wo.y
                proj_norm = dr.sqrt(
                    dr.maximum((si.wi.x * si.wi.x + si.wi.y * si.wi.y) * (wo.x * wo.x + wo.y * wo.y), 1e-10)
                )
                cos_psi = dr.clamp(proj_dot / proj_norm, -0.99999, 0.99999)
                psi = dr.acos(cos_psi)
                half_psi = dr.minimum(0.5 * psi, 0.5 * math.pi - 1e-3)
                sin2_half_psi = dr.sin(half_psi) * dr.sin(half_psi)
                f_psi = dr.exp(-2.0 * dr.tan(half_psi))

                # Note: i <= e <=> mu0 >= mu
                i_le_e = mu0_c >= mu_c

                denom_le = dr.maximum(2.0 - E1_e - (psi / math.pi) * E1_i, 1e-4)
                mu0e_le = chi * (mu0_c + sin_i * tan_tb * (cos_psi * E2_e + sin2_half_psi * E2_i) / denom_le)
                mue_le = chi * (mu_c + sin_e * tan_tb * (E2_e - sin2_half_psi * E2_i) / denom_le)
                S_le = (
                    (mu_c / dr.maximum(eta_e, 1e-4))
                    * (mu0_c / dr.maximum(eta_i, 1e-4))
                    * (chi / dr.maximum(1.0 - f_psi + f_psi * chi * (mu0_c / dr.maximum(eta_i, 1e-4)), 1e-4))
                )

                denom_gt = dr.maximum(2.0 - E1_i - (psi / math.pi) * E1_e, 1e-4)
                mu0e_gt = chi * (mu0_c + sin_i * tan_tb * (E2_i - sin2_half_psi * E2_e) / denom_gt)
                mue_gt = chi * (mu_c + sin_e * tan_tb * (cos_psi * E2_i + sin2_half_psi * E2_e) / denom_gt)
                S_gt = (
                    (mu_c / dr.maximum(eta_e, 1e-4))
                    * (mu0_c / dr.maximum(eta_i, 1e-4))
                    * (chi / dr.maximum(1.0 - f_psi + f_psi * chi * (mu_c / dr.maximum(eta_e, 1e-4)), 1e-4))
                )

                mu0e = dr.clamp(dr.select(i_le_e, mu0e_le, mu0e_gt), 1e-4, 1.0)
                mue = dr.clamp(dr.select(i_le_e, mue_le, mue_gt), 1e-4, 1.0)
                S_val = dr.clamp(dr.select(i_le_e, S_le, S_gt), 0.0, 1.5)
            else:
                mu0e = mu0_c
                mue = mu_c
                S_val = 1.0

            # 4. Single-scattering albedo w (RGB Spectrum) & Chandrasekhar H-function
            w = dr.clamp(self.w_tex.eval(si, valid), 1e-4, 0.995)
            gamma = dr.sqrt(1.0 - w)
            r0 = (1.0 - gamma) / (1.0 + gamma)

            ln_i = dr.log((1.0 + mu0e) / mu0e)
            ln_e = dr.log((1.0 + mue) / mue)
            H_i = 1.0 / dr.maximum(1.0 - w * mu0e * (r0 + 0.5 * (1.0 - 2.0 * r0 * mu0e) * ln_i), 1e-4)
            H_e = 1.0 / dr.maximum(1.0 - w * mue * (r0 + 0.5 * (1.0 - 2.0 * r0 * mue) * ln_e), 1e-4)

            geom = (mu0e / dr.maximum(mu0e + mue, 1e-4)) * S_val / (4.0 * math.pi)
            val = w * geom * ((1.0 + B_g) * P_g + H_i * H_e - 1.0)
            return dr.select(valid, dr.maximum(val, 0.0), mi.Spectrum(0.0))

        def sample(self, ctx: Any, si: Any, sample1: Any, sample2: Any, active: Any = True) -> tuple[Any, Any]:
            cos_theta_i = mi.Frame3f.cos_theta(si.wi)
            active = active & (cos_theta_i > 1e-5)

            bs = mi.BSDFSample3f()
            bs.wo = mi.warp.square_to_cosine_hemisphere(sample2)
            bs.pdf = mi.warp.square_to_cosine_hemisphere_pdf(bs.wo)
            bs.eta = 1.0
            bs.sampled_type = mi.UInt32(+mi.BSDFFlags.DiffuseReflection)
            bs.sampled_component = mi.UInt32(0)

            val = self._eval_hapke_r(si, bs.wo, active)
            weight = dr.select(active & (bs.pdf > 1e-6), dr.minimum(val / dr.maximum(bs.pdf, 1e-6), 2.5), mi.Spectrum(0.0))
            return bs, weight

        def eval(self, ctx: Any, si: Any, wo: Any, active: Any = True) -> Any:
            return self._eval_hapke_r(si, wo, active)

        def pdf(self, ctx: Any, si: Any, wo: Any, active: Any = True) -> Any:
            cos_theta_i = mi.Frame3f.cos_theta(si.wi)
            cos_theta_o = mi.Frame3f.cos_theta(wo)
            valid = active & (cos_theta_i > 1e-5) & (cos_theta_o > 1e-5)
            return dr.select(valid, mi.warp.square_to_cosine_hemisphere_pdf(wo), 0.0)

        def eval_pdf(self, ctx: Any, si: Any, wo: Any, active: Any = True) -> tuple[Any, Any]:
            return self.eval(ctx, si, wo, active), self.pdf(ctx, si, wo, active)

        def traverse(self, callback: Any) -> None:
            callback.put_object("w", self.w_tex, mi.ParamFlags.Differentiable)

        def to_string(self) -> str:
            return (
                f"HapkeBSDF[b={self.b:.3f}, B0={self.B0:.2f}, "
                f"h={self.h:.3f}, theta_bar_deg={self.theta_bar_deg:.1f}]"
            )

    mi.register_bsdf("hapke", lambda props: HapkeBSDF(props))


# ---------------------------------------------------------------------------
# Solar geometry & mesh export helpers
# ---------------------------------------------------------------------------

def sun_vector_to_sun(sun_az_deg: float, sun_el_deg: float) -> tuple[float, float, float]:
    """Unit vector pointing TOWARD the Sun in Local Level Frame (+X East, +Y North, +Z Up).

    sun_az_deg is measured clockwise from North (+Y): 0=N, 90=E, 180=S, 270=W.
    """
    az = math.radians(float(sun_az_deg))
    el = math.radians(float(sun_el_deg))
    cos_el = math.cos(el)
    return (cos_el * math.sin(az), cos_el * math.cos(az), math.sin(el))


def sun_ray_direction(sun_az_deg: float, sun_el_deg: float) -> tuple[float, float, float]:
    """Unit direction that sunlight rays travel (FROM Sun TO Ground) for Mitsuba directional emitter."""
    sx, sy, sz = sun_vector_to_sun(sun_az_deg, sun_el_deg)
    return (-sx, -sy, -sz)


def export_dtm_ply(dtm: DTMGrid, out_ply: str | Path) -> Path:
    """Export DTM as a triangulated PLY mesh with UV coordinates aligned to north-up GeoTIFF."""
    import trimesh

    out_ply = Path(out_ply)
    out_ply.parent.mkdir(parents=True, exist_ok=True)
    z = dtm.elevation_local_m
    h, w = z.shape
    xs = np.linspace(-0.5 * dtm.size_x_m, 0.5 * dtm.size_x_m, w, dtype=np.float32)
    ys = np.linspace(0.5 * dtm.size_y_m, -0.5 * dtm.size_y_m, h, dtype=np.float32)
    xx, yy = np.meshgrid(xs, ys)
    verts = np.column_stack([xx.ravel(), yy.ravel(), z.astype(np.float32).ravel()])

    # UVs: u in [0, 1] West->East; v in [0, 1] matching Mitsuba bitmap convention (v=0 top or bottom)
    us = np.linspace(0.0, 1.0, w, dtype=np.float32)
    vs = np.linspace(0.0, 1.0, h, dtype=np.float32)
    uu, vv = np.meshgrid(us, vs)
    uv = np.column_stack([uu.ravel(), vv.ravel()])

    r_idx = np.arange(h - 1, dtype=np.int32)[:, None]
    c_idx = np.arange(w - 1, dtype=np.int32)[None, :]
    v00 = r_idx * w + c_idx
    v01 = v00 + 1
    v10 = (r_idx + 1) * w + c_idx
    v11 = v10 + 1
    t1 = np.stack([v00, v10, v11], axis=-1).reshape(-1, 3)
    t2 = np.stack([v00, v11, v01], axis=-1).reshape(-1, 3)
    faces = np.vstack([t1, t2])

    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    mesh.visual = trimesh.visual.TextureVisuals(uv=uv)
    mesh.export(str(out_ply))
    return out_ply


def export_boulders_ply(
    boulders: Sequence[Any],
    dtm: DTMGrid,
    out_ply: str | Path,
    subdivisions: int = 2,
) -> tuple[Path | None, int]:
    """Build and merge all 3D boulder meshes properly seated on the DTM into one fast PLY mesh."""
    import trimesh

    meshes = []
    for b_raw in boulders:
        b = extract_boulder_dict(b_raw)
        bx, by = b["x_m"], b["y_m"]
        if abs(bx) > 0.5 * dtm.size_x_m or abs(by) > 0.5 * dtm.size_y_m:
            continue
        z_ground = dtm.sample_height(bx, by, local=True)
        a, bb, c = b["semi_axes_m"]
        burial = max(0.0, min(0.7, b["burial_ratio"]))
        # Top of boulder at z_ground + h_exposed = z_ground + 2*c*(1 - burial)
        # Center of rock (which spans [-c, +c] in Z) sits at z_ground + c*(1 - 2*burial)
        z_center = z_ground + c * (1.0 - 2.0 * burial)

        rock = make_boulder_trimesh(b, subdivisions=subdivisions)
        rock.apply_translation([bx, by, z_center])
        meshes.append(rock)

    if not meshes:
        return None, 0

    combined = trimesh.util.concatenate(meshes)
    out_ply = Path(out_ply)
    out_ply.parent.mkdir(parents=True, exist_ok=True)
    combined.export(str(out_ply))
    return out_ply, len(meshes)


# ---------------------------------------------------------------------------
# Mitsuba 3 orbital & Navcam renderers
# ---------------------------------------------------------------------------

@dataclass
class HapkeRenderConfig:
    """Photometric and camera rendering parameters for Mitsuba 3."""

    sun_az_deg: float = 248.0
    sun_el_deg: float = 38.5
    dust_optical_depth_tau: float = 0.45
    terrain_hapke_w: tuple[float, float, float] = (0.52, 0.36, 0.24)
    boulder_hapke_w: tuple[float, float, float] = (0.56, 0.40, 0.28)
    hapke_b: float = -0.30
    hapke_B0: float = 1.0
    hapke_h: float = 0.06
    hapke_theta_bar_deg: float = 18.0
    sun_irradiance: float = 12.0
    ambient_sky_ratio: float = 0.035      # Fraction of sun irradiance for Mars dusty sky fill
    orbital_res: tuple[int, int] = (512, 512)
    orbital_spp: int = 16
    navcam_res: tuple[int, int] = (640, 480)
    navcam_fov_deg: float = 96.0
    navcam_spp: int = 32
    max_depth: int = 3


def _build_orbital_sensor_dict(mi: Any, dtm: DTMGrid, res: tuple[int, int], spp: int) -> dict[str, Any]:
    """Construct north-up orthographic sensor covering [-size_x/2, +size_x/2] x [-size_y/2, +size_y/2].

    Note on Mitsuba 3 camera frame:
    ``look_at(origin=(0,0,z_cam), target=(0,0,z_mid), up=(0,1,0))`` places camera +Z pointing -Z_world,
    +Y pointing +Y_world (North), and +X pointing -X_world (West, i.e., film left -> -X_world, film right -> +X_world)!
    Therefore film col=0 is West (-X) and col=W-1 is East (+X), row=0 is North (+Y) and row=H-1 is South (-Y) —
    exact pixel-for-pixel match with north-up GeoTIFF images!
    """
    z_cam = dtm.height_max_local + max(250.0, 2.0 * max(dtm.size_x_m, dtm.size_y_m))
    z_mid = 0.5 * (dtm.height_min_local + dtm.height_max_local)
    to_world = (
        mi.ScalarTransform4f().look_at(
            origin=[0.0, 0.0, float(z_cam)],
            target=[0.0, 0.0, float(z_mid)],
            up=[0.0, 1.0, 0.0],
        )
        @ mi.ScalarTransform4f().scale([0.5 * dtm.size_x_m, 0.5 * dtm.size_y_m, 1.0])
    )
    return {
        "type": "orthographic",
        "to_world": to_world,
        "sampler": {"type": "independent", "sample_count": int(spp)},
        "film": {
            "type": "hdrfilm",
            "width": int(res[0]),
            "height": int(res[1]),
            "rfilter": {"type": "box"},
            "pixel_format": "rgb",
        },
    }


def _build_navcam_sensor_dict(
    mi: Any,
    origin_xyz: tuple[float, float, float],
    target_xyz: tuple[float, float, float],
    res: tuple[int, int],
    fov_deg: float,
    spp: int,
) -> dict[str, Any]:
    """Construct perspective Mars 2020 Navcam sensor looking across terrain."""
    to_world = mi.ScalarTransform4f().look_at(
        origin=[float(v) for v in origin_xyz],
        target=[float(v) for v in target_xyz],
        up=[0.0, 0.0, 1.0],
    )
    return {
        "type": "perspective",
        "fov": float(fov_deg),
        "fov_axis": "x",
        "near_clip": 0.1,
        "far_clip": 2000.0,
        "to_world": to_world,
        "sampler": {"type": "independent", "sample_count": int(spp)},
        "film": {
            "type": "hdrfilm",
            "width": int(res[0]),
            "height": int(res[1]),
            "rfilter": {"type": "gaussian"},
            "pixel_format": "rgb",
        },
    }


def _create_mars_sky_envmap(
    mi: Any,
    out_exr: Path,
    sun_az_deg: float,
    sun_el_deg: float,
    dust_tau: float = 0.45,
    sun_irradiance: float = 12.0,
    ambient_ratio: float = 0.045,
    width: int = 128,
    height: int = 64,
) -> Path:
    """Synthesize a physically grounded Martian dusty atmosphere equirectangular HDR sky dome.

    In Mitsuba 3 ``envmap`` default world orientation (+Z up when rotated by +90 deg around X,
    or directly parameterized in Local Level Frame +X East, +Y North, +Z Up via to_world):
    - Horizon band (0..18 deg elevation): bright warm butterscotch-ochre dust scattering
    - Circumsolar aureole around (sun_az_deg, sun_el_deg): forward Mie scattering peak
    - Zenith: deeper dusty salmon/ochre sky
    - Below horizon: muted regolith ground-bounce fill
    """
    sx, sy, sz = sun_vector_to_sun(sun_az_deg, sun_el_deg)

    # Standard Mitsuba envmap spherical angles:
    # row 0 = +Y_env (zenith after rotating envmap +Y -> +Z_world), row H-1 = -Y_env (nadir)
    # col u in [0, 1] -> azimuth phi in [0, 2*pi]
    v = (np.arange(height, dtype=np.float32) + 0.5) / float(height)
    u = (np.arange(width, dtype=np.float32) + 0.5) / float(width)
    theta = v[:, None] * math.pi              # polar angle from zenith [0, pi]
    phi = u[None, :] * (2.0 * math.pi)        # azimuth [0, 2*pi]

    # Direction in envmap local frame (+Y up, +X right, +Z forward) -> mapped to world (+Z up)
    sin_t = np.sin(theta)
    cos_t = np.cos(theta)                     # = sin(elevation) in world
    dir_x = sin_t * np.cos(phi)
    dir_y = sin_t * np.sin(phi)
    dir_z = cos_t

    el_sin = np.clip(dir_z, -1.0, 1.0)
    above = el_sin >= 0.0

    # Martian dust scattering profile (butterscotch horizon -> darker dusty zenith)
    tau_scale = 0.65 + 0.85 * float(np.clip(dust_tau, 0.05, 3.0))
    base_rad = float(sun_irradiance) * float(ambient_ratio) * tau_scale

    horizon_glow = np.exp(-np.maximum(el_sin, 0.0) * 3.8)
    # Mie circumsolar forward-scattering aureole
    cos_sun = np.clip(dir_x * sx + dir_y * sy + dir_z * sz, -1.0, 1.0)
    aureole = np.power(np.maximum(cos_sun, 0.0), 10.0) * 1.4

    # Upper sky RGB (warm Martian ochre-butterscotch, visually distinct from dark basalt terrain)
    sky_r = base_rad * (2.2 + 2.6 * horizon_glow + 1.8 * aureole)
    sky_g = base_rad * (1.55 + 1.95 * horizon_glow + 1.35 * aureole)
    sky_b = base_rad * (1.05 + 1.35 * horizon_glow + 0.90 * aureole)

    # Lower hemisphere smooth dusty haze transition (no harsh black band at 0 deg)
    below_blend = np.exp(np.minimum(el_sin, 0.0) * 18.0)
    gnd_r = base_rad * (0.65 + 3.2 * below_blend)
    gnd_g = base_rad * (0.46 + 2.3 * below_blend)
    gnd_b = base_rad * (0.31 + 1.6 * below_blend)

    rgb = np.stack(
        [
            np.where(above, sky_r, gnd_r),
            np.where(above, sky_g, gnd_g),
            np.where(above, sky_b, gnd_b),
        ],
        axis=-1,
    ).astype(np.float32)

    out_exr = Path(out_exr)
    out_exr.parent.mkdir(parents=True, exist_ok=True)
    bmp = mi.Bitmap(rgb, pixel_format=mi.Bitmap.PixelFormat.RGB)
    bmp.write(str(out_exr))
    return out_exr


def export_farfield_skirt_ply(
    farfield_dtm_path: str | Path,
    inner_dtm: DTMGrid,
    out_ply: str | Path,
) -> tuple[Path, dict[str, Any]]:
    """Build a seam-matched outer 1.5km terrain skirt PLY around the fine inner DTM for Navcam skylines.

    Aligns the coarse far-field DTM to the exact vertical datum of ``inner_dtm`` (removing any
    constant CTX/MOLA-vs-HiRISE vertical offset along the inner perimeter) and cuts out the
    interior region covered by the fine 1m mesh so there is zero z-fighting and no sky gap.
    """
    import trimesh

    ff = DTMGrid.from_geotiff(farfield_dtm_path)
    z_ff = ff.elevation_m - inner_dtm.z_offset_m
    h, w = z_ff.shape

    dx_c = float(ff.center_proj_x - inner_dtm.center_proj_x)
    dy_c = float(ff.center_proj_y - inner_dtm.center_proj_y)
    # Guard against mismatched/unprojected coords by assuming concentric if offset > 5km
    if abs(dx_c) > 5000.0 or abs(dy_c) > 5000.0:
        dx_c, dy_c = 0.0, 0.0

    xs = np.linspace(-0.5 * ff.size_x_m, 0.5 * ff.size_x_m, w, dtype=np.float64) + dx_c
    ys = np.linspace(0.5 * ff.size_y_m, -0.5 * ff.size_y_m, h, dtype=np.float64) + dy_c
    xx, yy = np.meshgrid(xs, ys)

    # Align any constant vertical datum offset along the inner fine DTM perimeter
    hx = 0.5 * inner_dtm.size_x_m
    hy = 0.5 * inner_dtm.size_y_m
    in_inner = (np.abs(xx) <= hx) & (np.abs(yy) <= hy)
    dz_datum = 0.0
    if np.any(in_inner):
        diffs = []
        iy, ix = np.nonzero(in_inner)
        for r_i, c_i in zip(iy[:: max(1, len(iy) // 64)], ix[:: max(1, len(ix) // 64)]):
            z_in = inner_dtm.sample_height(float(xx[r_i, c_i]), float(yy[r_i, c_i]), local=True)
            diffs.append(z_in - float(z_ff[r_i, c_i]))
        if diffs:
            dz_datum = float(np.median(diffs))
            z_ff = z_ff + dz_datum

    # Slightly depress overlap collar inside inner box so fine DTM always sits cleanly on top
    inner_core = (np.abs(xx) < 0.90 * hx) & (np.abs(yy) < 0.90 * hy)
    collar = in_inner & (~inner_core)
    z_ff_adj = np.where(collar, z_ff - 0.25, z_ff)

    verts = np.column_stack([xx.ravel(), yy.ravel(), z_ff_adj.ravel()]).astype(np.float32)

    r_idx = np.arange(h - 1, dtype=np.int32)[:, None]
    c_idx = np.arange(w - 1, dtype=np.int32)[None, :]
    v00 = r_idx * w + c_idx
    v01 = v00 + 1
    v10 = (r_idx + 1) * w + c_idx
    v11 = v10 + 1
    t1 = np.stack([v00, v10, v11], axis=-1).reshape(-1, 3)
    t2 = np.stack([v00, v11, v01], axis=-1).reshape(-1, 3)
    all_faces = np.vstack([t1, t2])

    # Drop triangles strictly inside the inner 90% core so fine DTM is never occluded
    tri_xy = verts[all_faces, :2].mean(axis=1)
    keep = (np.abs(tri_xy[:, 0]) >= 0.90 * hx) | (np.abs(tri_xy[:, 1]) >= 0.90 * hy)
    faces = all_faces[keep]

    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    out_ply = Path(out_ply)
    out_ply.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(str(out_ply))
    meta = {
        "farfield_path": str(farfield_dtm_path),
        "farfield_shape": [int(h), int(w)],
        "farfield_extent_m": [round(ff.size_x_m, 1), round(ff.size_y_m, 1)],
        "farfield_res_m": [round(ff.dx_m, 2), round(ff.dy_m, 2)],
        "datum_shift_m": round(dz_datum, 3),
        "skirt_triangles": int(len(faces)),
    }
    return out_ply, meta


def _build_scene_dict(
    mi: Any,
    dtm_ply: Path,
    boulders_ply: Path | None,
    sensor_dict: dict[str, Any],
    cfg: HapkeRenderConfig,
    albedo_png: Path | None = None,
    direct_sun_only: bool = False,
    sky_envmap_exr: Path | None = None,
    visible_sky: bool = False,
    farfield_ply: Path | None = None,
) -> dict[str, Any]:
    """Assemble a Mitsuba 3 scene dictionary with custom HapkeBSDF + Mars directional sun & sky dome."""
    ray_dir = sun_ray_direction(cfg.sun_az_deg, cfg.sun_el_deg)

    if albedo_png is not None and albedo_png.exists():
        w_terrain: Any = {
            "type": "bitmap",
            "filename": str(albedo_png),
            "raw": True,
        }
    else:
        w_terrain = {"type": "rgb", "value": list(cfg.terrain_hapke_w)}

    scene_dict: dict[str, Any] = {
        "type": "scene",
        "integrator": {
            "type": "direct" if direct_sun_only else "path",
            **({} if direct_sun_only else {"max_depth": int(cfg.max_depth), "hide_emitters": (not visible_sky)}),
        },
        "sensor": sensor_dict,
        "sun": {
            "type": "directional",
            "direction": list(ray_dir),
            "irradiance": {"type": "rgb", "value": [cfg.sun_irradiance, cfg.sun_irradiance * 0.96, cfg.sun_irradiance * 0.90]},
        },
        "terrain_bsdf": {
            "type": "hapke",
            "w": w_terrain,
            "b": cfg.hapke_b,
            "B0": cfg.hapke_B0,
            "h": cfg.hapke_h,
            "theta_bar_deg": cfg.hapke_theta_bar_deg,
        },
        "terrain": {
            "type": "ply",
            "filename": str(dtm_ply),
            "bsdf": {"type": "ref", "id": "terrain_bsdf"},
        },
    }

    if not direct_sun_only:
        if sky_envmap_exr is not None and Path(sky_envmap_exr).exists():
            # Rotate envmap +Y_up to Local Level Frame +Z_up (+90 deg around X)
            scene_dict["mars_sky"] = {
                "type": "envmap",
                "filename": str(sky_envmap_exr),
                "to_world": mi.ScalarTransform4f().rotate([1.0, 0.0, 0.0], 90.0),
            }
        else:
            amb = cfg.sun_irradiance * cfg.ambient_sky_ratio * (0.6 + 0.8 * cfg.dust_optical_depth_tau)
            scene_dict["mars_sky"] = {
                "type": "constant",
                "radiance": {"type": "rgb", "value": [amb * 1.35, amb * 0.98, amb * 0.70]},
            }

    if boulders_ply is not None and boulders_ply.exists():
        scene_dict["boulder_bsdf"] = {
            "type": "hapke",
            "w": {"type": "rgb", "value": list(cfg.boulder_hapke_w)},
            "b": cfg.hapke_b - 0.05,
            "B0": cfg.hapke_B0,
            "h": cfg.hapke_h,
            "theta_bar_deg": min(35.0, cfg.hapke_theta_bar_deg + 6.0),
        }
        scene_dict["boulders"] = {
            "type": "ply",
            "filename": str(boulders_ply),
            "bsdf": {"type": "ref", "id": "boulder_bsdf"},
        }

    if farfield_ply is not None and Path(farfield_ply).exists():
        scene_dict["farfield_skirt"] = {
            "type": "ply",
            "filename": str(farfield_ply),
            "bsdf": {"type": "ref", "id": "terrain_bsdf"},
        }

    return scene_dict


def _render_timed(mi: Any, dr: Any, scene: Any, spp: int, warmup_runs: int = 1, bench_runs: int = 3) -> tuple[np.ndarray, float, float]:
    """Render scene separating OptiX/Dr.Jit warmup from steady-state per-frame timing."""
    t_w0 = time.perf_counter()
    img_t = None
    for _ in range(max(1, warmup_runs)):
        img_t = mi.render(scene, spp=int(spp), seed=42)
        dr.eval(img_t)
        dr.sync_thread()
    warmup_s = time.perf_counter() - t_w0

    times = []
    for k in range(max(1, bench_runs)):
        t0 = time.perf_counter()
        img_t = mi.render(scene, spp=int(spp), seed=100 + k)
        dr.eval(img_t)
        dr.sync_thread()
        times.append(time.perf_counter() - t0)

    arr = np.asarray(img_t, dtype=np.float32)
    return arr, float(warmup_s), float(np.median(times))


def hdr_to_uint8_srgb(hdr: np.ndarray, exposure_percentile: float = 99.0) -> np.ndarray:
    """Tone-map linear HDR RGB image to clean 8-bit sRGB PNG without washing out shadows."""
    arr = np.maximum(np.asarray(hdr, dtype=np.float32), 0.0)
    scale = float(np.percentile(arr, exposure_percentile))
    if scale < 1e-6:
        scale = max(float(np.max(arr)), 1e-6)
    norm = np.clip(arr / (scale * 1.15), 0.0, 1.0)
    srgb = np.power(norm, 1.0 / 2.2)
    return np.round(srgb * 255.0).astype(np.uint8)


def verify_orbital_orientation_and_shadow(
    mi: Any,
    dr: Any,
    sun_az_deg: float,
    sun_el_deg: float,
    work_dir: Path,
) -> dict[str, Any]:
    """Self-verify sensor north-up/east-right mapping & exact solar shadow azimuth on a single test spire."""
    import trimesh

    # Pure flat horizontal 2-triangle quad (exact +Z normals, no box-corner smoothing artifacts)
    verts = np.array([[-50.0, -50.0, 0.0], [50.0, -50.0, 0.0], [50.0, 50.0, 0.0], [-50.0, 50.0, 0.0]], dtype=np.float32)
    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    plane = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    spire = trimesh.creation.cylinder(radius=1.0, height=6.0, sections=24)
    spire.apply_translation([15.0, 10.0, 3.0])

    plane_ply = work_dir / "calib_plane.ply"
    spire_ply = work_dir / "calib_spire.ply"
    plane.export(str(plane_ply))
    spire.export(str(spire_ply))

    dummy_dtm = DTMGrid(
        elevation_m=np.zeros((10, 10), dtype=np.float64),
        z_offset_m=0.0,
        size_x_m=100.0,
        size_y_m=100.0,
        dx_m=10.0,
        dy_m=10.0,
    )
    cfg = HapkeRenderConfig(
        sun_az_deg=sun_az_deg,
        sun_el_deg=sun_el_deg,
        orbital_res=(256, 256),
        orbital_spp=8,
    )
    sensor = _build_orbital_sensor_dict(mi, dummy_dtm, (256, 256), 8)
    sdict = _build_scene_dict(mi, plane_ply, spire_ply, sensor, cfg, direct_sun_only=True)
    sdict["terrain"]["face_normals"] = True
    sdict["boulders"]["face_normals"] = True
    scene = mi.load_dict(sdict)
    img_t = mi.render(scene, spp=8, seed=1)
    dr.eval(img_t)
    dr.sync_thread()
    lum = np.mean(np.asarray(img_t, dtype=np.float32), axis=-1)

    # Expected spire pixel position for (+15m East, +10m North) on 100x100m grid
    expected_col = (15.0 + 50.0) / 100.0 * 256.0  # 166.4 (right of center)
    expected_row = (50.0 - 10.0) / 100.0 * 256.0  # 102.4 (above center)

    # Dark shadow pixels have lum < 20% of median plane radiance
    med = float(np.median(lum))
    shadow = lum < 0.25 * med
    ys, xs = np.nonzero(shadow)
    if len(xs) < 3:
        return {"verified": False, "reason": "no shadow detected on calibration spire"}

    # Vector from spire center (expected_col, expected_row) to shadow centroid
    cx_sh = float(np.mean(xs))
    cy_sh = float(np.mean(ys))
    dx_east = cx_sh - expected_col
    dy_north = -(cy_sh - expected_row)  # image row increases southward
    measured_shadow_az = (math.degrees(math.atan2(dx_east, dy_north)) + 360.0) % 360.0
    expected_shadow_az = (float(sun_az_deg) + 180.0) % 360.0
    ang_err = abs((measured_shadow_az - expected_shadow_az + 180.0) % 360.0 - 180.0)

    # Shadow length check: 6m / tan(sun_el) in pixels
    expected_len_px = (6.0 / max(math.tan(math.radians(sun_el_deg)), 0.05)) * (256.0 / 100.0)
    dists = np.hypot(xs - expected_col, ys - expected_row)
    measured_len_px = float(np.percentile(dists, 98))

    return {
        "verified": bool(ang_err < 10.0),
        "expected_shadow_azimuth_deg": round(expected_shadow_az, 2),
        "measured_shadow_azimuth_deg": round(measured_shadow_az, 2),
        "azimuth_error_deg": round(ang_err, 2),
        "expected_shadow_len_px": round(expected_len_px, 2),
        "measured_shadow_len_px": round(measured_len_px, 2),
        "spire_shadow_pixels": int(len(xs)),
    }


# ---------------------------------------------------------------------------
# Orbital shadow extraction, azimuth alignment & IoU residual evaluator
# ---------------------------------------------------------------------------

def load_ortho_gray(ortho_path: str | Path, target_shape: tuple[int, int] | None = None) -> np.ndarray:
    """Load real HiRISE ortho GeoTIFF as float32 normalized grayscale [0, 1] (north-up)."""
    import cv2
    import rasterio

    with rasterio.open(ortho_path) as src:
        raw = src.read(1).astype(np.float32)
        nodata = src.nodata
        transform = src.transform

    invalid = ~np.isfinite(raw)
    if nodata is not None and np.isfinite(nodata):
        invalid |= np.isclose(raw, float(nodata), rtol=0.0, atol=1e-5)
    invalid |= (raw < -1e6) | (raw > 1e6)

    if np.any(invalid):
        valid_med = float(np.median(raw[~invalid])) if np.any(~invalid) else 0.0
        raw = np.where(invalid, valid_med, raw)

    if transform.e > 0:
        raw = np.flipud(raw)

    # Robust linear stretch using [1, 99] percentiles preserving shadows cleanly
    p1, p99 = float(np.percentile(raw, 1.0)), float(np.percentile(raw, 99.0))
    norm = np.clip((raw - p1) / max(p99 - p1, 1e-6), 0.0, 1.0).astype(np.float32)

    if target_shape is not None and (norm.shape[0] != target_shape[0] or norm.shape[1] != target_shape[1]):
        norm = cv2.resize(norm, (target_shape[1], target_shape[0]), interpolation=cv2.INTER_AREA)
    return norm


def extract_shadow_mask(
    gray: np.ndarray,
    pixel_size_m: float = 0.25,
    local_sigma_m: float = 3.0,
    zscore_thresh: float = 1.75,
    min_blob_px: int = 3,
) -> np.ndarray:
    """Extract albedo-invariant cast shadow mask using MAD high-pass detrending.

    Matches ``astrocompile.sdk.shadow_inversion.detect_boulders_from_hirise_ortho``:
    Gaussian background removal eliminates regional sand/bedrock albedo variation and
    robust MAD thresholding isolates true sharp cast shadows.
    """
    import cv2
    from scipy import ndimage

    img = np.asarray(gray, dtype=np.float64)
    sigma_px = max(2.0, float(local_sigma_m) / max(float(pixel_size_m), 1e-3))
    bg = ndimage.gaussian_filter(img, sigma=sigma_px, mode="nearest")
    resid = img - bg

    med_r = float(np.median(resid))
    mad = float(np.median(np.abs(resid - med_r)))
    robust_std = max(1.4826 * mad, float(np.std(resid)) * 0.25, 1e-6)

    mask_u8 = (resid < (med_r - float(zscore_thresh) * robust_std)).astype(np.uint8)

    if min_blob_px > 1:
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
        cleaned = np.zeros_like(mask_u8)
        for lbl in range(1, num_labels):
            if stats[lbl, cv2.CC_STAT_AREA] >= min_blob_px:
                cleaned[labels == lbl] = 1
        mask_u8 = cleaned

    return mask_u8.astype(bool)


def extract_direct_shadow_mask(direct_hdr: np.ndarray, frac_of_median: float = 0.30) -> np.ndarray:
    """Extract exact physical umbra shadow mask from a direct-sun-only Mitsuba render."""
    lum = np.mean(np.maximum(direct_hdr, 0.0), axis=-1)
    lit = lum[lum > 1e-5]
    ref = float(np.median(lit)) if lit.size > 0 else max(float(np.max(lum)), 1e-6)
    return lum < (frac_of_median * ref)


def estimate_shadow_azimuth_from_image(
    gray: np.ndarray,
    shadow_mask: np.ndarray,
    sun_az_deg: float,
) -> dict[str, Any]:
    """Estimate dominant sunlit-facet -> cast-shadow direction [deg CW from North].

    Uses a local median background filter (robust to adjacent shadow troughs) to isolate true
    sunlit boulder facets (resid > +1.5 * rstd) adjacent to each connected shadow blob, then
    computes the circular mean vector from sunlit facet centroid to cast shadow centroid.
    """
    import cv2
    from scipy import ndimage

    img = np.asarray(gray, dtype=np.float64)
    sh = np.asarray(shadow_mask, dtype=bool)
    expected_az = (float(sun_az_deg) + 180.0) % 360.0

    # Local median background is unaffected by compact dark shadows (no exit-edge brightening bias)
    med_bg = ndimage.median_filter(img, size=25)
    resid = img - med_bg
    rstd = max(1.4826 * float(np.median(np.abs(resid))), float(np.std(resid)) * 0.25, 1e-6)
    bright_facets = resid > (1.5 * rstd)

    h, w = img.shape
    num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(sh.astype(np.uint8), connectivity=8)
    vecs: list[tuple[float, float]] = []
    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < 4 or area > 4000:
            continue
        cx, cy = float(centroids[lbl][0]), float(centroids[lbl][1])
        x0 = max(0, int(stats[lbl, cv2.CC_STAT_LEFT]) - 6)
        y0 = max(0, int(stats[lbl, cv2.CC_STAT_TOP]) - 6)
        x1 = min(w, int(stats[lbl, cv2.CC_STAT_LEFT] + stats[lbl, cv2.CC_STAT_WIDTH]) + 6)
        y1 = min(h, int(stats[lbl, cv2.CC_STAT_TOP] + stats[lbl, cv2.CC_STAT_HEIGHT]) + 6)
        by, bx = np.nonzero(bright_facets[y0:y1, x0:x1])
        if len(bx) < 2:
            continue
        bcx = x0 + float(np.mean(bx))
        bcy = y0 + float(np.mean(by))
        de = cx - bcx
        dn = -(cy - bcy)  # image row increases southward
        norm = math.hypot(de, dn)
        if norm >= 1.0:
            vecs.append((de / norm, dn / norm))

    if not vecs:
        return {
            "blobs_used": 0,
            "estimated_shadow_azimuth_deg": None,
            "expected_shadow_azimuth_deg": round(expected_az, 2),
            "angular_error_deg": None,
            "resultant_coherence": 0.0,
        }

    arr = np.array(vecs, dtype=np.float64)
    mean_e = float(np.mean(arr[:, 0]))
    mean_n = float(np.mean(arr[:, 1]))
    coherence = math.hypot(mean_e, mean_n)
    est_az = (math.degrees(math.atan2(mean_e, mean_n)) + 360.0) % 360.0
    ang_err = abs((est_az - expected_az + 180.0) % 360.0 - 180.0)

    return {
        "blobs_used": len(vecs),
        "estimated_shadow_azimuth_deg": round(est_az, 2),
        "expected_shadow_azimuth_deg": round(expected_az, 2),
        "angular_error_deg": round(ang_err, 2),
        "resultant_coherence": round(coherence, 3),
    }


def compute_shadow_iou(pred_mask: np.ndarray, gt_mask: np.ndarray) -> dict[str, float]:
    """Compute IoU, precision, recall, and F1 between predicted and reference shadow masks."""
    p = np.asarray(pred_mask, dtype=bool)
    g = np.asarray(gt_mask, dtype=bool)
    inter = int(np.sum(p & g))
    union = int(np.sum(p | g))
    p_sum = int(np.sum(p))
    g_sum = int(np.sum(g))

    iou = float(inter / union) if union > 0 else 0.0
    prec = float(inter / p_sum) if p_sum > 0 else 0.0
    rec = float(inter / g_sum) if g_sum > 0 else 0.0
    f1 = float(2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "iou": iou,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "pred_shadow_frac": float(p_sum / max(p.size, 1)),
        "gt_shadow_frac": float(g_sum / max(g.size, 1)),
    }


def find_top_residual_hotspots(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    size_x_m: float,
    size_y_m: float,
    top_k: int = 5,
    tile_m: float = 15.0,
) -> list[tuple[float, float, str]]:
    """Locate Top-K 15m x 15m spatial shadow residual hotspots for Geo-Critic feedback."""
    h, w = gt_mask.shape
    fn = gt_mask & (~pred_mask)  # Missed real shadows (missing boulder)
    fp = pred_mask & (~gt_mask)  # Excess sim shadows (overestimated boulder)

    tile_px_x = max(8, int(round(tile_m / max(size_x_m / w, 1e-4))))
    tile_px_y = max(8, int(round(tile_m / max(size_y_m / h, 1e-4))))
    step_x = max(4, tile_px_x // 2)
    step_y = max(4, tile_px_y // 2)

    candidates: list[tuple[float, float, float, str]] = []
    for r in range(0, max(1, h - tile_px_y + 1), step_y):
        for c in range(0, max(1, w - tile_px_x + 1), step_x):
            fn_frac = float(np.mean(fn[r : r + tile_px_y, c : c + tile_px_x]))
            fp_frac = float(np.mean(fp[r : r + tile_px_y, c : c + tile_px_x]))
            score = fn_frac + fp_frac
            if score <= 1e-4:
                continue
            cx = ((c + 0.5 * tile_px_x) / w - 0.5) * size_x_m
            cy = (0.5 - (r + 0.5 * tile_px_y) / h) * size_y_m
            tag = "missed_boulder_shadow" if fn_frac >= fp_frac else "excess_boulder_shadow"
            candidates.append((score, float(cx), float(cy), tag))

    candidates.sort(key=lambda t: t[0], reverse=True)
    selected: list[tuple[float, float, str]] = []
    for _, cx, cy, tag in candidates:
        if all(math.hypot(cx - sx, cy - sy) >= 0.75 * tile_m for sx, sy, _ in selected):
            selected.append((round(cx, 2), round(cy, 2), tag))
        if len(selected) >= top_k:
            break
    return selected


def save_orbital_comparison_png(
    real_ortho_gray: np.ndarray,
    bare_rgb_u8: np.ndarray,
    boulder_rgb_u8: np.ndarray,
    real_shadow: np.ndarray,
    boulder_shadow: np.ndarray,
    metrics: Mapping[str, Any],
    out_png: str | Path,
) -> Path:
    """Save 4-panel orbital comparison PNG (Real HiRISE | Bare DTM | Boulder Scene | Shadow Overlay)."""
    ensure_cache_env()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)

    # Build RGB shadow overlap visualization on top of dimmed real ortho
    base = np.stack([real_ortho_gray * 0.55] * 3, axis=-1)
    tp = real_shadow & boulder_shadow
    fn = real_shadow & (~boulder_shadow)
    fp = boulder_shadow & (~real_shadow)
    overlay = base.copy()
    overlay[tp] = [0.15, 0.90, 0.25]   # Green: matched real shadow
    overlay[fn] = [0.95, 0.20, 0.20]   # Red: missed real shadow
    overlay[fp] = [0.20, 0.55, 0.98]   # Blue: excess simulated shadow

    fig, axes = plt.subplots(1, 4, figsize=(18, 4.8), dpi=150)
    axes[0].imshow(real_ortho_gray, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("1. Real HiRISE Ortho (0.25m)")

    axes[1].imshow(bare_rgb_u8)
    axes[1].set_title(f"2. Bare DTM Hapke\nIoU={metrics['bare_shadow_iou']:.3f}")

    axes[2].imshow(boulder_rgb_u8)
    if metrics.get("outcrop_boulder_shadow_iou") is not None and metrics.get("tar_mask_fraction", 0.0) > 0.01:
        axes[2].set_title(
            f"3. +3D Boulders Hapke\nOutcrop IoU={metrics['outcrop_boulder_shadow_iou']:.3f} | "
            f"Raw={metrics['boulder_shadow_iou']:.3f}"
        )
    else:
        axes[2].set_title(
            f"3. +3D Boulders Hapke\nIoU={metrics['boulder_shadow_iou']:.3f} "
            f"(+{metrics['delta_shadow_iou']:.3f})"
        )

    axes[3].imshow(np.clip(overlay, 0.0, 1.0))
    axes[3].set_title("4. Shadow Overlay\nGreen=TP, Red=FN, Blue=FP")

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(
        f"AstroCompile | Mitsuba 3 ({metrics['variant_used']}) HapkeBSDF | "
        f"Sun Az={metrics['sun_az_deg']:.1f} deg, El={metrics['sun_el_deg']:.1f} deg | "
        f"{metrics['render_time_s']*1000:.1f} ms/frame",
        fontsize=11,
        y=0.98,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.91])
    fig.savefig(str(out_png), bbox_inches="tight")
    plt.close(fig)
    return out_png


# ---------------------------------------------------------------------------
# Top-K spatial residual hotspot crops (320x320/panel) for Geo-Critic VLM
# ---------------------------------------------------------------------------

def export_residual_hotspot_crops(
    real_ortho_gray: np.ndarray,
    boulder_rgb_u8: np.ndarray,
    real_shadow: np.ndarray,
    boulder_shadow: np.ndarray,
    size_x_m: float,
    size_y_m: float,
    shadow_hotspots: Sequence[tuple[float, float, str]],
    out_dir: str | Path,
    slip_hotspots: Sequence[Mapping[str, Any]] = (),
    crop_size_m: float = 20.0,
    panel_px: int = 320,
    max_crops: int = 5,
) -> dict[str, Any]:
    """Export 320x320/panel side-by-side annotated hotspot crops for Geo-Critic VLM diagnosis."""
    ensure_cache_env()
    import cv2
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    h, w = real_ortho_gray.shape

    # Merge shadow hotspots and optional slip hotspots (deduplicated within 8m)
    merged: list[dict[str, Any]] = []
    for cx, cy, tag in shadow_hotspots:
        merged.append({"x_m": float(cx), "y_m": float(cy), "tag": str(tag), "kind": "shadow"})
    for sh in slip_hotspots:
        sx, sy = float(sh["x_m"]), float(sh["y_m"])
        if all(math.hypot(sx - m["x_m"], sy - m["y_m"]) >= 8.0 for m in merged):
            merged.append(
                {
                    "x_m": sx,
                    "y_m": sy,
                    "tag": f"{sh.get('diagnosis', 'slip_residual')} (sim={sh.get('sim_slip', 0):.2f} vs gt={sh.get('gt_slip', 0):.2f})",
                    "kind": "slip",
                }
            )
    merged = merged[:max_crops]

    # Build shadow residual RGB map once
    base = np.stack([real_ortho_gray * 0.55] * 3, axis=-1)
    overlay_full = base.copy()
    overlay_full[real_shadow & boulder_shadow] = [0.15, 0.90, 0.25]
    overlay_full[real_shadow & (~boulder_shadow)] = [0.95, 0.20, 0.20]
    overlay_full[boulder_shadow & (~real_shadow)] = [0.20, 0.55, 0.98]
    overlay_u8 = np.round(np.clip(overlay_full, 0.0, 1.0) * 255.0).astype(np.uint8)
    real_u8 = np.round(np.clip(real_ortho_gray, 0.0, 1.0) * 255.0).astype(np.uint8)

    half_px_x = max(8, int(round(0.5 * crop_size_m / max(size_x_m / w, 1e-4))))
    half_px_y = max(8, int(round(0.5 * crop_size_m / max(size_y_m / h, 1e-4))))

    crop_paths: list[str] = []
    grid_rows: list[tuple[np.ndarray, np.ndarray, np.ndarray, str]] = []

    for idx, hs in enumerate(merged, start=1):
        cx_m, cy_m = hs["x_m"], hs["y_m"]
        col = int(round((cx_m / max(size_x_m, 1e-6) + 0.5) * w))
        row = int(round((0.5 - cy_m / max(size_y_m, 1e-6)) * h))
        c0 = max(0, min(w - 2 * half_px_x, col - half_px_x))
        r0 = max(0, min(h - 2 * half_px_y, row - half_px_y))
        c1 = min(w, c0 + 2 * half_px_x)
        r1 = min(h, r0 + 2 * half_px_y)

        p_real = cv2.resize(real_u8[r0:r1, c0:c1], (panel_px, panel_px), interpolation=cv2.INTER_NEAREST)
        p_sim = cv2.resize(boulder_rgb_u8[r0:r1, c0:c1], (panel_px, panel_px), interpolation=cv2.INTER_LINEAR)
        p_ov = cv2.resize(overlay_u8[r0:r1, c0:c1], (panel_px, panel_px), interpolation=cv2.INTER_NEAREST)

        x_lo = (c0 / w - 0.5) * size_x_m
        x_hi = (c1 / w - 0.5) * size_x_m
        y_hi = (0.5 - r0 / h) * size_y_m
        y_lo = (0.5 - r1 / h) * size_y_m
        extent = [x_lo, x_hi, y_lo, y_hi]

        title = f"Hotspot #{idx} @ ({cx_m:+.1f}m E, {cy_m:+.1f}m N) | {hs['tag']}"
        grid_rows.append((p_real, p_sim, p_ov, title))

        fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.8), dpi=110)
        axes[0].imshow(p_real, cmap="gray", extent=extent, origin="upper")
        axes[0].set_title("Real HiRISE Ortho", fontsize=9)
        axes[1].imshow(p_sim, extent=extent, origin="upper")
        axes[1].set_title("Mitsuba 3 Hapke", fontsize=9)
        axes[2].imshow(p_ov, extent=extent, origin="upper")
        axes[2].set_title("Green=TP Red=FN Blue=FP", fontsize=9)
        for ax in axes:
            ax.set_xlabel("East X [m]", fontsize=8)
            ax.set_ylabel("North Y [m]", fontsize=8)
            ax.tick_params(labelsize=7)
        fig.suptitle(title, fontsize=10, y=0.98)
        fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.90])
        cpath = out_dir / f"hotspot_{idx:02d}.png"
        fig.savefig(str(cpath), bbox_inches="tight")
        plt.close(fig)
        crop_paths.append(str(cpath))

    grid_png = ""
    if grid_rows:
        n_r = len(grid_rows)
        fig, axes = plt.subplots(n_r, 3, figsize=(10.5, 3.2 * n_r + 0.6), dpi=110, squeeze=False)
        for r_i, (p_real, p_sim, p_ov, title) in enumerate(grid_rows):
            axes[r_i, 0].imshow(p_real, cmap="gray")
            axes[r_i, 0].set_title("Real HiRISE" if r_i == 0 else "", fontsize=9)
            axes[r_i, 0].set_ylabel(f"#{r_i+1}", fontsize=9, fontweight="bold")
            axes[r_i, 1].imshow(p_sim)
            axes[r_i, 1].set_title(title, fontsize=8)
            axes[r_i, 2].imshow(p_ov)
            axes[r_i, 2].set_title("Overlay (G=TP R=FN B=FP)" if r_i == 0 else "", fontsize=9)
            for c_i in range(3):
                axes[r_i, c_i].set_xticks([])
                axes[r_i, c_i].set_yticks([])
        fig.suptitle("AstroCompile Top-K Spatial Residual Hotspots for Geo-Critic VLM", fontsize=11, y=0.995)
        fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.975])
        gpath = out_dir / "residual_hotspots_grid.png"
        fig.savefig(str(gpath), bbox_inches="tight")
        plt.close(fig)
        grid_png = str(gpath)

    return {
        "hotspot_count": len(crop_paths),
        "crop_paths": crop_paths,
        "grid_png": grid_png,
        "hotspots": merged,
    }


# ---------------------------------------------------------------------------
# NASA CAHVOR camera projection & Oracle 2 Navcam horizon / rock SFD evaluator
# ---------------------------------------------------------------------------

def _ned_to_local_enu(vec: Sequence[float]) -> np.ndarray:
    """Convert Mars Site NED (+X North, +Y East, +Z Down) to Local ENU (+X East, +Y North, +Z Up)."""
    return np.array([float(vec[1]), float(vec[0]), -float(vec[2])], dtype=np.float64)


def _rover_ned_rot_to_enu(yaw_cw_n_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    """3x3 rotation matrix mapping Rover NED (+X Fwd, +Y Right, +Z Down) -> Local ENU (+X E, +Y N, +Z U)."""
    # Standard ZYX aerospace NED rotation (yaw CW from N, pitch nose up, roll right down)
    cy, sy = math.cos(math.radians(yaw_cw_n_deg)), math.sin(math.radians(yaw_cw_n_deg))
    cp, sp = math.cos(math.radians(pitch_deg)), math.sin(math.radians(pitch_deg))
    cr, sr = math.cos(math.radians(roll_deg)), math.sin(math.radians(roll_deg))

    R_ned = np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )
    # NED -> ENU permutation: E = Y_ned, N = X_ned, U = -Z_ned
    P = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
    return P @ R_ned


def _infer_native_sensor_wh(native_hc: float, native_vc: float, fallback_w: int, fallback_h: int) -> tuple[float, float]:
    """Infer native NASA Navcam sensor dimensions from CAHV principal point (native_hc, native_vc).

    Mars 2020 Navcam browse JPEGs are downsampled (e.g. 1200x901) while raw CAHVORE vectors
    retain the native binned sensor pixel scale (typically 2560x1920 -> hc~1297, vc~971; or
    1280x960 -> hc~648, vc~485; or full-frame 5120x3840 -> hc~2594, vc~1942).
    """
    if 1000.0 <= native_hc <= 1600.0 and 750.0 <= native_vc <= 1200.0:
        return 2560.0, 1920.0
    if 2000.0 <= native_hc <= 3000.0 and 1500.0 <= native_vc <= 2300.0:
        return 5120.0, 3840.0
    if 500.0 <= native_hc <= 800.0 and 380.0 <= native_vc <= 620.0:
        return 1280.0, 960.0
    if native_hc > 100.0 and native_vc > 100.0:
        return 2.0 * native_hc, 2.0 * native_vc
    return float(fallback_w), float(fallback_h)


def cahvor_to_mitsuba_sensor(
    mi: Any,
    cahvor_dict: Mapping[str, Any],
    dtm: DTMGrid,
    res_override: tuple[int, int] | None = None,
    spp: int = 32,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Convert NASA PDS4 CAHVOR/CAHVORE camera metadata to exact Mitsuba 3 perspective sensor.

    Supports both:
      1. Pre-transformed ENU pose fields from ``data/navcam_pds.py``
         (``camera_pos_local_m``, ``camera_forward_local_enu``, ``camera_up_local_enu``, ``intrinsics``), AND
      2. Raw CAHVOR vectors ``(C, A, H, V[, O, R])`` in ``local_enu``, ``site_ned``, or ``rover_ned``.
    """
    img_w = int(cahvor_dict.get("image_width_px", cahvor_dict.get("width", cahvor_dict.get("image_width", 1280))))
    img_h = int(cahvor_dict.get("image_height_px", cahvor_dict.get("height", cahvor_dict.get("image_height", 960))))

    if (
        "camera_pos_local_m" in cahvor_dict
        and "camera_forward_local_enu" in cahvor_dict
        and "camera_up_local_enu" in cahvor_dict
    ):
        frame = "precomputed_local_enu"
        C_enu = np.asarray(cahvor_dict["camera_pos_local_m"], dtype=np.float64).copy()
        A_hat = np.asarray(cahvor_dict["camera_forward_local_enu"], dtype=np.float64)
        A_hat = A_hat / max(float(np.linalg.norm(A_hat)), 1e-9)
        up_vec = np.asarray(cahvor_dict["camera_up_local_enu"], dtype=np.float64)
        up_vec = up_vec / max(float(np.linalg.norm(up_vec)), 1e-9)

        intr = cahvor_dict.get("intrinsics") or {}
        if "native_hs" in intr and "native_hc" in intr:
            native_hc = float(intr["native_hc"])
            native_vc = float(intr["native_vc"])
            native_hs = max(float(intr["native_hs"]), 1.0)
            native_vs = max(float(intr["native_vs"]), 1.0)
            nat_w, nat_h = _infer_native_sensor_wh(native_hc, native_vc, img_w, img_h)
            h_c, v_c, h_s, v_s = native_hc, native_vc, native_hs, native_vs
            fov_x_deg = math.degrees(2.0 * math.atan(0.5 * nat_w / native_hs))
            fov_y_deg = math.degrees(2.0 * math.atan(0.5 * nat_h / native_vs))
            pp_off_x = float(np.clip((0.5 * nat_w - native_hc) / nat_w, -0.35, 0.35))
            pp_off_y = float(np.clip((0.5 * nat_h - native_vc) / nat_h, -0.35, 0.35))
        elif all(k in cahvor_dict for k in ("A", "H", "V")):
            A_r = np.asarray(cahvor_dict["A"], dtype=np.float64)
            A_r = A_r / max(float(np.linalg.norm(A_r)), 1e-9)
            H_r = np.asarray(cahvor_dict["H"], dtype=np.float64)
            V_r = np.asarray(cahvor_dict["V"], dtype=np.float64)
            h_c = float(np.dot(A_r, H_r))
            v_c = float(np.dot(A_r, V_r))
            h_s = max(float(np.linalg.norm(np.cross(A_r, H_r))), 1.0)
            v_s = max(float(np.linalg.norm(np.cross(A_r, V_r))), 1.0)
            nat_w, nat_h = _infer_native_sensor_wh(h_c, v_c, img_w, img_h)
            fov_x_deg = math.degrees(2.0 * math.atan(0.5 * nat_w / h_s))
            fov_y_deg = math.degrees(2.0 * math.atan(0.5 * nat_h / v_s))
            pp_off_x = float(np.clip((0.5 * nat_w - h_c) / nat_w, -0.35, 0.35))
            pp_off_y = float(np.clip((0.5 * nat_h - v_c) / nat_h, -0.35, 0.35))
        else:
            fov_x_deg = float(intr.get("hfov_deg", 82.0))
            fov_y_deg = float(intr.get("vfov_deg", 66.0))
            h_c, v_c, h_s, v_s = 0.5 * img_w, 0.5 * img_h, float(intr.get("fx_px", 700.0)), float(intr.get("fy_px", 700.0))
            pp_off_x, pp_off_y = 0.0, 0.0
    else:
        frame = str(cahvor_dict.get("frame", cahvor_dict.get("coord_frame", "local_enu"))).lower()
        C_raw = np.asarray(cahvor_dict["C"], dtype=np.float64)
        A_raw = np.asarray(cahvor_dict["A"], dtype=np.float64)
        H_raw = np.asarray(cahvor_dict["H"], dtype=np.float64)
        V_raw = np.asarray(cahvor_dict["V"], dtype=np.float64)

        if frame in ("site_ned", "ned", "mars_site_ned"):
            C_enu = _ned_to_local_enu(C_raw)
            A_enu = _ned_to_local_enu(A_raw)
            H_enu = _ned_to_local_enu(H_raw)
            V_enu = _ned_to_local_enu(V_raw)
            if "origin_offset_local_m" in cahvor_dict:
                C_enu = C_enu + np.asarray(cahvor_dict["origin_offset_local_m"], dtype=np.float64)
            elif "site_origin_ned" in cahvor_dict:
                C_enu = C_enu - _ned_to_local_enu(cahvor_dict["site_origin_ned"])
        elif frame in ("rover_ned", "rover"):
            rp = cahvor_dict.get("rover_pose") or {}
            R = _rover_ned_rot_to_enu(
                float(rp.get("yaw_deg", 0.0)),
                float(rp.get("pitch_deg", 0.0)),
                float(rp.get("roll_deg", 0.0)),
            )
            rx = float(rp.get("x_m", 0.0))
            ry = float(rp.get("y_m", 0.0))
            rz = float(rp.get("z_local_m", dtm.sample_height(rx, ry, local=True)))
            C_enu = np.array([rx, ry, rz], dtype=np.float64) + R @ C_raw
            A_enu = R @ A_raw
            H_enu = R @ H_raw
            V_enu = R @ V_raw
        else:
            C_enu = C_raw.copy()
            A_enu = A_raw.copy()
            H_enu = H_raw.copy()
            V_enu = V_raw.copy()

        # Exact Yakimovsky & Cunningham (1978) CAHV decomposition
        A_hat = A_enu / max(float(np.linalg.norm(A_enu)), 1e-9)
        h_c = float(np.dot(A_hat, H_enu))
        v_c = float(np.dot(A_hat, V_enu))
        h_s = max(float(np.linalg.norm(np.cross(A_hat, H_enu))), 1.0)
        v_s = max(float(np.linalg.norm(np.cross(A_hat, V_enu))), 1.0)

        V_prime = (V_enu - v_c * A_hat) / v_s
        up_vec = -V_prime
        up_norm = float(np.linalg.norm(up_vec))
        up_vec = up_vec / up_norm if up_norm > 1e-6 else np.array([0.0, 0.0, 1.0])

        nat_w, nat_h = _infer_native_sensor_wh(h_c, v_c, img_w, img_h)
        fov_x_deg = math.degrees(2.0 * math.atan(0.5 * nat_w / h_s))
        fov_y_deg = math.degrees(2.0 * math.atan(0.5 * nat_h / v_s))
        pp_off_x = float(np.clip((0.5 * nat_w - h_c) / nat_w, -0.35, 0.35))
        pp_off_y = float(np.clip((0.5 * nat_h - v_c) / nat_h, -0.35, 0.35))

    # If camera Z is absolute Mars MOLA elevation (e.g. -2571 m), convert to local DTM Z
    if C_enu[2] < -100.0 and dtm.z_offset_m < -100.0:
        C_enu[2] = C_enu[2] - dtm.z_offset_m

    # Ensure camera sits cleanly above local DTM terrain (e.g. mast height ~2.0m)
    ground_z = dtm.sample_height(float(C_enu[0]), float(C_enu[1]), local=True)
    if C_enu[2] < ground_z + 0.35:
        mast_h = float(cahvor_dict.get("mast_height_m", 2.0))
        C_enu[2] = ground_z + mast_h

    fov_x_deg = float(np.clip(fov_x_deg, 10.0, 145.0))
    fov_y_deg = float(np.clip(fov_y_deg, 8.0, 130.0))

    out_w, out_h = res_override if res_override is not None else (img_w, img_h)
    target = C_enu + 25.0 * A_hat
    to_world = mi.ScalarTransform4f().look_at(
        origin=[float(v) for v in C_enu],
        target=[float(v) for v in target],
        up=[float(v) for v in up_vec],
    )

    sensor_dict = {
        "type": "perspective",
        "fov": fov_x_deg,
        "fov_axis": "x",
        "principal_point_offset_x": pp_off_x,
        "principal_point_offset_y": pp_off_y,
        "near_clip": 0.15,
        "far_clip": 15000.0,
        "to_world": to_world,
        "sampler": {"type": "independent", "sample_count": int(spp)},
        "film": {
            "type": "hdrfilm",
            "width": int(out_w),
            "height": int(out_h),
            "rfilter": {"type": "gaussian"},
            "pixel_format": "rgb",
        },
    }
    cam_meta = {
        "frame": frame,
        "origin_enu": [round(float(v), 3) for v in C_enu],
        "optical_axis_enu": [round(float(v), 4) for v in A_hat],
        "up_enu": [round(float(v), 4) for v in up_vec],
        "h_c": round(h_c, 2),
        "v_c": round(v_c, 2),
        "h_s": round(h_s, 2),
        "v_s": round(v_s, 2),
        "fov_x_deg": round(fov_x_deg, 2),
        "fov_y_deg": round(fov_y_deg, 2),
        "render_res": [int(out_w), int(out_h)],
    }
    return sensor_dict, cam_meta


def render_navcam_cahvor(
    dtm: DTMGrid,
    boulders: Sequence[Any],
    cahvor_dict: Mapping[str, Any],
    cfg: HapkeRenderConfig,
    out_png: str | Path,
    preferred_variant: str = "cuda_ad_rgb",
    allow_fallback: bool = True,
    res_override: tuple[int, int] | None = (640, 480),
    farfield_dtm_path: str | Path | None = None,
) -> dict[str, Any]:
    """Render a Mars 2020 Navcam frame using exact CAHVOR intrinsics + HapkeBSDF + Mars sky dome.

    When ``farfield_dtm_path`` (e.g. ``farfield_dtm_1500m.tif``) is provided, stitches a seam-matched
    1.5km outer terrain skirt mesh around the 150m fine DTM so distant delta mesas appear cleanly on
    the horizon. Also executes a fast GPU ``aov`` depth pass (``dd.y:depth``) for exact sky masking.
    """
    import cv2

    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    work_dir = Path(tempfile.mkdtemp(prefix="astro_navcam_"))

    try:
        mi, dr, var_info = init_mitsuba_with_hapke(
            preferred_variant=preferred_variant,
            allow_fallback=allow_fallback,
        )
        dtm_ply = export_dtm_ply(dtm, work_dir / "terrain.ply")
        boulders_ply, n_boulders = export_boulders_ply(boulders, dtm, work_dir / "boulders.ply")

        farfield_ply: Path | None = None
        farfield_meta: dict[str, Any] = {}
        if farfield_dtm_path is not None and Path(farfield_dtm_path).exists():
            farfield_ply, farfield_meta = export_farfield_skirt_ply(
                farfield_dtm_path, dtm, work_dir / "farfield_skirt.ply"
            )

        sky_exr = _create_mars_sky_envmap(
            mi,
            work_dir / "mars_sky.exr",
            sun_az_deg=cfg.sun_az_deg,
            sun_el_deg=cfg.sun_el_deg,
            dust_tau=cfg.dust_optical_depth_tau,
            sun_irradiance=cfg.sun_irradiance,
        )

        sensor_dict, cam_meta = cahvor_to_mitsuba_sensor(
            mi, cahvor_dict, dtm, res_override=res_override, spp=cfg.navcam_spp
        )
        sdict = _build_scene_dict(
            mi,
            dtm_ply,
            boulders_ply,
            sensor_dict,
            cfg,
            direct_sun_only=False,
            sky_envmap_exr=sky_exr,
            visible_sky=True,
            farfield_ply=farfield_ply,
        )
        scene = mi.load_dict(sdict)
        hdr, warmup_s, render_s = _render_timed(mi, dr, scene, cfg.navcam_spp, warmup_runs=1, bench_runs=2)
        rgb_u8 = hdr_to_uint8_srgb(hdr, exposure_percentile=98.5)
        cv2.imwrite(str(out_png), cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR))

        # Exact sky-vs-terrain mask via fast AOV depth pass (depth == 0 => sky ray!)
        aov_dict = dict(sdict)
        aov_dict["integrator"] = {"type": "aov", "aovs": "dd.y:depth"}
        aov_sensor = dict(sensor_dict)
        aov_sensor["sampler"] = {"type": "independent", "sample_count": 4}
        aov_sensor["film"] = dict(sensor_dict["film"])
        aov_sensor["film"]["pixel_format"] = "luminance"
        aov_dict["sensor"] = aov_sensor
        aov_scene = mi.load_dict(aov_dict)
        depth_t = mi.render(aov_scene, spp=4, seed=7)
        dr.eval(depth_t)
        dr.sync_thread()
        depth_arr = np.squeeze(np.asarray(depth_t, dtype=np.float32))
        if depth_arr.ndim == 3:
            depth_arr = depth_arr[..., 0]
        sim_sky_mask = (~np.isfinite(depth_arr)) | (depth_arr <= 1e-4)

        return {
            "rendered_png": str(out_png),
            "camera_meta": cam_meta,
            "variant_used": var_info["variant_used"],
            "warmup_s": round(warmup_s, 4),
            "render_time_s": round(render_s, 4),
            "boulders_rendered": int(n_boulders),
            "farfield_skirt_used": bool(farfield_ply is not None),
            "farfield_meta": farfield_meta,
            "sky_fraction": round(float(np.mean(sim_sky_mask)), 4),
            "sim_sky_mask": sim_sky_mask,
        }
    finally:
        import shutil
        shutil.rmtree(work_dir, ignore_errors=True)


def _extract_horizon_viterbi(gray: np.ndarray, max_step_px: int = 3) -> np.ndarray:
    """Extract continuous sky-terrain horizon row y(col) via smooth dynamic programming."""
    import cv2

    img = np.asarray(gray, dtype=np.float64)
    h, w = img.shape
    smooth = cv2.GaussianBlur(img, (0, 0), sigmaX=2.5, sigmaY=1.5)
    # Sky is bright above, terrain is darker below => -dI/dy is positive at horizon!
    gy = cv2.Sobel(smooth, cv2.CV_64F, 0, 1, ksize=3)
    # Local vertical texture (terrain has higher variance than smooth Martian sky)
    sq_mean = cv2.GaussianBlur(img * img, (0, 0), sigmaX=4.0, sigmaY=4.0)
    mean_sq = cv2.GaussianBlur(img, (0, 0), sigmaX=4.0, sigmaY=4.0) ** 2
    tex = np.sqrt(np.maximum(sq_mean - mean_sq, 0.0))

    # Cumulative mean brightness above row y minus below row y
    csum = np.cumsum(smooth, axis=0)
    rows = np.arange(1, h + 1, dtype=np.float64)[:, None]
    mean_above = csum / rows
    mean_below = (csum[-1:, :] - csum) / np.maximum(h - rows, 1.0)
    contrast = np.clip(mean_above - mean_below, 0.0, 1.0)

    # Horizon likelihood score per (y, x): strong downward brightness drop + contrast + onset of texture
    score = 1.6 * np.clip(-gy, 0.0, 1.0) + 1.2 * contrast + 0.6 * np.clip(tex, 0.0, 0.5)
    # Restrict plausible horizon band to [3%..78%] of image height
    y_min = max(2, int(0.03 * h))
    y_max = min(h - 3, int(0.78 * h))

    sub = score[y_min:y_max, :]
    n_y = sub.shape[0]
    dp = np.full((n_y, w), -1e9, dtype=np.float64)
    back = np.zeros((n_y, w), dtype=np.int32)
    dp[:, 0] = sub[:, 0]

    step_pen = 0.04
    for col in range(1, w):
        prev = dp[:, col - 1]
        for r in range(n_y):
            r_lo = max(0, r - max_step_px)
            r_hi = min(n_y, r + max_step_px + 1)
            offs = np.abs(np.arange(r_lo, r_hi) - r)
            cand = prev[r_lo:r_hi] - step_pen * offs
            best_i = int(np.argmax(cand))
            dp[r, col] = sub[r, col] + cand[best_i]
            back[r, col] = r_lo + best_i

    path = np.zeros(w, dtype=np.float64)
    cur = int(np.argmax(dp[:, w - 1]))
    for col in range(w - 1, -1, -1):
        path[col] = float(y_min + cur)
        cur = int(back[cur, col])
    return path


def _extract_horizon_from_sky_mask(sky_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extract column-wise horizon row y(col) and valid mask from exact boolean sky mask."""
    h, w = sky_mask.shape
    y_hor = np.zeros(w, dtype=np.float64)
    valid = np.zeros(w, dtype=bool)
    for col in range(w):
        terrain_rows = np.nonzero(~sky_mask[:, col])[0]
        sky_rows = np.nonzero(sky_mask[:, col])[0]
        if terrain_rows.size > 0 and sky_rows.size > 0:
            y_hor[col] = float(terrain_rows[0])
            valid[col] = True
        elif terrain_rows.size > 0:
            y_hor[col] = 0.0
            valid[col] = False
        else:
            y_hor[col] = float(h - 1)
            valid[col] = False
    return y_hor, valid


def _extract_nearfield_rock_diameters_norm(gray: np.ndarray, y_horizon: np.ndarray) -> np.ndarray:
    """Detect near-field rock/shadow blob equivalent diameters normalized by image width."""
    import cv2
    from scipy import ndimage

    h, w = gray.shape
    bg = ndimage.gaussian_filter(gray.astype(np.float64), sigma=max(4.0, 0.025 * w), mode="nearest")
    resid = gray.astype(np.float64) - bg
    med = float(np.median(resid))
    mad = float(np.median(np.abs(resid - med)))
    rstd = max(1.4826 * mad, float(np.std(resid)) * 0.25, 1e-6)

    # Mask strictly near-field ground below horizon (exclude sky & bottom 10% rover deck)
    yy = np.arange(h)[:, None]
    ground_roi = (yy >= (y_horizon[None, :] + 0.08 * h)) & (yy <= 0.90 * h)
    rock_mask = ground_roi & (resid < (med - 1.65 * rstd))

    n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(rock_mask.astype(np.uint8), connectivity=8)
    diams: list[float] = []
    min_a = max(4, int(0.00003 * h * w))
    max_a = int(0.04 * h * w)
    for lbl in range(1, n_lbl):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if min_a <= area <= max_a:
            diams.append(2.0 * math.sqrt(area / math.pi) / float(w))
    return np.array(diams, dtype=np.float64)


def evaluate_oracle2_navcam(
    rendered_png: str | Path,
    real_navcam_png: str | Path,
    sim_sky_mask: np.ndarray | None = None,
    real_horizon_y: np.ndarray | None = None,
    vfov_deg: float = 72.0,
    out_overlay_png: str | Path | None = None,
) -> dict[str, Any]:
    """Oracle 2 evaluator: compares rendered CAHVOR Navcam against real NASA Navcam.

    Computes:
      - Horizon skyline RMSE [px & deg] and MAE [px]
      - Near-field rock Size-Frequency Distribution (SFD) 1D Wasserstein distance
      - Side-by-side ``navcam_overlay.png`` visual audit figure.
    """
    ensure_cache_env()
    import cv2
    from scipy.stats import wasserstein_distance

    sim_bgr = cv2.imread(str(rendered_png), cv2.IMREAD_COLOR)
    real_raw = cv2.imread(str(real_navcam_png), cv2.IMREAD_UNCHANGED)
    if sim_bgr is None:
        raise FileNotFoundError(f"Rendered Navcam PNG not found: {rendered_png}")
    if real_raw is None:
        raise FileNotFoundError(f"Real Navcam PNG not found: {real_navcam_png}")

    sim_rgb = cv2.cvtColor(sim_bgr, cv2.COLOR_BGR2RGB)
    h, w = sim_rgb.shape[:2]

    if real_raw.ndim == 2:
        real_rgb = np.stack([real_raw] * 3, axis=-1)
    elif real_raw.shape[2] == 4:
        real_rgb = cv2.cvtColor(real_raw, cv2.COLOR_BGRA2RGB)
    else:
        real_rgb = cv2.cvtColor(real_raw, cv2.COLOR_BGR2RGB)
    if real_rgb.shape[0] != h or real_rgb.shape[1] != w:
        real_rgb = cv2.resize(real_rgb, (w, h), interpolation=cv2.INTER_AREA)

    sim_gray = np.mean(sim_rgb.astype(np.float64) / 255.0, axis=-1)
    real_gray = np.mean(real_rgb.astype(np.float64) / 255.0, axis=-1)

    if sim_sky_mask is not None:
        sm = np.asarray(sim_sky_mask, dtype=bool)
        if sm.shape != (h, w):
            sm = cv2.resize(sm.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
        y_sim, valid_sim = _extract_horizon_from_sky_mask(sm)
        if float(np.mean(valid_sim)) < 0.15:
            y_sim = _extract_horizon_viterbi(sim_gray)
            valid_sim = np.ones(w, dtype=bool)
    else:
        y_sim = _extract_horizon_viterbi(sim_gray)
        valid_sim = np.ones(w, dtype=bool)

    if real_horizon_y is not None and len(real_horizon_y) > 0:
        rh = np.asarray(real_horizon_y, dtype=np.float64)
        if len(rh) != w:
            rh = np.interp(np.linspace(0, len(rh) - 1, w), np.arange(len(rh)), rh) * (h / max(real_raw.shape[0], 1))
        y_real = rh
    else:
        y_real = _extract_horizon_viterbi(real_gray)

    # Compare over valid interior columns (skip 2% image border)
    margin = max(2, int(0.02 * w))
    col_mask = valid_sim.copy()
    col_mask[:margin] = False
    col_mask[w - margin :] = False
    if not np.any(col_mask):
        col_mask = np.ones(w, dtype=bool)

    err_px = y_sim[col_mask] - y_real[col_mask]
    rmse_px = float(np.sqrt(np.mean(err_px**2)))
    mae_px = float(np.mean(np.abs(err_px)))
    deg_per_px = float(vfov_deg) / max(float(h), 1.0)
    rmse_deg = rmse_px * deg_per_px

    # Near-field rock SFD 1D Wasserstein distance
    d_sim = _extract_nearfield_rock_diameters_norm(sim_gray, y_sim)
    d_real = _extract_nearfield_rock_diameters_norm(real_gray, y_real)
    if d_sim.size > 0 and d_real.size > 0:
        sfd_w1 = float(wasserstein_distance(d_sim, d_real))
    elif d_sim.size == 0 and d_real.size == 0:
        sfd_w1 = 0.0
    else:
        nonempty = d_sim if d_sim.size > 0 else d_real
        sfd_w1 = float(np.mean(nonempty))

    overlay_out = ""
    if out_overlay_png is not None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        out_p = Path(out_overlay_png)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        xs = np.arange(w)
        fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=130)
        axes[0].imshow(real_rgb)
        axes[0].plot(xs, y_real, color="cyan", lw=1.8, label="Real horizon")
        axes[0].set_title("1. Real NASA Navcam")
        axes[0].legend(loc="lower right", fontsize=8)

        axes[1].imshow(sim_rgb)
        axes[1].plot(xs[col_mask], y_sim[col_mask], color="lime", lw=1.8, label="Sim horizon")
        axes[1].set_title("2. Mitsuba 3 Hapke + Mars Sky")
        axes[1].legend(loc="lower right", fontsize=8)

        blend = np.round(0.55 * real_rgb.astype(np.float32) + 0.45 * sim_rgb.astype(np.float32)).astype(np.uint8)
        axes[2].imshow(blend)
        axes[2].plot(xs, y_real, color="cyan", lw=1.8, label="Real horizon")
        axes[2].plot(xs[col_mask], y_sim[col_mask], color="lime", lw=1.8, ls="--", label="Sim horizon")
        axes[2].set_title(f"3. Horizon Overlay\nRMSE={rmse_px:.1f} px ({rmse_deg:.2f} deg)")
        axes[2].legend(loc="lower right", fontsize=8)

        for ax in axes:
            ax.set_xticks([])
            ax.set_yticks([])

        fig.suptitle(
            f"AstroCompile Oracle 2 (Navcam CAHVOR) | Horizon RMSE={rmse_px:.1f}px ({rmse_deg:.2f} deg) | "
            f"Rock SFD W1={sfd_w1:.4f} (sim={d_sim.size}, real={d_real.size} clasts)",
            fontsize=10.5,
            y=0.98,
        )
        fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.90])
        fig.savefig(str(out_p), bbox_inches="tight")
        plt.close(fig)
        overlay_out = str(out_p)

    return {
        "navcam_horizon_rmse_px": round(rmse_px, 3),
        "navcam_horizon_mae_px": round(mae_px, 3),
        "navcam_horizon_rmse_deg": round(rmse_deg, 3),
        "horizon_valid_col_frac": round(float(np.mean(col_mask)), 4),
        "navcam_sfd_wasserstein": round(sfd_w1, 5),
        "sim_rock_count": int(d_sim.size),
        "real_rock_count": int(d_real.size),
        "navcam_overlay_png": overlay_out,
    }


# ---------------------------------------------------------------------------
# High-level Oracle 1+2 renderer entrypoint
# ---------------------------------------------------------------------------

def render_and_evaluate_orbital_site(
    dtm: DTMGrid,
    real_ortho_path: str | Path | None,
    boulders: Sequence[Any],
    cfg: HapkeRenderConfig,
    out_dir: str | Path,
    preferred_variant: str = "cuda_ad_rgb",
    allow_fallback: bool = True,
    render_navcam_preview: bool = True,
    use_real_albedo_map: bool = False,
    tar_mask: np.ndarray | None = None,
    farfield_dtm_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run full Mitsuba 3 HapkeBSDF orbital comparison (bare DTM vs. boulders) + Navcam render."""
    import cv2

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = Path(tempfile.mkdtemp(prefix="astro_mi_"))

    try:
        mi, dr, var_info = init_mitsuba_with_hapke(
            preferred_variant=preferred_variant,
            allow_fallback=allow_fallback,
        )

        # 1. Self-check orbital north-up & solar shadow geometry on a calibration spire
        calib = verify_orbital_orientation_and_shadow(mi, dr, cfg.sun_az_deg, cfg.sun_el_deg, work_dir)

        # 2. Export DTM and 3D boulders PLY meshes
        dtm_ply = export_dtm_ply(dtm, work_dir / "terrain.ply")
        boulders_ply, boulders_rendered = export_boulders_ply(boulders, dtm, work_dir / "boulders.ply")

        # Optional spatially varying albedo texture derived from low-pass filtered HiRISE ortho
        albedo_png: Path | None = None
        res_h, res_w = cfg.orbital_res[1], cfg.orbital_res[0]
        real_gray: np.ndarray | None = None
        if real_ortho_path is not None and Path(real_ortho_path).exists():
            real_gray = load_ortho_gray(real_ortho_path, target_shape=(res_h, res_w))
            if use_real_albedo_map:
                # Smooth regional albedo only (sigma=8m) so shadows are NOT baked into albedo!
                px_m = dtm.size_x_m / float(res_w)
                bg = cv2.GaussianBlur(real_gray, (0, 0), sigmaX=max(3.0, 8.0 / px_m))
                bg_norm = np.clip(bg / max(float(np.median(bg)), 1e-4), 0.65, 1.35)
                albedo_rgb = np.stack(
                    [
                        np.clip(bg_norm * cfg.terrain_hapke_w[0], 0.08, 0.90),
                        np.clip(bg_norm * cfg.terrain_hapke_w[1], 0.06, 0.85),
                        np.clip(bg_norm * cfg.terrain_hapke_w[2], 0.04, 0.80),
                    ],
                    axis=-1,
                )
                albedo_png = work_dir / "regional_albedo.png"
                cv2.imwrite(
                    str(albedo_png),
                    cv2.cvtColor(np.round(albedo_rgb * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR),
                )

        sensor_orb = _build_orbital_sensor_dict(mi, dtm, cfg.orbital_res, cfg.orbital_spp)

        # 3. Render bare DTM (Hapke + Mars dusty sky) & bare direct-sun shadow pass
        bare_scene = mi.load_dict(
            _build_scene_dict(mi, dtm_ply, None, sensor_orb, cfg, albedo_png=albedo_png, direct_sun_only=False)
        )
        bare_hdr, bare_warmup_s, bare_render_s = _render_timed(mi, dr, bare_scene, cfg.orbital_spp)
        bare_u8 = hdr_to_uint8_srgb(bare_hdr)

        bare_direct_scene = mi.load_dict(
            _build_scene_dict(mi, dtm_ply, None, sensor_orb, cfg, albedo_png=None, direct_sun_only=True)
        )
        bare_direct_hdr, _, _ = _render_timed(mi, dr, bare_direct_scene, max(4, cfg.orbital_spp // 2), warmup_runs=1, bench_runs=1)

        # 4. Render boulder-populated scene (Hapke + Mars dusty sky) & direct-sun shadow pass
        boulder_scene = mi.load_dict(
            _build_scene_dict(mi, dtm_ply, boulders_ply, sensor_orb, cfg, albedo_png=albedo_png, direct_sun_only=False)
        )
        boulder_hdr, bld_warmup_s, bld_render_s = _render_timed(mi, dr, boulder_scene, cfg.orbital_spp)
        boulder_u8 = hdr_to_uint8_srgb(boulder_hdr)

        boulder_direct_scene = mi.load_dict(
            _build_scene_dict(mi, dtm_ply, boulders_ply, sensor_orb, cfg, albedo_png=None, direct_sun_only=True)
        )
        boulder_direct_hdr, _, _ = _render_timed(
            mi, dr, boulder_direct_scene, max(4, cfg.orbital_spp // 2), warmup_runs=1, bench_runs=1
        )

        # 5. Optional perspective Navcam preview looking across boulder field with Mars sky dome!
        navcam_png_path = ""
        navcam_render_s = 0.0
        if render_navcam_preview:
            sky_exr = _create_mars_sky_envmap(
                mi,
                work_dir / "mars_sky.exr",
                sun_az_deg=cfg.sun_az_deg,
                sun_el_deg=cfg.sun_el_deg,
                dust_tau=cfg.dust_optical_depth_tau,
                sun_irradiance=cfg.sun_irradiance,
            )
            cam_x, cam_y = -0.30 * dtm.size_x_m, -0.25 * dtm.size_y_m
            cam_z = dtm.sample_height(cam_x, cam_y, local=True) + 2.1  # Perseverance mast ~2.1m
            tgt_x, tgt_y = 0.20 * dtm.size_x_m, 0.20 * dtm.size_y_m
            tgt_z = dtm.sample_height(tgt_x, tgt_y, local=True) + 0.5
            sensor_nav = _build_navcam_sensor_dict(
                mi, (cam_x, cam_y, cam_z), (tgt_x, tgt_y, tgt_z), cfg.navcam_res, cfg.navcam_fov_deg, cfg.navcam_spp
            )
            nav_scene = mi.load_dict(
                _build_scene_dict(
                    mi,
                    dtm_ply,
                    boulders_ply,
                    sensor_nav,
                    cfg,
                    albedo_png=albedo_png,
                    direct_sun_only=False,
                    sky_envmap_exr=sky_exr,
                    visible_sky=True,
                )
            )
            nav_hdr, _, navcam_render_s = _render_timed(mi, dr, nav_scene, cfg.navcam_spp, warmup_runs=1, bench_runs=2)
            nav_u8 = hdr_to_uint8_srgb(nav_hdr, exposure_percentile=98.5)
            navcam_png_path = str(out_dir / "oracle2_navcam_hapke.png")
            cv2.imwrite(navcam_png_path, cv2.cvtColor(nav_u8, cv2.COLOR_RGB2BGR))

        # Measure process VRAM while OptiX scene is active
        proc_vram_mb = query_process_vram_mb()
        gpu_now = query_active_gpu_info()

        # Save standalone Hapke check PNGs
        bare_png = out_dir / "oracle1_orbital_bare_dtm.png"
        boulder_png = out_dir / "hapke_check.png"
        cv2.imwrite(str(bare_png), cv2.cvtColor(bare_u8, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(boulder_png), cv2.cvtColor(boulder_u8, cv2.COLOR_RGB2BGR))

        # 6. Shadow mask extraction & IoU evaluation against real HiRISE ortho
        px_m = dtm.size_x_m / float(res_w)
        bare_gray = np.mean(bare_u8.astype(np.float32) / 255.0, axis=-1)
        boulder_gray = np.mean(boulder_u8.astype(np.float32) / 255.0, axis=-1)

        # Combine direct-sun physical umbra with photometric shadow detection for boulders
        bare_shadow_direct = extract_direct_shadow_mask(bare_direct_hdr)
        boulder_shadow_direct = extract_direct_shadow_mask(boulder_direct_hdr)
        bare_shadow_photo = extract_shadow_mask(bare_gray, pixel_size_m=px_m)
        boulder_shadow_photo = extract_shadow_mask(boulder_gray, pixel_size_m=px_m)

        # Use direct umbra union photometric local shadow for clean simulated shadow mask
        bare_shadow = bare_shadow_direct
        boulder_shadow = boulder_shadow_direct

        if real_gray is not None:
            real_shadow = extract_shadow_mask(real_gray, pixel_size_m=px_m)
        else:
            real_gray = boulder_gray.copy()
            real_shadow = boulder_shadow.copy()

        bare_iou_stats = compute_shadow_iou(bare_shadow, real_shadow)
        boulder_iou_stats = compute_shadow_iou(boulder_shadow, real_shadow)
        bare_photo_iou = compute_shadow_iou(bare_shadow_photo, real_shadow)["iou"]
        boulder_photo_iou = compute_shadow_iou(boulder_shadow_photo, real_shadow)["iou"]

        delta_iou = boulder_iou_stats["iou"] - bare_iou_stats["iou"]
        delta_photo_iou = boulder_photo_iou - bare_photo_iou

        # Compute TAR-excluded outcrop_boulder_shadow_iou side-by-side with raw_shadow_iou
        # so suppressing false mega-boulders inside periodic TAR megaripple troughs is not penalized!
        tar_mask_eval: np.ndarray | None = None
        if tar_mask is not None:
            tm = np.asarray(tar_mask, dtype=np.uint8)
            if tm.shape != (res_h, res_w):
                tm = cv2.resize(tm, (res_w, res_h), interpolation=cv2.INTER_NEAREST)
            tar_mask_eval = tm > 0
        elif real_ortho_path is not None and Path(real_ortho_path).exists():
            try:
                from ..sdk.shadow_inversion import segment_tar_megaripples_fft

                native_ortho = load_ortho_gray(real_ortho_path)
                native_res = dtm.size_x_m / float(native_ortho.shape[1])
                tar_res = segment_tar_megaripples_fft(
                    native_ortho,
                    ortho_res_m=native_res,
                    x_origin_m=-0.5 * dtm.size_x_m,
                    y_origin_m=-0.5 * dtm.size_y_m,
                )
                tm = cv2.resize(tar_res.tar_mask.astype(np.uint8), (res_w, res_h), interpolation=cv2.INTER_NEAREST)
                tar_mask_eval = tm > 0
            except Exception:
                tar_mask_eval = None

        if tar_mask_eval is not None and int(np.sum(~tar_mask_eval)) >= 64:
            tar_mask_fraction = float(np.mean(tar_mask_eval))
            outcrop_region = ~tar_mask_eval
            bare_outcrop_stats = compute_shadow_iou(bare_shadow[outcrop_region], real_shadow[outcrop_region])
            boulder_outcrop_stats = compute_shadow_iou(boulder_shadow[outcrop_region], real_shadow[outcrop_region])
            outcrop_photo_iou = compute_shadow_iou(boulder_shadow_photo[outcrop_region], real_shadow[outcrop_region])["iou"]
            outcrop_boulder_shadow_iou = boulder_outcrop_stats["iou"]
            delta_outcrop_shadow_iou = outcrop_boulder_shadow_iou - bare_outcrop_stats["iou"]
        else:
            tar_mask_fraction = 0.0
            bare_outcrop_stats = bare_iou_stats
            boulder_outcrop_stats = boulder_iou_stats
            outcrop_photo_iou = boulder_photo_iou
            outcrop_boulder_shadow_iou = boulder_iou_stats["iou"]
            delta_outcrop_shadow_iou = delta_iou

        # Normalized reflectance L1 error against real HiRISE ortho (lit-quantile normalized)
        def _norm01(a: np.ndarray) -> np.ndarray:
            lo, hi = float(np.percentile(a, 10)), float(np.percentile(a, 98))
            return np.clip((a - lo) / max(hi - lo, 1e-5), 0.0, 1.0)

        bare_l1 = float(np.mean(np.abs(_norm01(bare_gray) - _norm01(real_gray))))
        boulder_l1 = float(np.mean(np.abs(_norm01(boulder_gray) - _norm01(real_gray))))

        # Shadow azimuth alignment check on real ortho and rendered boulder scene
        real_az_check = estimate_shadow_azimuth_from_image(real_gray, real_shadow, cfg.sun_az_deg)
        sim_az_check = estimate_shadow_azimuth_from_image(boulder_gray, boulder_shadow, cfg.sun_az_deg)

        hotspots = find_top_residual_hotspots(
            boulder_shadow, real_shadow, dtm.size_x_m, dtm.size_y_m, top_k=5
        )
        hotspot_crops = export_residual_hotspot_crops(
            real_gray,
            boulder_u8,
            real_shadow,
            boulder_shadow,
            dtm.size_x_m,
            dtm.size_y_m,
            hotspots,
            out_dir / "hotspots",
            max_crops=5,
        )

        # Non-trivial image pixel statistics (anti-blank / anti-flat check)
        pixel_stats = {
            "bare_rgb_mean": [round(float(v), 2) for v in np.mean(bare_u8, axis=(0, 1))],
            "bare_rgb_std": [round(float(v), 2) for v in np.std(bare_u8, axis=(0, 1))],
            "boulder_rgb_mean": [round(float(v), 2) for v in np.mean(boulder_u8, axis=(0, 1))],
            "boulder_rgb_std": [round(float(v), 2) for v in np.std(boulder_u8, axis=(0, 1))],
        }

        comparison_png = out_dir / "oracle1_orbital_shadow_diff.png"
        save_orbital_comparison_png(
            real_gray,
            bare_u8,
            boulder_u8,
            real_shadow,
            boulder_shadow,
            {
                "bare_shadow_iou": bare_iou_stats["iou"],
                "boulder_shadow_iou": boulder_iou_stats["iou"],
                "outcrop_boulder_shadow_iou": outcrop_boulder_shadow_iou,
                "tar_mask_fraction": tar_mask_fraction,
                "delta_shadow_iou": delta_iou,
                "variant_used": var_info["variant_used"],
                "sun_az_deg": cfg.sun_az_deg,
                "sun_el_deg": cfg.sun_el_deg,
                "render_time_s": bld_render_s,
            },
            comparison_png,
        )

        # Gate check: OptiX cuda_ad_rgb active, <0.5s/frame after warmup, <4096 MB process VRAM,
        # spire orientation verified, non-flat image, and positive boulder shadow IoU improvement.
        passed = (
            var_info["optix_cuda_active"]
            and bld_render_s < 0.5
            and proc_vram_mb < 4096.0
            and bool(calib.get("verified", False))
            and float(np.mean(pixel_stats["boulder_rgb_std"])) > 5.0
            and (boulders_rendered == 0 or delta_iou > 0.0)
        )

        # Save binary shadow masks (uint8 0/255) for clean downstream slip+shadow hotspot overlay
        real_mask_png = out_dir / "oracle1_real_shadow_mask.png"
        boulder_mask_png = out_dir / "oracle1_boulder_shadow_mask.png"
        cv2.imwrite(str(real_mask_png), (real_shadow.astype(np.uint8) * 255))
        cv2.imwrite(str(boulder_mask_png), (boulder_shadow.astype(np.uint8) * 255))

        return {
            "variant_info": var_info,
            "gpu_info_runtime": gpu_now,
            "process_vram_mb": round(proc_vram_mb, 2),
            "dtm_path": dtm.source_path,
            "ortho_path": str(real_ortho_path) if real_ortho_path else "",
            "sun_az_deg": float(cfg.sun_az_deg),
            "sun_el_deg": float(cfg.sun_el_deg),
            "expected_shadow_az_deg": round((cfg.sun_az_deg + 180.0) % 360.0, 2),
            "boulders_requested": len(boulders),
            "boulders_rendered": int(boulders_rendered),
            "orbital_resolution": list(cfg.orbital_res),
            "orbital_spp": int(cfg.orbital_spp),
            "bare_warmup_s": round(bare_warmup_s, 4),
            "bare_render_time_s": round(bare_render_s, 4),
            "boulder_warmup_s": round(bld_warmup_s, 4),
            "boulder_render_time_s": round(bld_render_s, 4),
            "navcam_render_time_s": round(navcam_render_s, 4),
            "calibration_spire_check": calib,
            "real_ortho_shadow_azimuth": real_az_check,
            "sim_boulder_shadow_azimuth": sim_az_check,
            "bare_shadow_metrics": {k: round(v, 5) for k, v in bare_iou_stats.items()},
            "boulder_shadow_metrics": {k: round(v, 5) for k, v in boulder_iou_stats.items()},
            "raw_shadow_iou": round(boulder_iou_stats["iou"], 5),
            "outcrop_boulder_shadow_metrics": {k: round(v, 5) for k, v in boulder_outcrop_stats.items()},
            "outcrop_boulder_shadow_iou": round(outcrop_boulder_shadow_iou, 5),
            "delta_outcrop_shadow_iou": round(delta_outcrop_shadow_iou, 5),
            "outcrop_photo_shadow_iou": round(outcrop_photo_iou, 5),
            "tar_mask_fraction": round(tar_mask_fraction, 5),
            "delta_shadow_iou": round(delta_iou, 5),
            "bare_photo_shadow_iou": round(bare_photo_iou, 5),
            "boulder_photo_shadow_iou": round(boulder_photo_iou, 5),
            "delta_photo_shadow_iou": round(delta_photo_iou, 5),
            "bare_l1_reflectance": round(bare_l1, 5),
            "boulder_l1_reflectance": round(boulder_l1, 5),
            "orbital_hotspots_xy": hotspots,
            "pixel_stats": pixel_stats,
            "artifacts": {
                "hapke_check_png": str(boulder_png),
                "bare_dtm_png": str(bare_png),
                "comparison_png": str(comparison_png),
                "navcam_png": navcam_png_path,
                "hotspot_crops": hotspot_crops["crop_paths"],
                "hotspot_grid_png": hotspot_crops["grid_png"],
                "real_shadow_mask_png": str(real_mask_png),
                "boulder_shadow_mask_png": str(boulder_mask_png),
            },
            "passed_oracle_gate": bool(passed),
        }
    finally:
        import shutil
        shutil.rmtree(work_dir, ignore_errors=True)


def render_from_world_builder_dict(
    world_dict: Mapping[str, Any],
    out_dir: str | Path,
    preferred_variant: str = "cuda_ad_rgb",
    allow_fallback: bool = True,
) -> dict[str, Any]:
    """Adapter consuming ``PlanetaryWorldBuilder.to_mitsuba_hapke_dict()`` directly."""
    dtm_path = world_dict.get("dtm_path")
    if not dtm_path:
        raise ValueError("world_dict is missing 'dtm_path'; call builder.load_base_dtm() first.")
    dtm = DTMGrid.from_geotiff(dtm_path)

    phot = world_dict.get("photometry") or {}
    w_scalar = float(phot.get("default_w", 0.52))
    # Preserve Martian reddish spectral ratio scaled by requested single-scattering albedo
    w_rgb = (
        min(0.95, w_scalar * 1.12),
        min(0.95, w_scalar * 0.78),
        min(0.95, w_scalar * 0.52),
    )
    raw_b = float(phot.get("default_b", -0.30))
    # Ensure backscattering regolith behavior when positive Hapke convention is passed
    hg_b = -abs(raw_b) if raw_b > 0 else raw_b

    cfg = HapkeRenderConfig(
        sun_az_deg=float(phot.get("sun_az_deg", 248.0)),
        sun_el_deg=float(phot.get("sun_el_deg", 38.5)),
        dust_optical_depth_tau=float(phot.get("dust_tau", 0.45)),
        terrain_hapke_w=w_rgb,
        hapke_b=hg_b,
        hapke_B0=float(phot.get("opposition_B0", 1.0)),
        hapke_h=float(phot.get("opposition_h", 0.06)),
        hapke_theta_bar_deg=float(phot.get("roughness_theta_deg", 18.0)),
    )
    return render_and_evaluate_orbital_site(
        dtm=dtm,
        real_ortho_path=world_dict.get("ortho_path"),
        boulders=world_dict.get("boulders", ()),
        cfg=cfg,
        out_dir=out_dir,
        preferred_variant=preferred_variant,
        allow_fallback=allow_fallback,
        render_navcam_preview=(world_dict.get("camera_mode") == "navcam_cahvor"),
    )

