"""Unit tests for AstroCompile Spatially Heterogeneous Orbital Inversion & Mission Planning."""

from __future__ import annotations

import numpy as np

from astrocompile.schemas import SOIL_PHYSICS_BOUNDS, SiteSpec
from astrocompile.sdk.world_builder import PlanetaryWorldBuilder
from astrocompile.skills.orbital_physics_inversion import (
    SCM_STABLE_MAX_K_PHI,
    compute_topographic_hillshade_shadow_mask,
    thermal_inertia_to_bekker_wong,
)


def test_themis_ti_continuous_mapping_respects_jpl_bounds_and_scm_ceiling() -> None:
    """Continuous THEMIS TI mapping must be physically monotonic and strictly inside JPL + SCM bounds."""
    prev_kphi = 0.0
    for ti in (90.0, 175.0, 290.0, 480.0):
        unit, params = thermal_inertia_to_bekker_wong(ti)
        bounds = SOIL_PHYSICS_BOUNDS[unit]
        for field, (lo, hi) in bounds.items():
            val = getattr(params, field)
            assert lo <= val <= hi, f"TI={ti} unit={unit} field={field}={val} outside [{lo},{hi}]"
        assert params.k_phi <= SCM_STABLE_MAX_K_PHI, f"SCM stability ceiling breached at TI={ti}"
        assert params.k_phi >= prev_kphi, f"Non-monotonic stiffness at TI={ti}"
        prev_kphi = params.k_phi


def test_dark_smooth_sand_vs_high_ti_bedrock_disambiguation() -> None:
    """Dark smooth aeolian sand (Bagnold Dunes) must map softer than high-TI fractured bedrock."""
    u_sand, p_sand = thermal_inertia_to_bekker_wong(210.0, is_dark_smooth_sand=True)
    u_tar, p_tar = thermal_inertia_to_bekker_wong(180.0, is_tar_ripple=True)
    u_rock, p_rock = thermal_inertia_to_bekker_wong(460.0, slope_deg=15.0, micro_roughness_m=0.12)

    assert u_sand == "loose_aeolian_sand"
    assert u_tar == "tar_megaripple"
    assert u_rock == "fractured_pavement"
    assert p_tar.cohesion_pa < p_sand.cohesion_pa < p_rock.cohesion_pa
    assert p_tar.friction_deg < p_sand.friction_deg < p_rock.friction_deg
    assert p_rock.k_phi <= SCM_STABLE_MAX_K_PHI


def test_topographic_hillshade_mask_detects_steep_cliff_shadow() -> None:
    """A steep 20m vertical scarp facing away from the sun must be masked by topographic hillshade."""
    dtm = np.zeros((64, 64), dtype=np.float64)
    # West half (cols < 32) is a high 20m plateau; Sun is in the West (az=270, el=30) -> shadow falls East!
    dtm[:, :32] = 20.0
    mask = compute_topographic_hillshade_shadow_mask(dtm, dtm_res_m=1.0, sun_az_deg=270.0, sun_el_deg=30.0)
    # Pixels immediately east of the cliff (cols 33..45) must be cast-shadowed; plateau top (cols 5..25) lit!
    assert float(np.mean(mask[:, 33:45])) > 0.85
    assert float(np.mean(mask[:, 5:25])) < 0.05


def test_lunar_coupled_astar_avoids_lethal_eclipse_and_rock_trap() -> None:
    """Coupled A* must route around a central lethal eclipse + rock barrier while geometric goes straight."""
    import importlib.util
    from pathlib import Path

    script_p = Path(__file__).resolve().parents[1] / "scripts" / "run_lunar_mission_study.py"
    spec = importlib.util.spec_from_file_location("lunar_study", script_p)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    h, w = 40, 40
    dtm = np.zeros((h, w), dtype=np.float64)
    slope = np.full((h, w), 5.0, dtype=np.float64)
    illum = np.full((h, w), 0.75, dtype=np.float64)
    eclipse = np.full((h, w), 25.0, dtype=np.float64)
    ra = np.full((h, w), 0.01, dtype=np.float64)
    tmin = np.full((h, w), 110.0, dtype=np.float64)
    slip = np.full((h, w), 0.08, dtype=np.float64)

    # Put a lethal 420h eclipse + high rock trap straight across the middle rows 15..25, cols 8..32
    eclipse[15:26, 8:32] = 420.0
    illum[15:26, 8:32] = 0.05
    ra[15:26, 8:32] = 0.25
    slip[15:26, 8:32] = 0.55

    stack = {
        "dtm": dtm,
        "res_m": 2.0,
        "shape": (h, w),
        "slope_deg": slope,
        "illum_map": illum,
        "eclipse_map": eclipse,
        "ra_map": ra,
        "tmin_map": tmin,
        "slip_risk": slip,
    }
    start_rc, goal_rc = (5, 20), (35, 20)
    geom = mod.run_coupled_astar(stack, start_rc, goal_rc, w_dist=1.0, w_solar=0.0, w_eclipse=0.0, w_slip=0.0, w_rock=0.0, grid_stride=1)
    coup = mod.run_coupled_astar(stack, start_rc, goal_rc, w_dist=1.0, w_solar=3.0, w_eclipse=5.5, w_slip=3.8, w_rock=2.8, grid_stride=1)

    assert geom["corridor_max_eclipse_hr"] >= 400.0
    assert not geom["battery_survivable_viper"]
    assert coup["corridor_max_eclipse_hr"] <= 40.0
    assert coup["battery_survivable_viper"]
    assert coup["pred_p95_slip_pct"] < geom["pred_p95_slip_pct"]
