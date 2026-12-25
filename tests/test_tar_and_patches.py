"""Unit tests: 2D FFT TAR ripple masking, CRISM auto-patching, and transactional WorldPatch API."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from astrocompile.schemas import (
    AddBoulderAction,
    AdjustSoilManifoldAction,
    BekkerWongParams,
    DeleteBouldersInROIAction,
    EnableTarFftFilterAction,
    PaintSoilPatchAction,
    SOIL_PHYSICS_BOUNDS,
    SiteSpec,
    TuneHapkeAction,
    WorldPatch,
)
from astrocompile.sdk.shadow_inversion import (
    detect_boulders_from_hirise_ortho,
    segment_tar_megaripples_fft,
)
from astrocompile.sdk.terramechanics import build_patches_from_crism_and_tar
from astrocompile.sdk.world_builder import PlanetaryWorldBuilder

from astrocompile.paths import DATA_DIR
REAL_SEITAH_ORTHO = DATA_DIR / "bench_sites" / "seg_02" / "ortho_25cm.tif"
REAL_SEITAH_DTM = DATA_DIR / "bench_sites" / "seg_02" / "dtm_1m.tif"
REAL_SEITAH_META = DATA_DIR / "bench_sites" / "seg_02" / "site_meta.json"


def _synth_boulders_and_half_ripples() -> tuple[np.ndarray, np.ndarray]:
    """Build 100m x 100m 0.25m ortho: West half = 3 true boulders, East half = 3.5m NNE TAR ripples."""
    n = 400
    res = 0.25
    rng = np.random.default_rng(11)
    ortho = 0.50 + rng.normal(0.0, 0.012, size=(n, n))
    dtm = np.zeros((100, 100), dtype=np.float64)

    # Plant 3 compact true boulders on West half (cols 40..160 -> x = 10..40m)
    for r0, c0, w_px, sh_px in ((90, 70, 6, 12), (200, 110, 8, 16), (310, 85, 6, 10)):
        ortho[r0 - w_px // 2 : r0 + w_px // 2, c0 - 3 : c0] = 0.80
        ortho[r0 - w_px // 2 : r0 + w_px // 2, c0 : c0 + sh_px] = 0.12

    # Plant periodic TAR megaripples on East half (cols 200..400 -> x = 50..100m)
    # Ridge strike = 25 deg CW from North -> wavevector azimuth = 115 deg, wavelength = 3.5 m
    xx, yy = np.meshgrid((np.arange(n) + 0.5) * res, (n - (np.arange(n) + 0.5)) * res)
    wv_rad = math.radians(115.0)
    phase = 2.0 * math.pi * (xx * math.sin(wv_rad) + yy * math.cos(wv_rad)) / 3.5
    ripple = 0.20 * np.sin(phase)
    ortho[:, 200:] = np.clip(ortho[:, 200:] + ripple[:, 200:], 0.05, 0.95)
    return ortho, dtm


def test_tar_fft_separates_periodic_ripples_from_true_boulders() -> None:
    ortho, dtm = _synth_boulders_and_half_ripples()

    # 1. Pure boulder tile (West half only) must produce zero TAR fraction
    tar_west = segment_tar_megaripples_fft(ortho[:, :180], ortho_res_m=0.25)
    assert tar_west.tar_fraction == 0.0
    assert tar_west.dominant_wavelength_m is None
    assert tar_west.tar_polygons_local_m == []

    # 2. Half-ripple tile detects East TAR zone, accurate wavelength (~3.5m) & strike (~25 deg)
    tar_full = segment_tar_megaripples_fft(ortho, ortho_res_m=0.25)
    assert 0.35 <= tar_full.tar_fraction <= 0.65
    assert tar_full.dominant_wavelength_m == pytest.approx(3.5, abs=0.45)
    assert tar_full.dominant_orientation_deg is not None
    diff_ang = min(
        abs((tar_full.dominant_orientation_deg - 25.0) % 180.0),
        180.0 - abs((tar_full.dominant_orientation_deg - 25.0) % 180.0),
    )
    assert diff_ang <= 8.0
    assert len(tar_full.tar_polygons_local_m) >= 1

    # 3. Naive CV (filter_ripples=False) gets fooled by East ripple troughs; TAR-aware keeps ONLY the 3 West boulders
    cat_naive = detect_boulders_from_hirise_ortho(
        ortho=ortho,
        sun_az_deg=270.0,
        sun_el_deg=35.0,
        site_id="synth_tar",
        dtm=dtm,
        shadow_z_thresh=1.75,
        filter_ripples=False,
    )
    cat_filtered = detect_boulders_from_hirise_ortho(
        ortho=ortho,
        sun_az_deg=270.0,
        sun_el_deg=35.0,
        site_id="synth_tar",
        dtm=dtm,
        shadow_z_thresh=1.75,
        tar_mask=tar_full.tar_mask,
        ripple_orientation_deg=tar_full.dominant_orientation_deg,
        filter_ripples=True,
    )
    assert len(cat_naive.boulders) > len(cat_filtered.boulders)
    assert len(cat_filtered.boulders) == 3
    assert all(b.x_m < 45.0 for b in cat_filtered.boulders)


@pytest.mark.skipif(not REAL_SEITAH_ORTHO.exists(), reason="Real South Seitah HiRISE tile not present")
def test_real_south_seitah_tar_fft_eliminates_false_mega_boulders() -> None:
    """Verify on REAL Mars 2020 South Seitah HiRISE ortho (ESP_045994_1985) that TAR FFT
    identifies NNE-SSW megaripples and eliminates false 5-10m ripple-trough mega-boulders.
    """
    import rasterio

    meta = json.loads(REAL_SEITAH_META.read_text(encoding="utf-8"))
    with rasterio.open(REAL_SEITAH_ORTHO) as src:
        ortho = src.read(1).astype(np.float64)
    with rasterio.open(REAL_SEITAH_DTM) as src:
        dtm = src.read(1).astype(np.float64)
    # Crop central 100m x 100m window (400x400 ortho @ 0.25m, 100x100 DTM @ 1m)
    if ortho.shape[0] > 400 and ortho.shape[1] > 400:
        r0 = (ortho.shape[0] - 400) // 2
        c0 = (ortho.shape[1] - 400) // 2
        ortho = ortho[r0 : r0 + 400, c0 : c0 + 400]
    if dtm.shape[0] > 100 and dtm.shape[1] > 100:
        dr0 = (dtm.shape[0] - 100) // 2
        dc0 = (dtm.shape[1] - 100) // 2
        dtm = dtm[dr0 : dr0 + 100, dc0 : dc0 + 100]

    sun_az = float(meta["hirise_sun_azimuth_deg"])
    sun_el = float(meta["hirise_sun_elevation_deg"])

    tar_res = segment_tar_megaripples_fft(ortho, ortho_res_m=0.25)
    assert tar_res.tar_fraction >= 0.15
    assert tar_res.dominant_wavelength_m is not None
    assert 3.0 <= tar_res.dominant_wavelength_m <= 8.0
    assert tar_res.dominant_orientation_deg is not None
    # Real South Seitah TARs strike NNE-SSW (~10-35 deg CW from North)
    assert 5.0 <= tar_res.dominant_orientation_deg <= 40.0
    assert len(tar_res.tar_polygons_local_m) >= 1

    # Compare at high shadow sensitivity (z=1.75) where unfiltered CV spawns false 5-10m ripple mega-boulders
    cat_base = detect_boulders_from_hirise_ortho(
        ortho=ortho,
        sun_az_deg=sun_az,
        sun_el_deg=sun_el,
        site_id="seitah_base",
        dtm=dtm,
        shadow_z_thresh=1.75,
        filter_ripples=False,
    )
    cat_tar = detect_boulders_from_hirise_ortho(
        ortho=ortho,
        sun_az_deg=sun_az,
        sun_el_deg=sun_el,
        site_id="seitah_tar",
        dtm=dtm,
        shadow_z_thresh=1.75,
        tar_mask=tar_res.tar_mask,
        ripple_orientation_deg=tar_res.dominant_orientation_deg,
        filter_ripples=True,
    )

    mega_base = [b for b in cat_base.boulders if b.height_m >= 5.0]
    mega_tar = [b for b in cat_tar.boulders if b.height_m >= 5.0]
    assert len(mega_base) >= 5, f"Expected >=5 false mega-boulders in naive base, got {len(mega_base)}"
    assert len(mega_tar) < len(mega_base)
    assert len(mega_tar) <= 2, f"Expected TAR filter to wipe false 5-10m ripple boulders, got {mega_tar}"
    # Genuine compact boulders are still preserved
    assert len(cat_tar.boulders) >= 10


def test_build_patches_from_crism_and_tar_auto_generates_bounded_patches() -> None:
    ortho, _ = _synth_boulders_and_half_ripples()
    tar_res = segment_tar_megaripples_fft(ortho, ortho_res_m=0.25)

    # Synthetic CRISM grid: West half high OLINDEX3 (bedrock), East half mixed clay
    olindex = np.full((20, 20), 0.01, dtype=np.float64)
    olindex[:, :10] = 0.06
    d2300 = np.full((20, 20), 0.01, dtype=np.float64)
    slope = np.full((20, 20), 4.0, dtype=np.float64)

    patches = build_patches_from_crism_and_tar(
        site_id="jezero_auto",
        size_xy_m=(100.0, 100.0),
        crism_grid={"OLINDEX3": olindex, "D2300": d2300},
        tar_result=tar_res,
        slope_grid_deg=slope,
        grid_cells_xy=(2, 2),
    )
    units = {p.geologic_unit for p in patches}
    assert "exposed_bedrock" in units
    assert "tar_megaripple" in units

    # Check high-priority TAR patch overrides underlying soil in East half (x=75, y=50)
    from astrocompile.sdk.terramechanics import build_spatial_soil_lookup

    soil_field = build_spatial_soil_lookup(patches)
    _, is_rigid_west, unit_west = soil_field.query(20.0, 50.0)
    params_east, is_rigid_east, unit_east = soil_field.query(75.0, 50.0)
    assert unit_west == "exposed_bedrock" and is_rigid_west is True
    assert unit_east == "tar_megaripple" and is_rigid_east is False
    params_east.validate_for_unit("tar_megaripple")


def test_world_patch_apply_bounds_rejection_and_reversibility(tmp_path: Path) -> None:
    ortho, dtm = _synth_boulders_and_half_ripples()
    site = SiteSpec(
        site_id="patch_test_01",
        center_lat_deg=18.43,
        center_lon_deg=77.44,
        size_xy_m=(100.0, 100.0),
        hirise_sun_azimuth_deg=270.0,
        hirise_sun_elevation_deg=35.0,
    )
    builder = PlanetaryWorldBuilder(site)
    builder.load_base_dtm(tmp_path / "dtm.tif", dtm_array=dtm, dtm_res_m=1.0)
    builder.load_base_ortho(tmp_path / "ortho.tif", ortho_array=ortho, ortho_res_m=0.25)
    builder.detect_and_add_boulders_from_hirise(ortho, shadow_z_thresh=1.75, filter_ripples=False)
    n_initial_boulders = len(builder.boulder_catalog.boulders)
    assert n_initial_boulders > 3

    # 1. Verify JSON schema export for VLM structured output is valid
    schema = WorldPatch.model_json_schema()
    assert "actions" in schema["properties"]

    # 2. Verify JPL reward-hacking bounds rejection at Pydantic schema level
    with pytest.raises(ValidationError, match="Physical parameter bound violation"):
        WorldPatch(
            patch_id="bad_hack",
            site_id="patch_test_01",
            iteration=1,
            author="local_vlm",
            diagnosis="Attempt illegal high stiffness on TAR megaripple",
            actions=[
                PaintSoilPatchAction(
                    patch_id="bad_tar",
                    geologic_unit="tar_megaripple",
                    polygon_local_m=[(50.0, 0.0), (100.0, 0.0), (100.0, 100.0), (50.0, 100.0)],
                    params=BekkerWongParams(
                        k_c=0.0,
                        k_phi=4.0e6,  # illegal for tar_megaripple!
                        n_sinkage=1.2,
                        cohesion_pa=50.0,
                        friction_deg=40.0,  # illegal!
                        janosi_k_m=0.04,
                    ),
                )
            ],
        )

    # 3. Apply valid composite WorldPatch exercising ALL 6 action types cleanly
    patch = WorldPatch(
        patch_id="p_iter01",
        site_id="patch_test_01",
        iteration=1,
        author="frontier_teacher",
        diagnosis="Detected East TAR megaripple field causing false boulders; add missing rock and tune Hapke",
        actions=[
            EnableTarFftFilterAction(
                score_thresh=0.20,
                auto_paint_tar_patches=True,
                re_detect_boulders=True,
                shadow_z_thresh=1.75,
            ),
            AddBoulderAction(
                x_m=15.0,
                y_m=15.0,
                major_axis_m=1.6,
                shadow_len_m=2.2,
                yaw_deg=45.0,
                boulder_id="teacher_rock_01",
            ),
            DeleteBouldersInROIAction(
                x_min_m=0.0,
                x_max_m=20.0,
                y_min_m=0.0,
                y_max_m=20.0,
                only_source="hirise_shadow",
            ),
            PaintSoilPatchAction(
                patch_id="manual_sand_pocket",
                geologic_unit="loose_aeolian_sand",
                polygon_local_m=[(0.0, 0.0), (30.0, 0.0), (30.0, 30.0), (0.0, 30.0)],
                priority=12,
            ),
            AdjustSoilManifoldAction(
                target_unit="tar_megaripple",
                stiffness_scale_lambda=0.75,
                friction_delta_deg=-2.0,
            ),
            TuneHapkeAction(default_w=0.46, dust_tau=0.38),
        ],
    )
    summary = builder.apply_critic_patch(patch)
    assert summary["actions_applied"] == 6
    assert summary["boulders_after"] == 4  # 3 true West boulders + teacher_rock_01
    assert summary["patches_after"] >= 2
    assert builder.photometry is not None and builder.photometry.default_w == pytest.approx(0.46)
    # Check TAR soil stayed strictly inside JPL bounds after manifold adjustment
    tar_patches = [p for p in builder.build_world_spec().terramechanics_patches if p.geologic_unit == "tar_megaripple"]
    assert len(tar_patches) >= 1
    tar_patches[0].params.validate_for_unit("tar_megaripple")
    assert tar_patches[0].params.k_phi >= SOIL_PHYSICS_BOUNDS["tar_megaripple"]["k_phi"][0]

    # 4. Atomic rollback on runtime site_id mismatch leaves current state completely untouched
    wrong_site_patch = patch.model_copy(update={"site_id": "other_site"})
    with pytest.raises(ValueError, match="does not match"):
        builder.apply_critic_patch(wrong_site_patch)
    assert len(builder.boulder_catalog.boulders) == 4

    # 5. Reversibility: rollback_last_patch restores exact pre-patch boulder & patch counts
    assert builder.rollback_last_patch() is True
    assert len(builder.boulder_catalog.boulders) == n_initial_boulders
    assert len(builder.build_world_spec().terramechanics_patches) == 0
    assert builder.rollback_last_patch() is False
