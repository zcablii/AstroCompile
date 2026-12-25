"""Unit tests for AstroCompile Pydantic schemas, JPL soil bounds, BlindSplitGuard, and WorldBuilder."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from astrocompile.schemas import (
    BekkerWongParams,
    BlindSplitGuard,
    BoulderCatalog,
    BoulderSpec,
    DriveSegmentTruth,
    GroundLeakageError,
    SOIL_PHYSICS_BOUNDS,
    SiteSpec,
    TerramechanicsPatch,
    TripleOracleReport,
)
from astrocompile.sdk.terramechanics import (
    apply_unit_manifold_adjustment,
    get_unit_nominal_params,
    map_crism_mineral_to_terramechanics,
)
from astrocompile.sdk.world_builder import PlanetaryWorldBuilder


def _sample_site(data_split: str = "train_evolve", segment_index: int | None = 1) -> SiteSpec:
    return SiteSpec(
        site_id="mars_tile_001",
        body="mars",
        gravity_mps2=3.72076,
        center_lat_deg=18.4447,
        center_lon_deg=77.4508,
        size_xy_m=(100.0, 100.0),
        dtm_resolution_m=1.0,
        ortho_resolution_m=0.25,
        hirise_sun_azimuth_deg=248.0,
        hirise_sun_elevation_deg=38.5,
        segment_index=segment_index,
        data_split=data_split,
    )


def test_site_spec_validates_sun_incidence_and_shadow_azimuth() -> None:
    site = _sample_site()
    assert site.hirise_incidence_deg == pytest.approx(51.5)
    assert site.shadow_azimuth_deg == pytest.approx(68.0)

    with pytest.raises(ValidationError, match="Inconsistent sun elevation"):
        SiteSpec(
            site_id="bad_sun",
            center_lat_deg=18.4,
            center_lon_deg=77.4,
            hirise_sun_azimuth_deg=250.0,
            hirise_sun_elevation_deg=40.0,
            hirise_incidence_deg=20.0,  # should be ~50 deg
        )


def test_jpl_soil_bounds_accept_nominal_and_reject_reward_hacking() -> None:
    # Every geologic unit's nominal prior must pass TerramechanicsPatch validation
    poly = [(0.0, 0.0), (20.0, 0.0), (20.0, 20.0), (0.0, 20.0)]
    for unit in SOIL_PHYSICS_BOUNDS:
        params = get_unit_nominal_params(unit)  # type: ignore[arg-type]
        patch = TerramechanicsPatch(
            patch_id=f"p_{unit}",
            geologic_unit=unit,  # type: ignore[arg-type]
            polygon_local_m=poly,
            params=params,
        )
        assert patch.geologic_unit == unit

    # Reward-hacking attempt: assign stiff bedrock k_phi & friction to a TAR megaripple
    hacked_params = BekkerWongParams(
        k_c=0.0,
        k_phi=5.0e6,  # way above tar_megaripple max 0.6e6
        n_sinkage=1.2,
        cohesion_pa=50.0,
        friction_deg=42.0,  # way above tar_megaripple max 29.0
        janosi_k_m=0.04,
    )
    with pytest.raises(ValidationError, match="Physical parameter bound violation"):
        TerramechanicsPatch(
            patch_id="p_hacked_tar",
            geologic_unit="tar_megaripple",
            polygon_local_m=poly,
            params=hacked_params,
        )

    # Rigid override forbidden on loose sand / megaripple
    with pytest.raises(ValidationError, match="is_rigid_override=True"):
        TerramechanicsPatch(
            patch_id="p_bad_rigid",
            geologic_unit="loose_aeolian_sand",
            polygon_local_m=poly,
            params=get_unit_nominal_params("loose_aeolian_sand"),
            is_rigid_override=True,
        )


def test_two_dof_manifold_adjustment_stays_strictly_within_jpl_bounds() -> None:
    base = get_unit_nominal_params("tar_megaripple")
    adjusted = apply_unit_manifold_adjustment(
        "tar_megaripple",
        base,
        stiffness_scale_lambda=100.0,  # extreme request must be strictly clamped
        friction_delta_deg=50.0,
    )
    adjusted.validate_for_unit("tar_megaripple")
    assert adjusted.k_phi == pytest.approx(SOIL_PHYSICS_BOUNDS["tar_megaripple"]["k_phi"][1])
    assert adjusted.friction_deg == pytest.approx(SOIL_PHYSICS_BOUNDS["tar_megaripple"]["friction_deg"][1])


def test_crism_mineral_and_ripple_mapping() -> None:
    unit_tar, p_tar, rigid_tar = map_crism_mineral_to_terramechanics(
        {"OLINDEX3": 0.01}, ripple_wavelength_m=3.2, slope_deg=11.0
    )
    assert unit_tar == "tar_megaripple"
    assert rigid_tar is False
    p_tar.validate_for_unit("tar_megaripple")

    unit_bed, p_bed, rigid_bed = map_crism_mineral_to_terramechanics(
        {"OLINDEX3": 0.06, "MIN2295_2480": 0.03}, ripple_wavelength_m=None, slope_deg=4.0
    )
    assert unit_bed == "exposed_bedrock"
    assert rigid_bed is True

    unit_moon, p_moon, rigid_moon = map_crism_mineral_to_terramechanics({}, body="moon", slope_deg=18.0)
    assert unit_moon == "lunar_highland_regolith"
    assert rigid_moon is False
    p_moon.validate_for_unit("lunar_highland_regolith")


def test_blind_split_guard_blocks_all_ground_leakage_on_segments_11_to_20() -> None:
    # Blind split site (segment 14)
    blind_site = _sample_site(data_split="blind_test", segment_index=14)
    guard = BlindSplitGuard.from_site(blind_site)
    assert guard.is_blind_sealed is True

    # Orbital HiRISE & CRISM paths MUST be allowed
    guard.assert_path_allowed("data/bench_splits/blind_test_orbital/tile14_dtm.tif")

    # Any sealed ground truth, Navcam, or PLACES telemetry path MUST raise GroundLeakageError
    for bad_path in (
        "data/bench_splits/blind_test_gt_sealed/seg14.parquet",
        "data/raw/navcam_rdr/sol0420_left.img",
        "data/raw/pds_places_m20/best_interp.csv",
    ):
        with pytest.raises(GroundLeakageError):
            guard.assert_path_allowed(bad_path)

    with pytest.raises(GroundLeakageError):
        guard.assert_ground_truth_access("DriveSegmentTruth")

    # Oracle 1 only report is allowed in blind mode
    orbital_only_report = TripleOracleReport(
        site_id="mars_tile_014",
        iteration=2,
        orbital_shadow_iou=0.72,
        orbital_l1_reflectance=0.04,
    )
    guard.assert_oracle_report_allowed(orbital_only_report)

    # Leaking Oracle 2 or Oracle 3 metric in blind mode MUST fail loudly
    leaked_report = orbital_only_report.model_copy(update={"slip_longitudinal_mae": 0.05})
    with pytest.raises(GroundLeakageError, match="slip_longitudinal_mae"):
        guard.assert_oracle_report_allowed(leaked_report)

    # Even if data_split was accidentally mislabeled 'train_evolve', segment_index in 11..20 stays sealed!
    mislabeled_guard = BlindSplitGuard(data_split="train_evolve", segment_index=15)
    assert mislabeled_guard.is_blind_sealed is True
    with pytest.raises(GroundLeakageError):
        mislabeled_guard.assert_ground_truth_access("navcam")

    # Explicit post-unblind evaluation token unlocks ground truth
    unsealed = guard.unseal_for_final_eval("FINAL_BENCH_UNSEAL_2026")
    assert unsealed.is_blind_sealed is False
    unsealed.assert_oracle_report_allowed(leaked_report)


def test_drive_segment_truth_validation() -> None:
    seg = DriveSegmentTruth(
        segment_id="jezero_seg_01",
        segment_index=1,
        mission="mars2020",
        sol_start=150,
        sol_end=152,
        waypoints_local_m=[(0.0, 0.0, 0.0), (10.0, 5.0, 0.3)],
        distance_odom_m=12.5,
        distance_true_m=11.18,
        slip_longitudinal=0.1056,
        slip_lateral_m=0.18,
        vo_converged=True,
        pitch_deg_series=[1.2, 2.5],
        roll_deg_series=[-0.4, 0.8],
        provenance_url="https://pds-geosciences.wustl.edu/missions/mars2020/places.htm",
        quality_tier="A_vo_slip",
    )
    assert seg.vo_converged is True

    with pytest.raises(ValidationError, match="requires non-null slip_longitudinal"):
        DriveSegmentTruth(
            segment_id="bad_tier",
            sol_start=10,
            sol_end=11,
            waypoints_local_m=[(0.0, 0.0, 0.0), (5.0, 0.0, 0.0)],
            distance_odom_m=5.0,
            distance_true_m=5.0,
            slip_longitudinal=None,
            provenance_url="https://pds-geosciences.wustl.edu/",
            quality_tier="A_vo_slip",
        )


def test_world_builder_end_to_end_roundtrip_and_adapters(tmp_path: Path) -> None:
    site = _sample_site(data_split="train_evolve", segment_index=3)
    builder = PlanetaryWorldBuilder(site)

    dtm = np.zeros((100, 100), dtype=np.float64)
    builder.load_base_dtm(tmp_path / "sample_100m_dtm.tif", dtm_array=dtm, dtm_res_m=1.0)
    b = builder.instantiate_boulder_from_shadow(
        x_m=42.0,
        y_m=55.0,
        shadow_len_m=2.0,
        major_axis_m=1.4,
        yaw_deg=35.0,
        burial_ratio=0.25,
    )
    assert b.z_base_m == pytest.approx(0.0)
    assert b.exposed_height_m == pytest.approx(2.0 * np.tan(np.radians(38.5)), rel=1e-3)

    tar_unit, tar_params, tar_rigid = builder.map_crism_mineral_to_terramechanics(
        {"OLINDEX3": 0.01}, ripple_wavelength_m=2.8
    )
    builder.paint_terramechanics_patch(
        TerramechanicsPatch(
            patch_id="seitah_ripples",
            geologic_unit=tar_unit,
            polygon_local_m=[(30.0, 30.0), (70.0, 30.0), (70.0, 70.0), (30.0, 70.0)],
            ripple_wavelength_m=2.8,
            params=tar_params,
            is_rigid_override=tar_rigid,
            priority=5,
        )
    )
    builder.configure_hapke_photometry(dust_tau=0.4)

    out_json = builder.save_world_spec(tmp_path / "mars_site_world.json")
    loaded = PlanetaryWorldBuilder.load_world_spec(out_json)
    assert loaded.site.site_id == "mars_tile_001"
    assert len(loaded.boulder_catalog.boulders) == 1
    assert len(loaded.terramechanics_patches) == 1

    rehydrated = PlanetaryWorldBuilder.from_world_spec(loaded)
    scm_dict = rehydrated.to_chrono_scm_dict(rover_type="perseverance_calibrated")
    soil_inside, rigid_inside = scm_dict["soil_field"](50.0, 50.0)
    soil_outside, _ = scm_dict["soil_field"](5.0, 5.0)
    assert rigid_inside is False
    assert soil_inside.k_phi == pytest.approx(tar_params.k_phi)
    assert soil_outside.k_phi != pytest.approx(tar_params.k_phi)

    mitsuba_dict = rehydrated.to_mitsuba_hapke_dict(camera_mode="orbital_hirise")
    assert mitsuba_dict["photometry"]["sun_az_deg"] == pytest.approx(248.0)
    assert len(mitsuba_dict["boulders"]) == 1
