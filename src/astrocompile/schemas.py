"""Production Pydantic v2 schemas, JPL soil physics bounds, WorldPatch actions, and blind-split guards."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Annotated, Any, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, computed_field, model_validator

GeologicUnit = Literal[
    "exposed_bedrock",
    "fractured_pavement",
    "cohesive_regolith",
    "loose_aeolian_sand",
    "tar_megaripple",
    "dust_mantled_slope",
    "lunar_highland_regolith",
]

BoulderMorphology = Literal[
    "angular_basalt",
    "subrounded_sedimentary",
    "fractured_slab",
]

# Authoritative JPL / Wong (2010) / Arvidson et al. / Heverly et al. (2013) physical bounds
# per geologic unit. Used by TerramechanicsPatch & WorldPatch to block unconstrained reward-hacking.
SOIL_PHYSICS_BOUNDS: dict[str, dict[str, tuple[float, float]]] = {
    "exposed_bedrock": {
        "k_phi": (6.0e6, 5.0e7),
        "k_c": (0.0, 5.0e5),
        "n_sinkage": (0.5, 0.9),
        "cohesion_pa": (1.0e4, 5.0e4),
        "friction_deg": (38.0, 48.0),
        "janosi_k_m": (0.004, 0.012),
    },
    "fractured_pavement": {
        "k_phi": (4.0e6, 8.0e6),
        "k_c": (0.0, 2.0e5),
        "n_sinkage": (0.8, 1.0),
        "cohesion_pa": (5.0e3, 1.5e4),
        "friction_deg": (36.0, 42.0),
        "janosi_k_m": (0.008, 0.015),
    },
    "cohesive_regolith": {
        "k_phi": (1.5e6, 3.5e6),
        "k_c": (0.0, 1.0e5),
        "n_sinkage": (0.9, 1.1),
        "cohesion_pa": (1.0e3, 4.0e3),
        "friction_deg": (32.0, 38.0),
        "janosi_k_m": (0.012, 0.025),
    },
    "loose_aeolian_sand": {
        "k_phi": (0.5e6, 1.2e6),
        "k_c": (0.0, 2.5e4),
        "n_sinkage": (1.0, 1.2),
        "cohesion_pa": (0.0, 500.0),
        "friction_deg": (28.0, 33.0),
        "janosi_k_m": (0.020, 0.040),
    },
    "tar_megaripple": {
        "k_phi": (0.2e6, 0.6e6),
        "k_c": (0.0, 1.0e4),
        "n_sinkage": (1.1, 1.35),
        "cohesion_pa": (0.0, 200.0),
        "friction_deg": (22.0, 29.0),
        "janosi_k_m": (0.030, 0.060),
    },
    "dust_mantled_slope": {
        "k_phi": (0.3e6, 1.0e6),
        "k_c": (0.0, 1.5e4),
        "n_sinkage": (1.05, 1.3),
        "cohesion_pa": (0.0, 400.0),
        "friction_deg": (24.0, 31.0),
        "janosi_k_m": (0.025, 0.050),
    },
    "lunar_highland_regolith": {
        "k_phi": (0.8e6, 1.8e6),
        "k_c": (0.0, 5.0e4),
        "n_sinkage": (1.0, 1.15),
        "cohesion_pa": (300.0, 1.2e3),
        "friction_deg": (33.0, 40.0),
        "janosi_k_m": (0.015, 0.025),
    },
}


class GroundLeakageError(RuntimeError):
    """Raised immediately if a blind-split agent attempts to read sealed ground truth."""


class SiteSpec(BaseModel):
    """Spatial, orbital-illumination, and split specification for a planetary site."""

    model_config = ConfigDict(extra="forbid")

    site_id: str = Field(min_length=1)
    body: Literal["mars", "moon"] = "mars"
    gravity_mps2: float = Field(default=3.72076, gt=0.1, lt=30.0)
    center_lat_deg: float = Field(ge=-90.0, le=90.0)
    center_lon_deg: float = Field(ge=-180.0, le=360.0)
    size_xy_m: tuple[float, float] = (100.0, 100.0)
    dtm_resolution_m: float = Field(default=1.0, gt=0.01, le=100.0)
    ortho_resolution_m: float = Field(default=0.25, gt=0.01, le=50.0)
    hirise_sun_azimuth_deg: float = Field(ge=0.0, lt=360.0)
    hirise_sun_elevation_deg: float = Field(gt=0.5, le=90.0)
    hirise_incidence_deg: Optional[float] = Field(default=None, ge=0.0, lt=89.5)
    dust_optical_depth_tau: float = Field(default=0.45, ge=0.0, le=5.0)
    pds_sol_range: Optional[tuple[int, int]] = None
    segment_index: Optional[int] = Field(default=None, ge=1)
    data_split: Literal["train_evolve", "blind_test", "lunar_zeroshot"] = "train_evolve"

    @model_validator(mode="after")
    def _validate_geometry_and_sun(self) -> "SiteSpec":
        sx, sy = self.size_xy_m
        if sx <= 0.0 or sy <= 0.0:
            raise ValueError(f"size_xy_m must be strictly positive, got {self.size_xy_m}")
        if self.hirise_incidence_deg is None:
            self.hirise_incidence_deg = round(90.0 - self.hirise_sun_elevation_deg, 6)
        else:
            expected_el = 90.0 - self.hirise_incidence_deg
            if abs(expected_el - self.hirise_sun_elevation_deg) > 1.0:
                raise ValueError(
                    f"Inconsistent sun elevation ({self.hirise_sun_elevation_deg} deg) "
                    f"and incidence angle ({self.hirise_incidence_deg} deg)"
                )
        if self.pds_sol_range is not None and self.pds_sol_range[0] > self.pds_sol_range[1]:
            raise ValueError(f"Invalid pds_sol_range: {self.pds_sol_range}")
        return self

    @property
    def shadow_azimuth_deg(self) -> float:
        """Direction the shadow falls toward (CW from North, degrees)."""
        return (self.hirise_sun_azimuth_deg + 180.0) % 360.0


class BoulderSpec(BaseModel):
    """Single 3D boulder / rock obstacle in Local Level Frame (+X East, +Y North, +Z Up)."""

    model_config = ConfigDict(extra="forbid")

    boulder_id: str = Field(min_length=1)
    x_m: float
    y_m: float
    z_base_m: float
    height_m: float = Field(gt=0.02, lt=15.0, description="Total rock height including buried base [m]")
    semi_axes_m: tuple[float, float, float] = Field(
        description="Half-extents (a_major, b_minor, c_vertical) [m]"
    )
    yaw_deg: float = Field(ge=-360.0, le=360.0)
    burial_ratio: float = Field(ge=0.0, le=0.7, default=0.25)
    morphology: BoulderMorphology = "angular_basalt"
    shadow_length_m: float = Field(ge=0.0)
    local_slope_deg: float = Field(ge=0.0, le=85.0, default=0.0)
    confidence: float = Field(ge=0.0, le=1.0, default=0.8)
    source: Literal["hirise_shadow", "critic_patch", "procedural_subres"] = "hirise_shadow"

    @model_validator(mode="after")
    def _validate_axes(self) -> "BoulderSpec":
        a, b, c = self.semi_axes_m
        if a <= 0.0 or b <= 0.0 or c <= 0.0:
            raise ValueError(f"All semi_axes_m must be positive, got {self.semi_axes_m}")
        return self

    @property
    def exposed_height_m(self) -> float:
        return self.height_m * (1.0 - self.burial_ratio)

    @property
    def equivalent_diameter_m(self) -> float:
        a, b, _ = self.semi_axes_m
        return 2.0 * math.sqrt(a * b)


# Public schema alias
BoulderInstance = BoulderSpec


class BoulderCatalog(BaseModel):
    """Collection of 3D boulders with Golombek Size-Frequency Distribution summary."""

    model_config = ConfigDict(extra="forbid")

    site_id: str
    boulders: list[BoulderSpec] = Field(default_factory=list)
    cfa_percent: float = Field(ge=0.0, le=100.0, default=0.0)
    power_law_q: float = Field(gt=0.0, default=3.31)

    @classmethod
    def from_boulders(
        cls,
        site_id: str,
        boulders: list[BoulderSpec],
        area_m2: float,
    ) -> "BoulderCatalog":
        if area_m2 <= 0.0:
            raise ValueError(f"area_m2 must be positive, got {area_m2}")
        rock_area = sum(math.pi * b.semi_axes_m[0] * b.semi_axes_m[1] for b in boulders)
        cfa_fraction = min(0.999, rock_area / area_m2)
        cfa_pct = cfa_fraction * 100.0
        # Golombek & Rapp (1997): q(k) = 1.79 + 0.152 / k
        k_eff = max(cfa_fraction, 0.01)
        q_val = 1.79 + 0.152 / k_eff
        return cls(
            site_id=site_id,
            boulders=boulders,
            cfa_percent=round(cfa_pct, 4),
            power_law_q=round(q_val, 4),
        )


class BekkerWongParams(BaseModel):
    """Bekker-Wong + Janosi-Hanamoto SCM terramechanics & Hapke surface reflectance parameters."""

    model_config = ConfigDict(extra="forbid")

    k_c: float = Field(ge=0.0, le=5.0e5, description="Cohesive modulus [N/m^(n+1)]")
    k_phi: float = Field(gt=0.0, le=5.0e7, description="Frictional modulus [N/m^(n+2)]")
    n_sinkage: float = Field(ge=0.4, le=1.6, description="Sinkage exponent [-]")
    cohesion_pa: float = Field(ge=0.0, le=5.0e4, description="Mohr cohesion [Pa]")
    friction_deg: float = Field(ge=15.0, le=50.0, description="Internal friction angle [deg]")
    janosi_k_m: float = Field(gt=0.001, le=0.1, description="Janosi shear deformation modulus [m]")
    elastic_stiffness: float = Field(default=2.0e8, gt=1.0e5, description="SCM elastic K [Pa/m]")
    damping_r: float = Field(default=3.0e4, ge=0.0, description="SCM damping R [Pa*s/m]")
    hapke_w: float = Field(default=0.45, ge=0.05, le=0.95, description="Single-scattering albedo w")
    hapke_b: float = Field(default=0.25, ge=-1.0, le=1.0, description="Phase function asymmetry b")

    def validate_for_unit(self, geologic_unit: GeologicUnit, tolerance: float = 1e-6) -> None:
        """Enforce strict JPL per-unit physical bounds to prevent reward hacking."""
        bounds = SOIL_PHYSICS_BOUNDS[geologic_unit]
        violations: list[str] = []
        for field_name, (lo, hi) in bounds.items():
            val = getattr(self, field_name)
            if val < lo * (1.0 - tolerance) - 1e-9 or val > hi * (1.0 + tolerance) + 1e-9:
                violations.append(f"{field_name}={val} outside JPL bounds [{lo}, {hi}] for '{geologic_unit}'")
        if violations:
            raise ValueError("Physical parameter bound violation: " + "; ".join(violations))


class TerramechanicsPatch(BaseModel):
    """Spatially localized geologic unit with strictly bounded Bekker-Wong parameters."""

    model_config = ConfigDict(extra="forbid")

    patch_id: str = Field(min_length=1)
    geologic_unit: GeologicUnit
    polygon_local_m: list[tuple[float, float]] = Field(min_length=3)
    crism_mineral_signature: dict[str, float] = Field(default_factory=dict)
    ripple_wavelength_m: Optional[float] = Field(default=None, gt=0.0)
    params: BekkerWongParams
    is_rigid_override: bool = False
    rigid_friction_mu: float = Field(default=0.75, ge=0.2, le=1.2)
    priority: int = Field(default=0, description="Higher priority overrides lower priority patches")

    @model_validator(mode="after")
    def _enforce_jpl_unit_bounds(self) -> "TerramechanicsPatch":
        if self.is_rigid_override and self.geologic_unit not in ("exposed_bedrock", "fractured_pavement"):
            raise ValueError(
                f"is_rigid_override=True is only physically valid for bedrock/pavement, "
                f"not '{self.geologic_unit}'"
            )
        if not self.is_rigid_override:
            self.params.validate_for_unit(self.geologic_unit)
        return self


class DriveSegmentTruth(BaseModel):
    """Real NASA PDS4 / MMGIS rover traverse ground truth for a single drive segment."""

    model_config = ConfigDict(extra="forbid")

    segment_id: str
    segment_index: Optional[int] = Field(default=None, ge=1)
    mission: Literal["mars2020", "msl"] = "mars2020"
    body: Literal["mars", "moon"] = "mars"
    sol_start: int = Field(ge=0)
    sol_end: int = Field(ge=0)
    rmc_start: Optional[str] = None
    rmc_end: Optional[str] = None
    waypoints_local_m: list[tuple[float, float, float]] = Field(min_length=2)
    distance_odom_m: float = Field(gt=0.0)
    distance_true_m: float = Field(ge=0.0)
    slip_longitudinal: Optional[float] = Field(default=None, ge=-0.5, le=1.0)
    slip_lateral_m: Optional[float] = Field(default=None, ge=0.0)
    vo_converged: bool = False
    pitch_deg_series: list[float] = Field(default_factory=list)
    roll_deg_series: list[float] = Field(default_factory=list)
    yaw_deg_series: list[float] = Field(default_factory=list)
    provenance_url: str = Field(min_length=1)
    quality_tier: Literal["A_vo_slip", "B_msl_vo_slip", "C_attitude_only"] = "A_vo_slip"

    @model_validator(mode="after")
    def _validate_sol_and_slip(self) -> "DriveSegmentTruth":
        if self.sol_start > self.sol_end:
            raise ValueError(f"sol_start ({self.sol_start}) > sol_end ({self.sol_end})")
        if self.quality_tier in ("A_vo_slip", "B_msl_vo_slip") and self.slip_longitudinal is None:
            raise ValueError(f"quality_tier='{self.quality_tier}' requires non-null slip_longitudinal")
        return self


class HapkePhotometryConfig(BaseModel):
    """Planetary photometric & ephemeris rendering configuration for Mitsuba 3 HapkeBSDF."""

    model_config = ConfigDict(extra="forbid")

    sun_az_deg: float = Field(ge=0.0, lt=360.0)
    sun_el_deg: float = Field(gt=0.5, le=90.0)
    dust_tau: float = Field(default=0.45, ge=0.0, le=5.0)
    albedo_raster_path: Optional[str] = None
    default_w: float = Field(default=0.52, ge=0.05, le=0.95)
    default_b: float = Field(default=0.25, ge=-1.0, le=1.0)
    opposition_B0: float = Field(default=1.0, ge=0.0, le=4.0)
    opposition_h: float = Field(default=0.06, gt=0.0, le=1.0)
    roughness_theta_deg: float = Field(default=18.0, ge=0.0, le=60.0)


class WorldSpec(BaseModel):
    """Complete compiled planetary world artifact serialized between SDK and sim engines."""

    model_config = ConfigDict(extra="forbid")

    site: SiteSpec
    dtm_path: Optional[str] = None
    ortho_path: Optional[str] = None
    micro_roughness_rms_m: float = Field(default=0.015, ge=0.0, le=0.5)
    default_geologic_unit: GeologicUnit = "cohesive_regolith"
    boulder_catalog: BoulderCatalog
    terramechanics_patches: list[TerramechanicsPatch] = Field(default_factory=list)
    photometry: Optional[HapkePhotometryConfig] = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class TripleOracleReport(BaseModel):
    """Quantitative physical/observational verification report from the 3 external oracles."""

    model_config = ConfigDict(extra="forbid")

    site_id: str
    iteration: int = Field(ge=0)
    # Oracle 1: Orbital HiRISE shadow & reflectance re-rendering (ALWAYS available)
    orbital_shadow_iou: float = Field(ge=0.0, le=1.0)
    outcrop_boulder_shadow_iou: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    raw_shadow_iou: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    tar_mask_fraction: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    farfield_skirt_used: bool = False
    orbital_l1_reflectance: float = Field(ge=0.0)
    orbital_hotspots_xy: list[tuple[float, float, str]] = Field(default_factory=list)
    # Oracle 2: Ground Navcam CAHVOR verification (ONLY train_evolve or post-unblind eval)
    navcam_horizon_rmse_px: Optional[float] = Field(default=None, ge=0.0)
    navcam_sfd_wasserstein: Optional[float] = Field(default=None, ge=0.0)
    # Oracle 3: Rover dynamics & wheel slip telemetry (ONLY train_evolve or post-unblind eval)
    slip_longitudinal_mae: Optional[float] = Field(default=None, ge=0.0)
    slip_lateral_mae_m: Optional[float] = Field(default=None, ge=0.0)
    pitch_rmse_deg: Optional[float] = Field(default=None, ge=0.0)
    roll_rmse_deg: Optional[float] = Field(default=None, ge=0.0)
    passed_all_gates: bool = False
    critic_patch_instructions: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Strict Critic WorldPatch & WorldPatchAction Schemas
# ---------------------------------------------------------------------------


class DeleteBouldersInROIAction(BaseModel):
    """Delete false-positive boulders inside a Local Level box [x_min..x_max, y_min..y_max] or circle."""

    model_config = ConfigDict(extra="forbid")

    action_type: Literal["delete_boulders_in_roi"] = "delete_boulders_in_roi"
    x_min_m: Optional[float] = None
    x_max_m: Optional[float] = None
    y_min_m: Optional[float] = None
    y_max_m: Optional[float] = None
    center_x_m: Optional[float] = None
    center_y_m: Optional[float] = None
    radius_m: Optional[float] = Field(default=None, gt=0.0)
    min_height_m: Optional[float] = Field(default=None, ge=0.0)
    max_height_m: Optional[float] = Field(default=None, gt=0.0)
    min_diameter_m: Optional[float] = Field(default=None, ge=0.0)
    only_source: Optional[Literal["hirise_shadow", "critic_patch", "procedural_subres"]] = None
    reason: str = ""

    @computed_field
    @property
    def action(self) -> str:
        return self.action_type

    @model_validator(mode="after")
    def _validate_roi(self) -> "DeleteBouldersInROIAction":
        has_box = all(v is not None for v in (self.x_min_m, self.x_max_m, self.y_min_m, self.y_max_m))
        has_circle = all(v is not None for v in (self.center_x_m, self.center_y_m, self.radius_m))
        if not has_box and not has_circle:
            raise ValueError(
                "DeleteBouldersInROIAction requires either box (x_min_m, x_max_m, y_min_m, y_max_m) "
                "or circle (center_x_m, center_y_m, radius_m)"
            )
        if has_box:
            assert self.x_min_m is not None and self.x_max_m is not None
            assert self.y_min_m is not None and self.y_max_m is not None
            if self.x_min_m >= self.x_max_m or self.y_min_m >= self.y_max_m:
                raise ValueError(
                    f"Invalid ROI bounds: x=[{self.x_min_m}, {self.x_max_m}], y=[{self.y_min_m}, {self.y_max_m}]"
                )
        if (
            self.min_height_m is not None
            and self.max_height_m is not None
            and self.min_height_m > self.max_height_m
        ):
            raise ValueError(f"min_height_m ({self.min_height_m}) > max_height_m ({self.max_height_m})")
        return self


class AddBoulderAction(BaseModel):
    """Add a missing 3D boulder via observed shadow length or explicit height."""

    model_config = ConfigDict(extra="forbid")

    action_type: Literal["add_boulder"] = "add_boulder"
    x_m: float
    y_m: float
    major_axis_m: float = Field(gt=0.1, le=12.0)
    shadow_len_m: Optional[float] = Field(default=None, gt=0.0, le=20.0)
    height_m: Optional[float] = Field(default=None, gt=0.05, lt=15.0)
    yaw_deg: float = Field(default=0.0, ge=-360.0, le=360.0)
    burial_ratio: float = Field(default=0.25, ge=0.0, le=0.7)
    morphology: BoulderMorphology = "angular_basalt"
    confidence: float = Field(default=0.85, ge=0.0, le=1.0)
    boulder_id: Optional[str] = None
    reason: str = ""

    @computed_field
    @property
    def action(self) -> str:
        return self.action_type

    @model_validator(mode="after")
    def _require_shadow_or_height(self) -> "AddBoulderAction":
        if self.shadow_len_m is None and self.height_m is None:
            raise ValueError("AddBoulderAction requires either 'shadow_len_m' or 'height_m'")
        return self


class PaintSoilPatchAction(BaseModel):
    """Add or update a polygon terramechanics patch strictly validated against JPL bounds."""

    model_config = ConfigDict(extra="forbid")

    action_type: Literal["paint_soil_patch"] = "paint_soil_patch"
    patch_id: str = Field(min_length=1)
    geologic_unit: GeologicUnit
    polygon_local_m: list[tuple[float, float]] = Field(min_length=3)
    params: Optional[BekkerWongParams] = None
    ripple_wavelength_m: Optional[float] = Field(default=None, gt=0.0)
    crism_mineral_signature: dict[str, float] = Field(default_factory=dict)
    is_rigid_override: bool = False
    priority: int = 10
    reason: str = ""

    @computed_field
    @property
    def action(self) -> str:
        return self.action_type

    @model_validator(mode="after")
    def _validate_soil_bounds(self) -> "PaintSoilPatchAction":
        if self.is_rigid_override and self.geologic_unit not in ("exposed_bedrock", "fractured_pavement"):
            raise ValueError(
                f"is_rigid_override=True is invalid for geologic_unit='{self.geologic_unit}'"
            )
        if self.params is not None and not self.is_rigid_override:
            self.params.validate_for_unit(self.geologic_unit)
        return self


class AdjustSoilManifoldAction(BaseModel):
    """Guardrail #3 compliant 2-DOF bounded soil calibration (stiffness lambda + friction delta)."""

    model_config = ConfigDict(extra="forbid")

    action_type: Literal["adjust_soil_manifold"] = "adjust_soil_manifold"
    target_patch_id: Optional[str] = None
    target_unit: Optional[GeologicUnit] = None
    stiffness_scale_lambda: float = Field(default=1.0, gt=0.05, le=20.0)
    friction_delta_deg: float = Field(default=0.0, ge=-15.0, le=15.0)
    apply_to_all_patches: bool = False
    reason: str = ""

    @computed_field
    @property
    def action(self) -> str:
        return self.action_type

    @model_validator(mode="after")
    def _validate_target(self) -> "AdjustSoilManifoldAction":
        if not self.apply_to_all_patches and self.target_patch_id is None and self.target_unit is None:
            raise ValueError(
                "AdjustSoilManifoldAction must specify 'target_patch_id', 'target_unit', "
                "or set apply_to_all_patches=True"
            )
        return self


class TuneHapkeAction(BaseModel):
    """Update physically bounded Hapke photometric and atmospheric dust parameters."""

    model_config = ConfigDict(extra="forbid")

    action_type: Literal["tune_hapke"] = "tune_hapke"
    default_w: Optional[float] = Field(default=None, ge=0.05, le=0.95)
    default_b: Optional[float] = Field(default=None, ge=-1.0, le=1.0)
    dust_tau: Optional[float] = Field(default=None, ge=0.0, le=5.0)
    opposition_B0: Optional[float] = Field(default=None, ge=0.0, le=4.0)
    opposition_h: Optional[float] = Field(default=None, gt=0.0, le=1.0)
    roughness_theta_deg: Optional[float] = Field(default=None, ge=0.0, le=60.0)
    reason: str = ""

    @computed_field
    @property
    def action(self) -> str:
        return self.action_type

    @model_validator(mode="after")
    def _at_least_one_field(self) -> "TuneHapkeAction":
        fields = (
            self.default_w,
            self.default_b,
            self.dust_tau,
            self.opposition_B0,
            self.opposition_h,
            self.roughness_theta_deg,
        )
        if all(v is None for v in fields):
            raise ValueError("TuneHapkeAction must specify at least one photometric parameter")
        return self


class EnableTarFftFilterAction(BaseModel):
    """Run 2D FFT TAR megaripple segmentation to suppress false ripple-trough boulders & paint TAR soil."""

    model_config = ConfigDict(extra="forbid")

    action_type: Literal["enable_tar_fft_filter"] = "enable_tar_fft_filter"
    score_thresh: float = Field(default=0.20, ge=0.05, le=0.85)
    wavelength_range_m: tuple[float, float] = (1.5, 8.0)
    tar_overlap_thresh: float = Field(default=0.35, ge=0.05, le=0.95)
    max_blob_aspect_ratio: float = Field(default=2.6, ge=1.3, le=10.0)
    auto_paint_tar_patches: bool = True
    re_detect_boulders: bool = True
    shadow_z_thresh: Optional[float] = Field(default=None, gt=0.5, le=6.0)
    reason: str = ""

    @computed_field
    @property
    def action(self) -> str:
        return self.action_type

    @model_validator(mode="after")
    def _validate_wavelength_range(self) -> "EnableTarFftFilterAction":
        lo, hi = self.wavelength_range_m
        if not (0.5 <= lo < hi <= 25.0):
            raise ValueError(f"Invalid wavelength_range_m={self.wavelength_range_m}")
        return self


class ScaleBoulderHeightsAction(BaseModel):
    """Uniformly scale boulder heights (globally or within an ROI) when orbital shadows are systematically long/short."""

    model_config = ConfigDict(extra="forbid")

    action_type: Literal["scale_boulder_heights"] = "scale_boulder_heights"
    scale_factor: float = Field(gt=0.2, le=3.0)
    x_min_m: Optional[float] = None
    x_max_m: Optional[float] = None
    y_min_m: Optional[float] = None
    y_max_m: Optional[float] = None
    reason: str = ""

    @computed_field
    @property
    def action(self) -> str:
        return self.action_type


WorldPatchAction = Annotated[
    Union[
        DeleteBouldersInROIAction,
        AddBoulderAction,
        PaintSoilPatchAction,
        AdjustSoilManifoldAction,
        TuneHapkeAction,
        EnableTarFftFilterAction,
        ScaleBoulderHeightsAction,
    ],
    Field(discriminator="action_type"),
]


class WorldPatch(BaseModel):
    """Auditable, transactional critic edit batch consumed by PlanetaryWorldBuilder.apply_critic_patch()."""

    model_config = ConfigDict(extra="forbid")

    patch_id: Optional[str] = None
    site_id: str = Field(min_length=1)
    iteration: int = Field(ge=0)
    author: Literal["frontier_teacher", "local_vlm", "evolved_skill", "human"] = "local_vlm"
    diagnosis: str = Field(min_length=1)
    actions: list[WorldPatchAction] = Field(min_length=1)

    @model_validator(mode="before")
    @classmethod
    def _normalize_vlm_aliases(cls, data: Any) -> Any:
        """Accept both canonical `action_type` and VLM-friendly `action` / `geologic_unit` aliases."""
        if not isinstance(data, dict):
            return data
        out = dict(data)
        raw_actions = out.get("actions")
        if isinstance(raw_actions, list):
            norm_actions = []
            for item in raw_actions:
                if isinstance(item, dict):
                    act = dict(item)
                    if "action_type" not in act and "action" in act:
                        act["action_type"] = act.pop("action")
                    elif "action_type" in act and "action" in act:
                        act.pop("action")
                    if act.get("action_type") == "adjust_soil_manifold" and "target_unit" not in act and "geologic_unit" in act:
                        act["target_unit"] = act.pop("geologic_unit")
                    norm_actions.append(act)
                else:
                    norm_actions.append(item)
            out["actions"] = norm_actions
        return out

    @model_validator(mode="after")
    def _ensure_patch_id(self) -> "WorldPatch":
        if not self.patch_id:
            self.patch_id = f"{self.site_id}_iter{self.iteration:02d}"
        return self


class BlindSplitGuard:
    """Hard runtime leakage barrier protecting blind-test segments (11-20) during compilation.

    During `blind_test` compilation (or any segment_index in [11, 20]), ANY attempt to read
    sealed ground-truth directories, Navcam imagery, PDS rover slip/attitude telemetry, or
    non-null Oracle 2/3 metrics raises `GroundLeakageError`.
    """

    FORBIDDEN_PATH_TOKENS: tuple[str, ...] = (
        "blind_test_gt_sealed",
        "gt_sealed",
        "navcam",
        "pds_places",
        "places",
        "ground_truth",
        "telemetry",
        "m20_traverse",
    )

    def __init__(
        self,
        data_split: Literal["train_evolve", "blind_test", "lunar_zeroshot"],
        segment_index: Optional[int] = None,
        sealed_eval_token: Optional[str] = None,
    ) -> None:
        self.data_split = data_split
        self.segment_index = segment_index
        self._sealed_eval_token = sealed_eval_token

    @classmethod
    def from_site(cls, site: SiteSpec, sealed_eval_token: Optional[str] = None) -> "BlindSplitGuard":
        return cls(
            data_split=site.data_split,
            segment_index=site.segment_index,
            sealed_eval_token=sealed_eval_token,
        )

    @property
    def is_blind_sealed(self) -> bool:
        if self._sealed_eval_token:
            return False
        if self.data_split == "blind_test":
            return True
        if self.segment_index is not None and 11 <= self.segment_index <= 20:
            return True
        return False

    def assert_path_allowed(self, path: str | Path) -> None:
        if not self.is_blind_sealed:
            return
        normalized = str(path).replace("\\", "/").lower()
        for token in self.FORBIDDEN_PATH_TOKENS:
            if token in normalized:
                raise GroundLeakageError(
                    f"Blocked ground-truth path '{path}' (matched forbidden token '{token}') "
                    f"in sealed blind split (data_split={self.data_split}, segment_index={self.segment_index})"
                )

    def assert_ground_truth_access(self, resource_name: str) -> None:
        if self.is_blind_sealed:
            raise GroundLeakageError(
                f"Blocked access to ground resource '{resource_name}' during sealed blind compilation "
                f"(data_split={self.data_split}, segment_index={self.segment_index}). "
                "Only orbital data and Oracle 1 are permitted before unsealing."
            )

    def assert_oracle_report_allowed(self, report: TripleOracleReport) -> None:
        if not self.is_blind_sealed:
            return
        leaked_fields = [
            name
            for name in (
                "navcam_horizon_rmse_px",
                "navcam_sfd_wasserstein",
                "slip_longitudinal_mae",
                "slip_lateral_mae_m",
                "pitch_rmse_deg",
                "roll_rmse_deg",
            )
            if getattr(report, name) is not None
        ]
        if leaked_fields:
            raise GroundLeakageError(
                f"Sealed blind split report '{report.site_id}' leaked ground Oracle 2/3 fields: {leaked_fields}"
            )

    def unseal_for_final_eval(self, audit_token: str) -> "BlindSplitGuard":
        if not audit_token or len(audit_token.strip()) < 6:
            raise ValueError("A non-empty audit_token (>=6 chars) is required to unseal final evaluation")
        return BlindSplitGuard(
            data_split=self.data_split,
            segment_index=self.segment_index,
            sealed_eval_token=audit_token.strip(),
        )
