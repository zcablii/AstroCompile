"""Typed PlanetaryWorldBuilder SDK orchestrating orbital grounding, TAR/CRISM, and transactional WorldPatch edits."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Literal, Optional

import numpy as np

from astrocompile.schemas import (
    AddBoulderAction,
    AdjustSoilManifoldAction,
    BekkerWongParams,
    BlindSplitGuard,
    BoulderCatalog,
    BoulderMorphology,
    BoulderSpec,
    DeleteBouldersInROIAction,
    EnableTarFftFilterAction,
    GeologicUnit,
    HapkePhotometryConfig,
    PaintSoilPatchAction,
    ScaleBoulderHeightsAction,
    SiteSpec,
    TerramechanicsPatch,
    TuneHapkeAction,
    WorldPatch,
    WorldSpec,
)
from astrocompile.sdk.shadow_inversion import (
    TarSegmentationResult,
    compute_local_slope_deg,
    detect_boulders_from_hirise_ortho,
    generate_subresolution_clasts,
    invert_boulder_height_from_shadow,
    sample_dtm_bilinear,
    segment_tar_megaripples_fft,
)
from astrocompile.sdk.terramechanics import (
    SpatialSoilField,
    apply_unit_manifold_adjustment,
    build_patches_from_crism_and_tar,
    build_spatial_soil_lookup,
    get_unit_nominal_params,
    map_crism_mineral_to_terramechanics,
)


class PlanetaryWorldBuilder:
    """Executable domain SDK for compiling planetary remote sensing into rover simulation worlds."""

    def __init__(
        self,
        spec: SiteSpec,
        blind_guard: Optional[BlindSplitGuard] = None,
        default_geologic_unit: Optional[GeologicUnit] = None,
    ) -> None:
        self.spec: SiteSpec = spec
        self.blind_guard: BlindSplitGuard = blind_guard or BlindSplitGuard.from_site(spec)
        self.default_geologic_unit: GeologicUnit = (
            default_geologic_unit
            if default_geologic_unit is not None
            else ("lunar_highland_regolith" if spec.body == "moon" else "cohesive_regolith")
        )
        self.dtm_path: Optional[str] = None
        self.ortho_path: Optional[str] = None
        self.dtm_array: Optional[np.ndarray] = None
        self.ortho_array: Optional[np.ndarray] = None
        self.dtm_res_m: float = spec.dtm_resolution_m
        self.ortho_res_m: float = spec.ortho_resolution_m
        self.x_origin_m: float = 0.0
        self.y_origin_m: float = 0.0
        self.micro_roughness_rms_m: float = 0.015
        self._boulders: list[BoulderSpec] = []
        self._patches: list[TerramechanicsPatch] = []
        self.photometry: Optional[HapkePhotometryConfig] = None
        self.tar_result: Optional[TarSegmentationResult] = None
        self.metadata: dict[str, Any] = {}
        self._patch_history: list[tuple[str, WorldSpec]] = []

    def load_base_dtm(
        self,
        dtm_cog_path: str | Path,
        micro_roughness_rms_m: float = 0.015,
        dtm_array: Optional[np.ndarray] = None,
        dtm_res_m: Optional[float] = None,
        x_origin_m: float = 0.0,
        y_origin_m: float = 0.0,
    ) -> None:
        """Bind a base DTM GeoTIFF (or in-memory array for fast tests) to the world builder."""
        self.blind_guard.assert_path_allowed(dtm_cog_path)
        self.dtm_path = str(dtm_cog_path)
        self.micro_roughness_rms_m = float(micro_roughness_rms_m)
        self.x_origin_m = float(x_origin_m)
        self.y_origin_m = float(y_origin_m)

        if dtm_array is not None:
            self.dtm_array = np.asarray(dtm_array, dtype=np.float64)
            if dtm_res_m is not None:
                self.dtm_res_m = float(dtm_res_m)
            return

        path_obj = Path(dtm_cog_path)
        if path_obj.exists():
            import rasterio

            with rasterio.open(path_obj) as src:
                band = src.read(1).astype(np.float64)
                if src.nodata is not None:
                    valid = band != src.nodata
                    fill = float(np.nanmedian(band[valid])) if np.any(valid) else 0.0
                    band = np.where(valid, band, fill)
                self.dtm_array = band
                self.dtm_res_m = float(dtm_res_m) if dtm_res_m is not None else float(abs(src.transform.a))

    def load_base_ortho(
        self,
        ortho_cog_path: str | Path,
        ortho_array: Optional[np.ndarray] = None,
        ortho_res_m: Optional[float] = None,
    ) -> None:
        """Bind a HiRISE/LROC ortho GeoTIFF (or in-memory array) for boulder & TAR FFT analysis."""
        self.blind_guard.assert_path_allowed(ortho_cog_path)
        self.ortho_path = str(ortho_cog_path)

        if ortho_array is not None:
            self.ortho_array = np.asarray(ortho_array, dtype=np.float64)
            if ortho_res_m is not None:
                self.ortho_res_m = float(ortho_res_m)
            return

        path_obj = Path(ortho_cog_path)
        if path_obj.exists():
            import rasterio

            with rasterio.open(path_obj) as src:
                band = src.read(1).astype(np.float64)
                if src.nodata is not None:
                    valid = band != src.nodata
                    fill = float(np.nanmedian(band[valid])) if np.any(valid) else 0.0
                    band = np.where(valid, band, fill)
                self.ortho_array = band
                self.ortho_res_m = float(ortho_res_m) if ortho_res_m is not None else float(abs(src.transform.a))

    def _ensure_ortho_loaded(self) -> np.ndarray:
        if self.ortho_array is None and self.ortho_path is not None:
            self.load_base_ortho(self.ortho_path)
        if self.ortho_array is None:
            raise ValueError("No HiRISE/LROC ortho imagery loaded; call load_base_ortho() first")
        return self.ortho_array

    def instantiate_boulder_from_shadow(
        self,
        x_m: float,
        y_m: float,
        shadow_len_m: float,
        major_axis_m: float,
        yaw_deg: float,
        morphology: BoulderMorphology = "angular_basalt",
        burial_ratio: float = 0.25,
        confidence: float = 0.85,
        source: Literal["hirise_shadow", "critic_patch", "procedural_subres"] = "hirise_shadow",
        boulder_id: Optional[str] = None,
    ) -> BoulderSpec:
        """Instantiate a single slope-corrected 3D boulder directly from its observed shadow."""
        inv = invert_boulder_height_from_shadow(
            x_m=x_m,
            y_m=y_m,
            shadow_len_m=shadow_len_m,
            sun_az_deg=self.spec.hirise_sun_azimuth_deg,
            sun_el_deg=self.spec.hirise_sun_elevation_deg,
            dtm=self.dtm_array,
            dtm_pixel_size_m=self.dtm_res_m,
            x_origin_m=self.x_origin_m,
            y_origin_m=self.y_origin_m,
            burial_ratio=burial_ratio,
        )
        bid = boulder_id or f"{self.spec.site_id}_b{len(self._boulders) + 1:04d}"
        a_semi = max(0.05, 0.5 * major_axis_m)
        b_semi = max(0.04, 0.4 * major_axis_m)
        c_semi = max(0.03, 0.5 * inv.h_total_m)
        boulder = BoulderSpec(
            boulder_id=bid,
            x_m=round(x_m, 4),
            y_m=round(y_m, 4),
            z_base_m=round(inv.z_base_m, 4),
            height_m=round(inv.h_total_m, 4),
            semi_axes_m=(round(a_semi, 4), round(b_semi, 4), round(c_semi, 4)),
            yaw_deg=round(yaw_deg, 2),
            burial_ratio=burial_ratio,
            morphology=morphology,
            shadow_length_m=round(shadow_len_m, 4),
            local_slope_deg=round(inv.local_slope_deg, 2),
            confidence=confidence,
            source=source,
        )
        self._boulders.append(boulder)
        return boulder

    def detect_and_add_boulders_from_hirise(
        self,
        ortho: np.ndarray,
        ortho_path: Optional[str] = None,
        ortho_res_m: Optional[float] = None,
        replace_existing: bool = False,
        **detector_kwargs: Any,
    ) -> BoulderCatalog:
        """Run vectorized HiRISE shadow-blob detection and add (or replace) detected boulders."""
        if ortho_path is not None:
            self.blind_guard.assert_path_allowed(ortho_path)
            self.ortho_path = ortho_path
        self.ortho_array = np.asarray(ortho, dtype=np.float64)
        if ortho_res_m is not None:
            self.ortho_res_m = float(ortho_res_m)

        catalog = detect_boulders_from_hirise_ortho(
            ortho=self.ortho_array,
            sun_az_deg=self.spec.hirise_sun_azimuth_deg,
            sun_el_deg=self.spec.hirise_sun_elevation_deg,
            site_id=self.spec.site_id,
            ortho_res_m=self.ortho_res_m,
            dtm=self.dtm_array,
            dtm_res_m=self.dtm_res_m,
            x_origin_m=self.x_origin_m,
            y_origin_m=self.y_origin_m,
            **detector_kwargs,
        )
        if replace_existing:
            self._boulders = list(catalog.boulders)
        else:
            self._boulders.extend(catalog.boulders)
        return self.boulder_catalog

    def populate_subresolution_clasts(
        self,
        region_polygon: list[tuple[float, float]],
        cfa_percent: float,
        d_range_m: tuple[float, float] = (0.08, 0.25),
        seed: int = 42,
        max_clasts: int = 1500,
    ) -> list[BoulderSpec]:
        """Populate Golombek SFD sub-resolution clasts inside a polygon."""
        clasts = generate_subresolution_clasts(
            site_id=self.spec.site_id,
            region_polygon_m=region_polygon,
            cfa_percent=cfa_percent,
            d_range_m=d_range_m,
            dtm=self.dtm_array,
            dtm_res_m=self.dtm_res_m,
            x_origin_m=self.x_origin_m,
            y_origin_m=self.y_origin_m,
            seed=seed,
            max_clasts=max_clasts,
        )
        self._boulders.extend(clasts)
        return clasts

    def paint_terramechanics_patch(self, patch: TerramechanicsPatch) -> None:
        """Add or replace a spatially localized, JPL-bounded terramechanics patch."""
        self._patches = [p for p in self._patches if p.patch_id != patch.patch_id]
        self._patches.append(patch)

    def initialize_patches_from_crism_and_tar(
        self,
        crism_grid: Optional[dict[str, np.ndarray]] = None,
        tar_result: Optional[TarSegmentationResult] = None,
        albedo_grid: Optional[np.ndarray] = None,
        grid_cells_xy: tuple[int, int] = (4, 4),
        replace_existing: bool = True,
    ) -> list[TerramechanicsPatch]:
        """Populate physically bounded `TerramechanicsPatch` polygons from CRISM + TAR + DTM slope."""
        slope_grid: Optional[np.ndarray] = None
        if self.dtm_array is not None and self.dtm_array.shape[0] >= 3 and self.dtm_array.shape[1] >= 3:
            gy, gx = np.gradient(self.dtm_array, self.dtm_res_m)
            slope_grid = np.degrees(np.arctan(np.hypot(gx, gy)))

        eff_tar = tar_result if tar_result is not None else self.tar_result
        patches = build_patches_from_crism_and_tar(
            site_id=self.spec.site_id,
            size_xy_m=self.spec.size_xy_m,
            x_origin_m=self.x_origin_m,
            y_origin_m=self.y_origin_m,
            crism_grid=crism_grid,
            tar_result=eff_tar,
            slope_grid_deg=slope_grid,
            albedo_grid=albedo_grid,
            body=self.spec.body,
            grid_cells_xy=grid_cells_xy,
        )
        if replace_existing:
            self._patches = list(patches)
        else:
            for p in patches:
                self.paint_terramechanics_patch(p)
        return list(self._patches)

    @staticmethod
    def map_crism_mineral_to_terramechanics(
        crism_sr_stats: dict[str, float],
        ripple_wavelength_m: Optional[float] = None,
        slope_deg: float = 0.0,
        body: Literal["mars", "moon"] = "mars",
        albedo: Optional[float] = None,
    ) -> tuple[GeologicUnit, BekkerWongParams, bool]:
        """Static convenience entry mapping CRISM + HiRISE texture -> JPL-bounded soil prior."""
        return map_crism_mineral_to_terramechanics(
            crism_sr_stats=crism_sr_stats,
            ripple_wavelength_m=ripple_wavelength_m,
            slope_deg=slope_deg,
            body=body,
            albedo=albedo,
        )

    def configure_hapke_photometry(
        self,
        sun_az_deg: Optional[float] = None,
        sun_el_deg: Optional[float] = None,
        dust_tau: Optional[float] = None,
        albedo_raster_path: Optional[str] = None,
        default_w: Optional[float] = None,
        default_b: Optional[float] = None,
    ) -> HapkePhotometryConfig:
        """Configure planetary Hapke photometry and ephemeris illumination for Mitsuba 3."""
        if albedo_raster_path is not None:
            self.blind_guard.assert_path_allowed(albedo_raster_path)
        self.photometry = HapkePhotometryConfig(
            sun_az_deg=sun_az_deg if sun_az_deg is not None else self.spec.hirise_sun_azimuth_deg,
            sun_el_deg=sun_el_deg if sun_el_deg is not None else self.spec.hirise_sun_elevation_deg,
            dust_tau=dust_tau if dust_tau is not None else self.spec.dust_optical_depth_tau,
            albedo_raster_path=albedo_raster_path or self.ortho_path,
            default_w=default_w if default_w is not None else (0.24 if self.spec.body == "moon" else 0.52),
            default_b=default_b if default_b is not None else (-0.35 if self.spec.body == "moon" else 0.25),
        )
        return self.photometry

    # -----------------------------------------------------------------------
    # Deterministic, Transactional, Reversible Critic Patch Engine
    # -----------------------------------------------------------------------

    def _restore_from_world_spec(self, snapshot: WorldSpec) -> None:
        self.spec = snapshot.site.model_copy(deep=True)
        self.dtm_path = snapshot.dtm_path
        self.ortho_path = snapshot.ortho_path
        self.micro_roughness_rms_m = snapshot.micro_roughness_rms_m
        self.default_geologic_unit = snapshot.default_geologic_unit
        self._boulders = [b.model_copy(deep=True) for b in snapshot.boulder_catalog.boulders]
        self._patches = [p.model_copy(deep=True) for p in snapshot.terramechanics_patches]
        self.photometry = snapshot.photometry.model_copy(deep=True) if snapshot.photometry else None
        self.metadata = json.loads(json.dumps(snapshot.metadata))

    def rollback_last_patch(self) -> bool:
        """Revert the most recently applied `WorldPatch` cleanly to its pre-patch WorldSpec."""
        if not self._patch_history:
            return False
        _, prev_snapshot = self._patch_history.pop()
        self._restore_from_world_spec(prev_snapshot)
        return True

    def apply_critic_patch(self, patch: WorldPatch | dict[str, Any]) -> dict[str, Any]:
        """Atomically validate and apply a `WorldPatch` from Frontier Teacher or Local VLM.

        Saves a full pre-patch `WorldSpec` snapshot for `rollback_last_patch()`. If ANY action
        raises an error (e.g., JPL physical bounds violation, site mismatch, missing ortho),
        the builder automatically rolls back to the pre-patch state before propagating the error.
        Accepts canonical `self.spec.site_id` or anonymized `mars_tile_*` / `lunar_tile_*` IDs
        (Guardrail #2: Anony-Coords).
        """
        if not isinstance(patch, WorldPatch):
            patch = WorldPatch.model_validate(patch)

        anon_id = self.metadata.get("anonymous_site_id")
        is_anon_alias = patch.site_id.startswith(("mars_tile_", "lunar_tile_")) or (
            anon_id is not None and patch.site_id == anon_id
        )
        if patch.site_id != self.spec.site_id and not is_anon_alias:
            raise ValueError(
                f"WorldPatch site_id='{patch.site_id}' does not match builder site_id='{self.spec.site_id}'"
            )

        pre_snapshot = self.build_world_spec().model_copy(deep=True)
        boulders_before = len(self._boulders)
        patches_before = len(self._patches)
        action_logs: list[dict[str, Any]] = []

        try:
            for idx, action in enumerate(patch.actions):
                if isinstance(action, DeleteBouldersInROIAction):
                    kept: list[BoulderSpec] = []
                    removed_ids: list[str] = []
                    use_circle = action.radius_m is not None and action.center_x_m is not None and action.center_y_m is not None
                    for b in self._boulders:
                        if use_circle:
                            assert action.center_x_m is not None and action.center_y_m is not None and action.radius_m is not None
                            in_roi = math.hypot(b.x_m - action.center_x_m, b.y_m - action.center_y_m) <= action.radius_m
                        else:
                            assert action.x_min_m is not None and action.x_max_m is not None
                            assert action.y_min_m is not None and action.y_max_m is not None
                            in_roi = (
                                action.x_min_m <= b.x_m <= action.x_max_m
                                and action.y_min_m <= b.y_m <= action.y_max_m
                            )
                        match_h_min = action.min_height_m is None or b.height_m >= action.min_height_m
                        match_h_max = action.max_height_m is None or b.height_m <= action.max_height_m
                        match_diam = (
                            action.min_diameter_m is None
                            or b.equivalent_diameter_m >= action.min_diameter_m
                        )
                        match_src = action.only_source is None or b.source == action.only_source
                        if in_roi and match_h_min and match_h_max and match_diam and match_src:
                            removed_ids.append(b.boulder_id)
                        else:
                            kept.append(b)
                    self._boulders = kept
                    action_logs.append(
                        {
                            "index": idx,
                            "action_type": action.action_type,
                            "removed_count": len(removed_ids),
                            "removed_ids": removed_ids[:20],
                        }
                    )

                elif isinstance(action, AddBoulderAction):
                    if action.shadow_len_m is not None:
                        added = self.instantiate_boulder_from_shadow(
                            x_m=action.x_m,
                            y_m=action.y_m,
                            shadow_len_m=action.shadow_len_m,
                            major_axis_m=action.major_axis_m,
                            yaw_deg=action.yaw_deg,
                            morphology=action.morphology,
                            burial_ratio=action.burial_ratio,
                            confidence=action.confidence,
                            source="critic_patch",
                            boulder_id=action.boulder_id,
                        )
                    else:
                        assert action.height_m is not None
                        z_base = (
                            sample_dtm_bilinear(
                                self.dtm_array,
                                action.x_m,
                                action.y_m,
                                self.dtm_res_m,
                                self.x_origin_m,
                                self.y_origin_m,
                            )
                            if self.dtm_array is not None
                            else 0.0
                        )
                        slope_deg = (
                            compute_local_slope_deg(
                                self.dtm_array,
                                action.x_m,
                                action.y_m,
                                self.dtm_res_m,
                                self.x_origin_m,
                                self.y_origin_m,
                            )
                            if self.dtm_array is not None
                            else 0.0
                        )
                        h_exp = action.height_m * (1.0 - action.burial_ratio)
                        sh_est = h_exp / max(math.tan(math.radians(self.spec.hirise_sun_elevation_deg)), 1e-3)
                        bid = action.boulder_id or f"{self.spec.site_id}_cp{len(self._boulders) + 1:04d}"
                        added = BoulderSpec(
                            boulder_id=bid,
                            x_m=round(action.x_m, 4),
                            y_m=round(action.y_m, 4),
                            z_base_m=round(z_base, 4),
                            height_m=round(action.height_m, 4),
                            semi_axes_m=(
                                round(max(0.05, 0.5 * action.major_axis_m), 4),
                                round(max(0.04, 0.4 * action.major_axis_m), 4),
                                round(max(0.03, 0.5 * action.height_m), 4),
                            ),
                            yaw_deg=round(action.yaw_deg, 2),
                            burial_ratio=action.burial_ratio,
                            morphology=action.morphology,
                            shadow_length_m=round(sh_est, 4),
                            local_slope_deg=round(slope_deg, 2),
                            confidence=action.confidence,
                            source="critic_patch",
                        )
                        self._boulders.append(added)
                    action_logs.append(
                        {
                            "index": idx,
                            "action_type": action.action_type,
                            "boulder_id": added.boulder_id,
                            "height_m": added.height_m,
                        }
                    )

                elif isinstance(action, PaintSoilPatchAction):
                    eff_params = action.params or get_unit_nominal_params(action.geologic_unit)
                    soil_patch = TerramechanicsPatch(
                        patch_id=action.patch_id,
                        geologic_unit=action.geologic_unit,
                        polygon_local_m=action.polygon_local_m,
                        crism_mineral_signature=action.crism_mineral_signature,
                        ripple_wavelength_m=action.ripple_wavelength_m,
                        params=eff_params,
                        is_rigid_override=action.is_rigid_override,
                        priority=action.priority,
                    )
                    self.paint_terramechanics_patch(soil_patch)
                    action_logs.append(
                        {
                            "index": idx,
                            "action_type": action.action_type,
                            "patch_id": soil_patch.patch_id,
                            "geologic_unit": soil_patch.geologic_unit,
                            "k_phi": soil_patch.params.k_phi,
                            "friction_deg": soil_patch.params.friction_deg,
                        }
                    )

                elif isinstance(action, AdjustSoilManifoldAction):
                    updated_ids: list[str] = []
                    new_patches: list[TerramechanicsPatch] = []
                    for p in self._patches:
                        match = (
                            action.apply_to_all_patches
                            or (action.target_patch_id is not None and p.patch_id == action.target_patch_id)
                            or (action.target_unit is not None and p.geologic_unit == action.target_unit)
                        )
                        if match and not p.is_rigid_override:
                            adj_params = apply_unit_manifold_adjustment(
                                geologic_unit=p.geologic_unit,
                                base_params=p.params,
                                stiffness_scale_lambda=action.stiffness_scale_lambda,
                                friction_delta_deg=action.friction_delta_deg,
                            )
                            new_patches.append(p.model_copy(update={"params": adj_params}))
                            updated_ids.append(p.patch_id)
                        else:
                            new_patches.append(p)
                    # If no existing patch matched `target_unit` (e.g., fresh base world with only default soil),
                    # materialize a full-site calibrated patch so the VLM's 2-DOF calibration takes real effect!
                    if not updated_ids and action.target_unit is not None:
                        sx, sy = self.spec.size_xy_m
                        x0, y0 = self.x_origin_m, self.y_origin_m
                        base_p = get_unit_nominal_params(action.target_unit)
                        adj_p = apply_unit_manifold_adjustment(
                            geologic_unit=action.target_unit,
                            base_params=base_p,
                            stiffness_scale_lambda=action.stiffness_scale_lambda,
                            friction_delta_deg=action.friction_delta_deg,
                        )
                        pid = f"{self.spec.site_id}_manifold_{action.target_unit}"
                        new_patches.append(
                            TerramechanicsPatch(
                                patch_id=pid,
                                geologic_unit=action.target_unit,
                                polygon_local_m=[
                                    (x0, y0),
                                    (x0 + sx, y0),
                                    (x0 + sx, y0 + sy),
                                    (x0, y0 + sy),
                                ],
                                params=adj_p,
                                priority=2,
                            )
                        )
                        updated_ids.append(pid)
                    self._patches = new_patches
                    action_logs.append(
                        {
                            "index": idx,
                            "action_type": action.action_type,
                            "updated_patch_ids": updated_ids,
                            "stiffness_scale_lambda": action.stiffness_scale_lambda,
                            "friction_delta_deg": action.friction_delta_deg,
                        }
                    )

                elif isinstance(action, TuneHapkeAction):
                    phot = self.photometry or self.configure_hapke_photometry()
                    updates = {
                        k: v
                        for k, v in action.model_dump(exclude={"action_type"}).items()
                        if v is not None
                    }
                    self.photometry = phot.model_copy(update=updates)
                    action_logs.append(
                        {
                            "index": idx,
                            "action_type": action.action_type,
                            "updated_fields": updates,
                        }
                    )

                elif isinstance(action, EnableTarFftFilterAction):
                    ortho = self._ensure_ortho_loaded()
                    tar_res = segment_tar_megaripples_fft(
                        ortho=ortho,
                        ortho_res_m=self.ortho_res_m,
                        x_origin_m=self.x_origin_m,
                        y_origin_m=self.y_origin_m,
                        wavelength_range_m=action.wavelength_range_m,
                        score_thresh=action.score_thresh,
                    )
                    self.tar_result = tar_res
                    self.metadata["tar_fft_enabled"] = True
                    self.metadata["tar_fft"] = {
                        "tar_fraction": tar_res.tar_fraction,
                        "dominant_wavelength_m": tar_res.dominant_wavelength_m,
                        "dominant_orientation_deg": tar_res.dominant_orientation_deg,
                        "num_tar_zones": len(tar_res.tar_polygons_local_m),
                    }
                    if action.re_detect_boulders:
                        det_kwargs: dict[str, Any] = {
                            "tar_mask": tar_res.tar_mask,
                            "filter_ripples": True,
                            "ripple_orientation_deg": tar_res.dominant_orientation_deg,
                            "tar_overlap_thresh": action.tar_overlap_thresh,
                            "max_blob_aspect_ratio": action.max_blob_aspect_ratio,
                        }
                        if action.shadow_z_thresh is not None:
                            det_kwargs["shadow_z_thresh"] = action.shadow_z_thresh
                        # Preserve manually added critic_patch boulders while replacing raw hirise_shadow detections
                        manual_boulders = [b for b in self._boulders if b.source == "critic_patch"]
                        self.detect_and_add_boulders_from_hirise(
                            ortho=ortho,
                            ortho_res_m=self.ortho_res_m,
                            replace_existing=True,
                            **det_kwargs,
                        )
                        self._boulders.extend(manual_boulders)

                    tar_patches_added = 0
                    if action.auto_paint_tar_patches and tar_res.tar_polygons_local_m and self.spec.body == "mars":
                        wl = tar_res.dominant_wavelength_m or 4.0
                        _, tar_params, tar_rigid = map_crism_mineral_to_terramechanics(
                            crism_sr_stats={}, ripple_wavelength_m=wl, body="mars"
                        )
                        for p_idx, poly in enumerate(tar_res.tar_polygons_local_m, start=1):
                            self.paint_terramechanics_patch(
                                TerramechanicsPatch(
                                    patch_id=f"{self.spec.site_id}_tar_fft_{p_idx:02d}",
                                    geologic_unit="tar_megaripple",
                                    polygon_local_m=poly,
                                    ripple_wavelength_m=round(wl, 3),
                                    params=tar_params,
                                    is_rigid_override=tar_rigid,
                                    priority=10,
                                )
                            )
                            tar_patches_added += 1

                    action_logs.append(
                        {
                            "index": idx,
                            "action_type": action.action_type,
                            "tar_fraction": tar_res.tar_fraction,
                            "dominant_wavelength_m": tar_res.dominant_wavelength_m,
                            "dominant_orientation_deg": tar_res.dominant_orientation_deg,
                            "tar_patches_added": tar_patches_added,
                        }
                    )

                elif isinstance(action, ScaleBoulderHeightsAction):
                    has_box = all(
                        v is not None for v in (action.x_min_m, action.x_max_m, action.y_min_m, action.y_max_m)
                    )
                    scaled_count = 0
                    updated_boulders: list[BoulderSpec] = []
                    for b in self._boulders:
                        in_roi = True
                        if has_box:
                            assert action.x_min_m is not None and action.x_max_m is not None
                            assert action.y_min_m is not None and action.y_max_m is not None
                            in_roi = action.x_min_m <= b.x_m <= action.x_max_m and action.y_min_m <= b.y_m <= action.y_max_m
                        if in_roi:
                            new_h = float(np.clip(b.height_m * action.scale_factor, 0.05, 14.5))
                            a_s, b_s, _ = b.semi_axes_m
                            updated_boulders.append(
                                b.model_copy(
                                    update={
                                        "height_m": round(new_h, 4),
                                        "semi_axes_m": (a_s, b_s, round(max(0.03, 0.5 * new_h), 4)),
                                    }
                                )
                            )
                            scaled_count += 1
                        else:
                            updated_boulders.append(b)
                    self._boulders = updated_boulders
                    action_logs.append(
                        {
                            "index": idx,
                            "action_type": action.action_type,
                            "scale_factor": action.scale_factor,
                            "scaled_count": scaled_count,
                        }
                    )
                else:
                    raise ValueError(f"Unsupported WorldPatchAction: {type(action)}")

        except Exception:
            # Transactional guarantee: roll back partial mutations cleanly
            self._restore_from_world_spec(pre_snapshot)
            raise

        self._patch_history.append((patch.patch_id, pre_snapshot))
        applied_log = self.metadata.setdefault("applied_patches", [])
        applied_log.append(
            {
                "patch_id": patch.patch_id,
                "iteration": patch.iteration,
                "author": patch.author,
                "diagnosis": patch.diagnosis,
                "actions_count": len(patch.actions),
            }
        )
        return {
            "patch_id": patch.patch_id,
            "site_id": patch.site_id,
            "iteration": patch.iteration,
            "author": patch.author,
            "diagnosis": patch.diagnosis,
            "actions_applied": len(patch.actions),
            "boulders_before": boulders_before,
            "boulders_after": len(self._boulders),
            "patches_before": patches_before,
            "patches_after": len(self._patches),
            "action_logs": action_logs,
            "reversible_stack_depth": len(self._patch_history),
        }

    @property
    def boulder_catalog(self) -> BoulderCatalog:
        area_m2 = self.spec.size_xy_m[0] * self.spec.size_xy_m[1]
        return BoulderCatalog.from_boulders(
            site_id=self.spec.site_id,
            boulders=list(self._boulders),
            area_m2=area_m2,
        )

    def build_soil_field(self) -> SpatialSoilField:
        """Build fast spatial soil callback for PyChrono veh.SCMTerrain."""
        return build_spatial_soil_lookup(
            patches=list(self._patches),
            default_unit=self.default_geologic_unit,
        )

    def build_world_spec(self) -> WorldSpec:
        """Assemble immutable, validated `WorldSpec` artifact."""
        phot = self.photometry or self.configure_hapke_photometry()
        return WorldSpec(
            site=self.spec,
            dtm_path=self.dtm_path,
            ortho_path=self.ortho_path,
            micro_roughness_rms_m=self.micro_roughness_rms_m,
            default_geologic_unit=self.default_geologic_unit,
            boulder_catalog=self.boulder_catalog,
            terramechanics_patches=list(self._patches),
            photometry=phot,
            metadata=dict(self.metadata),
        )

    def save_world_spec(self, out_path: str | Path) -> Path:
        """Serialize complete `WorldSpec` to canonical UTF-8 JSON."""
        world = self.build_world_spec()
        path = Path(out_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(world.model_dump_json(indent=2) + "\n", encoding="utf-8", newline="\n")
        return path

    @classmethod
    def load_world_spec(cls, in_path: str | Path) -> WorldSpec:
        """Deserialize and strictly re-validate a saved `WorldSpec` JSON file."""
        raw = json.loads(Path(in_path).read_text(encoding="utf-8"))
        return WorldSpec.model_validate(raw)

    @classmethod
    def from_world_spec(
        cls,
        world: WorldSpec,
        blind_guard: Optional[BlindSplitGuard] = None,
    ) -> "PlanetaryWorldBuilder":
        """Rehydrate a mutable `PlanetaryWorldBuilder` from a serialized `WorldSpec`."""
        builder = cls(
            spec=world.site,
            blind_guard=blind_guard,
            default_geologic_unit=world.default_geologic_unit,
        )
        builder.dtm_path = world.dtm_path
        builder.ortho_path = world.ortho_path
        builder.micro_roughness_rms_m = world.micro_roughness_rms_m
        builder._boulders = list(world.boulder_catalog.boulders)
        builder._patches = list(world.terramechanics_patches)
        builder.photometry = world.photometry
        builder.metadata = dict(world.metadata)
        return builder

    # --- Clean adapter interfaces consumed by physics & rendering backends (chrono_scm.py & mitsuba_hapke.py) ---

    def to_chrono_scm_dict(
        self,
        rover_type: Literal["perseverance_calibrated", "curiosity", "viper"] = "perseverance_calibrated",
    ) -> dict[str, Any]:
        """Produce plain dict + live `soil_field` adapter for `astrocompile.sim.chrono_scm`."""
        world = self.build_world_spec()
        return {
            "site_id": world.site.site_id,
            "body": world.site.body,
            "gravity_mps2": world.site.gravity_mps2,
            "size_xy_m": world.site.size_xy_m,
            "dtm_path": world.dtm_path,
            "dtm_resolution_m": world.site.dtm_resolution_m,
            "rover_type": rover_type,
            "boulders": [b.model_dump() for b in world.boulder_catalog.boulders],
            "terramechanics_patches": [p.model_dump() for p in world.terramechanics_patches],
            "default_geologic_unit": world.default_geologic_unit,
            "soil_field": self.build_soil_field(),
        }

    def to_mitsuba_hapke_dict(
        self,
        camera_mode: Literal["orbital_hirise", "navcam_cahvor"] = "orbital_hirise",
    ) -> dict[str, Any]:
        """Produce plain dict adapter for `astrocompile.sim.mitsuba_hapke`."""
        world = self.build_world_spec()
        assert world.photometry is not None
        return {
            "site_id": world.site.site_id,
            "camera_mode": camera_mode,
            "size_xy_m": world.site.size_xy_m,
            "dtm_path": world.dtm_path,
            "ortho_path": world.ortho_path,
            "ortho_resolution_m": world.site.ortho_resolution_m,
            "photometry": world.photometry.model_dump(),
            "boulders": [b.model_dump() for b in world.boulder_catalog.boulders],
            "terramechanics_patches": [p.model_dump() for p in world.terramechanics_patches],
        }
