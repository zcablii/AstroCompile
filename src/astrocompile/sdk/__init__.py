"""AstroCompile domain SDK: shadow boulder inversion, TAR FFT ripple masking, terramechanics, and world builder."""

from astrocompile.sdk.shadow_inversion import (
    ShadowInversionResult,
    TarSegmentationResult,
    compute_local_slope_deg,
    detect_boulders_from_hirise_ortho,
    generate_subresolution_clasts,
    invert_boulder_height_from_shadow,
    sample_dtm_bilinear,
    segment_tar_megaripples_fft,
    shadow_azimuth_deg,
    shadow_direction_xy,
)
from astrocompile.sdk.terramechanics import (
    SpatialSoilField,
    apply_unit_manifold_adjustment,
    build_patches_from_crism_and_tar,
    build_spatial_soil_lookup,
    clip_params_to_unit_bounds,
    get_unit_nominal_params,
    map_crism_mineral_to_terramechanics,
    point_in_polygon,
)
from astrocompile.sdk.world_builder import PlanetaryWorldBuilder

__all__ = [
    "PlanetaryWorldBuilder",
    "ShadowInversionResult",
    "SpatialSoilField",
    "TarSegmentationResult",
    "apply_unit_manifold_adjustment",
    "build_patches_from_crism_and_tar",
    "build_spatial_soil_lookup",
    "clip_params_to_unit_bounds",
    "compute_local_slope_deg",
    "detect_boulders_from_hirise_ortho",
    "generate_subresolution_clasts",
    "get_unit_nominal_params",
    "invert_boulder_height_from_shadow",
    "map_crism_mineral_to_terramechanics",
    "point_in_polygon",
    "sample_dtm_bilinear",
    "segment_tar_megaripples_fft",
    "shadow_azimuth_deg",
    "shadow_direction_xy",
]
