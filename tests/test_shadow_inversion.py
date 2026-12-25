"""Analytical and synthetic-imagery unit tests for slope-corrected shadow boulder inversion."""

from __future__ import annotations

import math

import numpy as np
import pytest

from astrocompile.sdk.shadow_inversion import (
    detect_boulders_from_hirise_ortho,
    generate_subresolution_clasts,
    invert_boulder_height_from_shadow,
    sample_dtm_bilinear,
    shadow_azimuth_deg,
    shadow_direction_xy,
)


def _make_tilted_dtm(
    size_m: int,
    res_m: float,
    slope_x: float,
    slope_y: float,
    z0: float = 100.0,
) -> np.ndarray:
    """Create a North-up DTM grid z(x, y) = z0 + slope_x * x + slope_y * y."""
    n = int(round(size_m / res_m))
    cols = np.arange(n, dtype=np.float64)
    rows = np.arange(n, dtype=np.float64)
    xs = (cols + 0.5) * res_m
    ys = (n - (rows + 0.5)) * res_m
    xx, yy = np.meshgrid(xs, ys)
    return z0 + slope_x * xx + slope_y * yy


def test_exact_flat_plane_shadow_height_and_burial_inversion() -> None:
    dtm = _make_tilted_dtm(size_m=100, res_m=1.0, slope_x=0.0, slope_y=0.0, z0=50.0)
    sun_az = 270.0  # Sun in West -> shadow cast due East (+X)
    sun_el = 30.0
    true_h_exposed = 2.0
    expected_shadow_len = true_h_exposed / math.tan(math.radians(sun_el))

    res = invert_boulder_height_from_shadow(
        x_m=40.0,
        y_m=50.0,
        shadow_len_m=expected_shadow_len,
        sun_az_deg=sun_az,
        sun_el_deg=sun_el,
        dtm=dtm,
        dtm_pixel_size_m=1.0,
        burial_ratio=0.25,
    )
    assert res.shadow_az_deg == pytest.approx(90.0)
    assert res.dz_slope_m == pytest.approx(0.0, abs=1e-9)
    assert res.h_exposed_m == pytest.approx(true_h_exposed, abs=1e-6)
    assert res.h_total_m == pytest.approx(true_h_exposed / 0.75, abs=1e-6)
    assert res.local_slope_deg == pytest.approx(0.0, abs=1e-6)


def test_analytical_uphill_and_downhill_tilted_plane_shadow_inversion() -> None:
    """Verify exact recovery on both uphill and downhill slopes along arbitrary sun azimuths.

    On a plane with slope `m = dz/ds` along the shadow direction:
        Ray height at distance L: z_base + h_true - L * tan(alpha)
        Ground height at distance L: z_base + m * L
        Shadow tip where ray hits ground: L_obs = h_true / (tan(alpha) + m)
        Therefore uphill (m > 0) produces a SHORTER shadow than flat ground, and
        downhill (m < 0, |m| < tan(alpha)) produces a LONGER shadow than flat ground.
    """
    sun_az = 215.0  # Shadow falls toward az = 35 deg (NE)
    sun_el = 35.0
    tan_el = math.tan(math.radians(sun_el))
    ux, uy = shadow_direction_xy(sun_az)
    true_h_exposed = 1.80
    burial_ratio = 0.20

    # Case 1: UPHILL shadow (terrain rises at +15 deg along shadow vector)
    m_up = math.tan(math.radians(15.0))
    dtm_up = _make_tilted_dtm(size_m=120, res_m=1.0, slope_x=m_up * ux, slope_y=m_up * uy)
    L_up = true_h_exposed / (tan_el + m_up)
    flat_naive_up = L_up * tan_el
    assert flat_naive_up < true_h_exposed  # Flat formula underestimates uphill boulder height!

    res_up = invert_boulder_height_from_shadow(
        x_m=50.0,
        y_m=50.0,
        shadow_len_m=L_up,
        sun_az_deg=sun_az,
        sun_el_deg=sun_el,
        dtm=dtm_up,
        dtm_pixel_size_m=1.0,
        burial_ratio=burial_ratio,
    )
    assert res_up.dz_slope_m > 0.0
    assert res_up.h_exposed_m == pytest.approx(true_h_exposed, abs=1e-5)
    assert res_up.h_total_m == pytest.approx(true_h_exposed / (1.0 - burial_ratio), abs=1e-5)
    assert res_up.local_slope_deg == pytest.approx(15.0, abs=1e-4)

    # Case 2: DOWNHILL shadow (terrain drops at -15 deg along shadow vector)
    m_down = -math.tan(math.radians(15.0))
    dtm_down = _make_tilted_dtm(size_m=120, res_m=1.0, slope_x=m_down * ux, slope_y=m_down * uy)
    L_down = true_h_exposed / (tan_el + m_down)
    flat_naive_down = L_down * tan_el
    assert flat_naive_down > true_h_exposed  # Flat formula overestimates downhill boulder height!

    res_down = invert_boulder_height_from_shadow(
        x_m=50.0,
        y_m=50.0,
        shadow_len_m=L_down,
        sun_az_deg=sun_az,
        sun_el_deg=sun_el,
        dtm=dtm_down,
        dtm_pixel_size_m=1.0,
        burial_ratio=burial_ratio,
    )
    assert res_down.dz_slope_m < 0.0
    assert res_down.h_exposed_m == pytest.approx(true_h_exposed, abs=1e-5)
    assert res_down.h_total_m == pytest.approx(true_h_exposed / (1.0 - burial_ratio), abs=1e-5)
    assert res_down.local_slope_deg == pytest.approx(15.0, abs=1e-4)


def test_detect_boulders_from_synthetic_hirise_ortho_and_reject_craters() -> None:
    """Synthesize a 100m x 100m 0.25m/px HiRISE ortho with 3 boulders + 1 inverted-polarity crater."""
    ortho_res = 0.25
    n = 400  # 100m x 100m
    sun_az = 270.0  # Sun from West -> shadows extend East (+col)
    sun_el = 30.0
    rng = np.random.default_rng(7)
    ortho = 0.50 + rng.normal(0.0, 0.015, size=(n, n))
    dtm = _make_tilted_dtm(size_m=100, res_m=1.0, slope_x=0.0, slope_y=0.0, z0=0.0)

    # Plant 3 true boulders: bright face on West (left), dark shadow on East (right)
    planted = [
        (100, 120, 6, 12),  # row, col, width_px (1.5m), shadow_len_px (3.0m)
        (220, 200, 8, 16),  # width 2.0m, shadow 4.0m
        (310, 280, 5, 10),  # width 1.25m, shadow 2.5m
    ]
    for r0, c0, w_px, sh_px in planted:
        ortho[r0 - w_px // 2 : r0 + w_px // 2, c0 - 3 : c0] = 0.78  # bright sunward face
        ortho[r0 - w_px // 2 : r0 + w_px // 2, c0 : c0 + sh_px] = 0.12  # dark anti-sunward shadow

    # Plant 1 micro-crater: dark sunward inner wall (West), bright anti-sunward wall (East)
    cr_r, cr_c, cr_w, cr_sh = 160, 300, 8, 10
    ortho[cr_r - cr_w // 2 : cr_r + cr_w // 2, cr_c : cr_c + cr_sh] = 0.14  # dark inner shadow
    ortho[cr_r - cr_w // 2 : cr_r + cr_w // 2, cr_c + cr_sh : cr_c + cr_sh + 5] = 0.82  # bright far rim

    catalog = detect_boulders_from_hirise_ortho(
        ortho=ortho,
        sun_az_deg=sun_az,
        sun_el_deg=sun_el,
        site_id="synth_jezero",
        ortho_res_m=ortho_res,
        dtm=dtm,
        dtm_res_m=1.0,
        reject_craters=True,
    )

    # Exactly 3 boulders detected, micro-crater rejected
    assert len(catalog.boulders) == 3
    assert catalog.cfa_percent > 0.0
    # Verify largest boulder (shadow 4.0m -> exposed ~2.31m -> total ~3.08m) is recovered within 15%
    max_h_exposed = max(b.exposed_height_m for b in catalog.boulders)
    expected_max_h = 4.0 * math.tan(math.radians(sun_el))
    assert max_h_exposed == pytest.approx(expected_max_h, rel=0.15)


def test_generate_subresolution_clasts_deterministic_and_contained() -> None:
    poly = [(10.0, 10.0), (40.0, 10.0), (40.0, 40.0), (10.0, 40.0)]
    dtm = _make_tilted_dtm(size_m=60, res_m=1.0, slope_x=0.1, slope_y=0.0, z0=10.0)

    c1 = generate_subresolution_clasts("tile_sfd", poly, cfa_percent=8.0, dtm=dtm, seed=123, max_clasts=200)
    c2 = generate_subresolution_clasts("tile_sfd", poly, cfa_percent=8.0, dtm=dtm, seed=123, max_clasts=200)
    assert len(c1) > 20
    assert [b.model_dump() for b in c1] == [b.model_dump() for b in c2]
    for b in c1:
        assert 10.0 <= b.x_m <= 40.0
        assert 10.0 <= b.y_m <= 40.0
        assert b.source == "procedural_subres"
        assert b.z_base_m == pytest.approx(sample_dtm_bilinear(dtm, b.x_m, b.y_m), abs=1e-3)
