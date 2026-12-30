"""CPU checks of hopper net geometry and visual response to nearby FUEL."""

import numpy as np
import pytest

from frc_rebuilt.rope_net import (
    CURVE_COUNTS,
    NET_SAG_M,
    NET_THICKNESS_M,
    PANEL_TOP_M,
    ROPE_DIAMETER_M,
    rope_points,
)
from frc_rebuilt.rules import FUEL_RADIUS_M


def _corners(extension=1.0):
    rear_z = 0.727 - (1 - extension) * 0.208
    front_x = 0.500 - (1 - extension) * 0.145
    return np.array(
        [
            [0.1892, -0.35, rear_z],
            [0.1892, 0.35, rear_z],
            [front_x, -0.35, 0.528],
            [front_x, 0.35, 0.528],
        ],
        dtype=np.float32,
    )


def _normal(anchors):
    n = np.cross(anchors[2] - anchors[0], anchors[1] - anchors[0])
    return n / np.linalg.norm(n)


def _strands(points):
    strands = np.split(points, np.cumsum(CURVE_COUNTS)[:-1])
    return np.stack(strands[:13]), np.stack(strands[13:20]), np.stack(strands[20:])


@pytest.mark.parametrize("extension", [0.0, 0.35, 1.0])
def test_fixed_topology_follows_both_slides_and_matches_tile_profile(extension):
    anchors = _corners(extension)
    points = rope_points(anchors)
    assert points.shape == (sum(CURVE_COUNTS), 3)
    assert points.dtype == np.float32 and points.flags.c_contiguous
    warp, weft, laces = _strands(points)
    np.testing.assert_array_equal(warp[[0, -1, 0, -1], [0, 0, -1, -1]], anchors)
    np.testing.assert_array_equal(weft[[0, 0, -1, -1], [0, -1, 0, -1]], anchors)

    # At every tile corner, the two woven strands straddle the physical skin.
    mid = 0.5 * (warp[::2, ::4].transpose(1, 0, 2) + weft[:, ::8])
    u, v = np.mgrid[0:1:7j, 0:1:7j]
    su, sv = np.sin(np.pi * u), np.sin(np.pi * v)
    sag = NET_SAG_M * (su * sv + 0.42 * (su * (2 * v - 1) ** 4 + sv * (2 * u - 1) ** 4))
    expected = anchors[0] + u[..., None] * (anchors[2] - anchors[0])
    expected += v[..., None] * (anchors[1] - anchors[0])
    expected[..., 2] -= sag
    np.testing.assert_allclose(mid, expected, atol=2e-7)

    edges = warp[[0, -1]]
    np.testing.assert_array_equal(laces[:, ::2], edges[:, ::4])
    if extension == 0:
        np.testing.assert_array_equal(laces, edges[:, ::2])
    elif extension == 1:
        np.testing.assert_allclose(laces[:, 1::2, 2], PANEL_TOP_M)


def test_over_under_weave_alternates_except_at_the_four_shared_knots():
    anchors = _corners()
    warp, weft, _ = _strands(rope_points(anchors))
    difference = warp[:, ::4].transpose(1, 0, 2) - weft[:, ::4]
    separation = (-1.0) ** np.indices((7, 13)).sum(axis=0) * ROPE_DIAMETER_M
    separation[::6, ::12] = 0
    np.testing.assert_allclose(difference, separation[..., None] * _normal(anchors), atol=2e-7)


def test_pressure_is_local_reversible_and_independent_of_ball_order():
    anchors = _corners()
    normal = _normal(anchors)
    rest = rope_points(anchors)
    center = anchors.mean(axis=0) - [0, 0, NET_SAG_M]
    reach = FUEL_RADIUS_M + NET_THICKNESS_M * normal[2] / 2
    underneath = center - (reach - 0.018) * normal
    overhead = center + (reach - 0.018) * normal
    clear = [overhead, [0.34, 0, 0.31], [7, 2, 0.7]]
    np.testing.assert_array_equal(rope_points(anchors, clear), rest)
    loaded = rope_points(anchors, [underneath])
    movement, _, _ = _strands(loaded - rest)
    np.testing.assert_allclose(movement[6, 12], 0.018 * normal, atol=2e-5)
    assert 0 < movement[5, 12] @ normal < 0.018
    np.testing.assert_array_equal(movement[[0, -1]], 0)
    mixed = [underneath, *clear, underneath]
    np.testing.assert_array_equal(rope_points(anchors, mixed), loaded)
    np.testing.assert_array_equal(rope_points(anchors, mixed[::-1]), loaded)
    np.testing.assert_array_equal(rope_points(anchors, np.empty((0, 3))), rest)


def test_deep_contacts_cannot_displace_anchors_or_overstretch_the_net():
    anchors = _corners()
    balls = anchors - _normal(anchors) * 0.025
    unloaded = rope_points(anchors)
    delta = rope_points(anchors, balls) - unloaded
    warp, _, laces = _strands(delta)
    np.testing.assert_array_equal(warp[[0, -1]][:, [0, -1]], 0)
    np.testing.assert_array_equal(laces[:, ::2], warp[[0, -1]][:, ::4])
    assert 0.01 < np.linalg.norm(delta, axis=1).max() <= NET_THICKNESS_M + 1e-7


def test_six_measured_roof_heights_blend_at_seams_and_keep_fixed_rows_still():
    anchors = _corners()
    dz = np.array([[-0.009, 0.005, 0.012], [0.014, -0.011, 0.024]])
    moved = rope_points(anchors, roof_dz=dz) - rope_points(anchors)
    warp, weft, laces = _strands(moved)
    np.testing.assert_array_equal(moved[:, :2], 0)
    np.testing.assert_array_equal(warp[:, :5], 0)
    np.testing.assert_array_equal(warp[:, -5:], 0)
    np.testing.assert_allclose(warp[2::4, 8:17:8, 2].T, dz, atol=1e-7)
    np.testing.assert_allclose(warp[2::4, 12, 2], dz.mean(axis=0), atol=1e-7)
    np.testing.assert_allclose(warp[4, 8, 2], dz[0, :2].mean(), atol=1e-7)
    assert moved[:, 2].min() >= dz.min() - 1e-7
    assert moved[:, 2].max() <= dz.max() + 1e-7
    np.testing.assert_allclose(warp[:, ::4].transpose(1, 0, 2), weft[:, ::4], atol=1e-7)
    np.testing.assert_array_equal(laces[:, ::2], warp[[0, -1]][:, ::4])


@pytest.mark.parametrize("dy", [[-0.022, 0.014], [0.003, -0.010]])
def test_measured_curtain_positions_follow_signed_y_and_taper_into_roof(dy):
    anchors = _corners()
    delta = rope_points(anchors, side_dy=dy) - rope_points(anchors)
    warp, weft, laces = _strands(delta)
    np.testing.assert_array_equal(delta[:, [0, 2]], 0)
    np.testing.assert_array_equal(warp[:, [0, -1]], 0)
    np.testing.assert_array_equal(warp[2:-2], 0)
    np.testing.assert_allclose(laces[:, 6, 1], dy, atol=1e-7)
    np.testing.assert_allclose(laces[:, 1, 1], np.asarray(dy) / 2, atol=1e-7)
    np.testing.assert_allclose(warp[[1, -2], 12, 1], np.asarray(dy) / 2, atol=1e-7)
    np.testing.assert_array_equal(laces[:, ::2], warp[[0, -1]][:, ::4])
    np.testing.assert_allclose(warp[:, ::4].transpose(1, 0, 2), weft[:, ::4], atol=1e-7)


def test_ball_lift_uses_displaced_surface_and_does_not_double_count_joint_travel():
    anchors = _corners()
    dz = np.full((2, 3), 0.025)
    normal = _normal(anchors)
    raised = rope_points(anchors, roof_dz=dz)
    center = anchors.mean(axis=0) - [0, 0, NET_SAG_M - 0.025]
    reach = FUEL_RADIUS_M + NET_THICKNESS_M * normal[2] / 2
    clear = center - (reach + 0.005) * normal
    np.testing.assert_array_equal(rope_points(anchors, [clear], roof_dz=dz), raised)
    pressing = center - (reach - 0.005) * normal
    warp, _, _ = _strands(rope_points(anchors, [pressing], roof_dz=dz) - raised)
    np.testing.assert_allclose(warp[6, 12], 0.005 * normal, atol=2e-5)


@pytest.mark.parametrize(
    "key, invalid",
    [
        ("roof_dz", np.zeros(6)),
        ("roof_dz", np.full((2, 3), np.nan)),
        ("side_dy", np.zeros((1, 2))),
        ("side_dy", [0.0, np.inf]),
    ],
)
def test_rejects_invalid_joint_readings(key, invalid):
    with pytest.raises(ValueError, match=key):
        rope_points(_corners(), **{key: invalid})


def test_rejects_invalid_attachment_or_fuel_shapes():
    for anchors in (np.zeros((4, 3)), np.zeros((3, 4)), np.full((4, 3), np.nan)):
        with pytest.raises(ValueError):
            rope_points(anchors)
    with pytest.raises(ValueError):
        rope_points(_corners(), np.zeros((3, 2)))
