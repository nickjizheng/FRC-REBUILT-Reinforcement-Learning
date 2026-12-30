"""Observation-only collection labels, before the policy action masks."""

import numpy as np
import pytest

from frc_rebuilt.rl.spatial_targets import collection_targets
from frc_rebuilt.rl.surround_policy import pack_surround


def scene(count=1):
    features = np.zeros((count, 5, 160, 160), np.float32)
    features[:, 4] = 1
    pose = np.zeros((count, 30), np.float32)
    pose[:, 3] = 1
    return features, pose


def ball(frame, row, col):
    frame[:, row:row + 3, col:col + 3] = np.array([.93, .81, .20, .14, 1])[:, None, None]


def test_unknown_chassis_and_spurious_yellow_are_not_fuel():
    features, pose = scene(2)
    features[0] = 0
    f = features[1]
    ball(f, 78, 78)  # on chassis
    ball(f, 16, 16)
    f[3, 16:19, 16:19] = 0  # yellow tape
    ball(f, 32, 32)
    f[3, 32:35, 32:35] = .52  # above the intake
    f[:, 50, 50] = [1, .9, .1, .12, 1]  # single noisy sample
    ball(f, 56, 56)
    f[:3, 56:59, 56:59] = .7  # gray bump
    density, known, drive, confidence = collection_targets(pack_surround(features), pose)
    assert density.shape == known.shape == (2, 1, 40, 40)
    assert drive.shape == (2, 3) and confidence.shape == (2,)
    assert all(x.dtype == np.float32 for x in (density, known, drive, confidence))
    assert not known[0].any() and not known[1, 0, 19, 19]
    assert known[1, 0, 10, 10] == 1
    assert not density.any() and not drive.any() and not confidence.any()


def test_moving_rich_patch_reverses_steering_without_moving_robot():
    features, pose = scene(2)
    for row in (44, 48):
        for col in (48, 52):
            ball(features[0], row, col)
    ball(features[0], 48, 104)
    features[1] = features[0, :, :, ::-1]
    packed = pack_surround(features)
    before = packed.copy()
    density, known, drive, confidence = collection_targets(packed, pose)
    np.testing.assert_array_equal(packed, before)
    assert density[0, 0, 11, 12] > 0 and known[0, 0, 11, 12] > 0
    np.testing.assert_array_equal(density[1], density[0, :, :, ::-1])
    assert (confidence > 0).all() and (confidence <= 1).all()
    assert (drive[0] > 0).all() and (np.abs(drive) <= 1).all()
    np.testing.assert_allclose(drive[1], drive[0] * [1, -1, -1], atol=1e-5)


def test_commands_are_field_relative_and_yaw_does_not_rotate_twice():
    features, pose = scene(2)
    for f in features:
        ball(f, 44, 48)
    pose[1, 2:4] = [1, 0]  # robot faces field +Y
    _, _, drive, confidence = collection_targets(pack_surround(features), pose)
    assert (confidence > 0).all()
    x, y, omega = drive[0]
    assert x > 0 and y > 0 and omega > 0
    np.testing.assert_allclose(drive[1], [-y, x, omega], atol=1e-6)


def test_wall_blocks_direct_approach_but_preserves_density_supervision():
    features, pose = scene(2)
    for f in features:
        for row in (32, 36, 40):
            ball(f, row, 56)
        f[3, 58:61, 56:80] = .75  # wall between robot and rich patch
    ball(features[1], 42, 110)
    density, _, drive, confidence = collection_targets(pack_surround(features), pose)
    assert density[:, 0, 8, 14].all()
    assert confidence[0] == 0 and confidence[1] > 0
    assert drive[1, 1] < 0 and drive[1, 2] < 0


def test_favor_accessible_close_fuel_for_equal_patches():
    features, pose = scene()
    ball(features[0], 56, 56)
    ball(features[0], 28, 128)
    _, _, drive, confidence = collection_targets(pack_surround(features), pose)
    assert confidence[0] > 0 and drive[0, 1] > 0


def test_one_ball_across_four_tile_edges_cannot_outweigh_two_opposite_balls():
    features, pose = scene()
    ball(features[0], 44, 48)
    ball(features[0], 48, 48)
    ball(features[0], 46, 110)
    density, _, drive, confidence = collection_targets(pack_surround(features), pose)
    assert 0 <= density.min() <= density.max() <= 1
    assert confidence[0] > 0 and drive[0, 1] > 0


def test_abstain_instead_of_raster_order_bias_on_symmetric_split():
    features, pose = scene()
    ball(features[0], 48, 48)
    ball(features[0], 48, 109)
    density, _, drive, confidence = collection_targets(pack_surround(features), pose)
    assert density.any() and confidence[0] == 0 and not drive.any()


def test_reject_unpacked_and_mismatched_inputs():
    features, pose = scene(2)
    with pytest.raises(ValueError):
        collection_targets(features, pose)
    with pytest.raises(ValueError):
        collection_targets(pack_surround(features), pose[:1])
    pose[1, 3] = np.nan
    with pytest.raises(ValueError):
        collection_targets(pack_surround(features), pose)
