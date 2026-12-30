"""Mechanical envelope, suspension preload and sensor geometry checks."""

from collections import Counter

import numpy as np
import pytest

from frc_rebuilt import net_suspension as net
from frc_rebuilt.competition_robot import CAMERA_BASELINE_NAMES, CAMERA_SURROUND_NAMES


def test_every_deployed_net_tile_has_one_mount():
    counts = Counter(net.panel_for_tile(i) for i in range(38))
    assert counts[None] == 12
    assert all(counts[s] == 4 for s in net.SUPPORTS[:6])
    assert all(counts[s] == 1 for s in net.SUPPORTS[6:])
    assert len({s.name for s in net.SUPPORTS}) == 8
    with pytest.raises(ValueError):
        net.panel_for_tile(38)


def test_weight_balances_the_spring_with_travel_available_in_both_directions():
    for s in net.SUPPORTS:
        assert s.travel[0] < -s.drop <= 0 < s.travel[1]
        if s.axis == "Z":
            assert s.mass * 9.81 == pytest.approx(s.stiffness * s.drop)
            assert 0.01 < s.drop < 0.025
    z, y = net.deflections([-s.drop for s in net.SUPPORTS])
    np.testing.assert_allclose(z, np.zeros((2, 3)), atol=1e-7)
    np.testing.assert_allclose(y, [0.0, 0.0])
    z, y = net.deflections([s.travel[1] for s in net.SUPPORTS[:6]] + [-0.016, 0.016])
    assert np.all((z > 0.025) & (z < 0.036))
    np.testing.assert_allclose(y, [-0.016, 0.016])


def test_default_actor_names_exclude_the_fourth_rgbd_sensor():
    assert CAMERA_SURROUND_NAMES == (*CAMERA_BASELINE_NAMES, "right")
    assert len(CAMERA_BASELINE_NAMES) == 3
