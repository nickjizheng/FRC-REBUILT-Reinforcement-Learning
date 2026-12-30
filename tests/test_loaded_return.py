import math
import numpy as np
import pytest

from tools.validate_loaded_return import layout, folding_ready, TARGETS, X
from tools.validate_robot_drive_intake import carpet_layout


def test_pickup_fixture_keeps_return_lane_clear_and_uses_legal_spacing():
    for n in (0, 1, 3, 8, 12, 24, 40, 64):
        sites = carpet_layout(layout(n, 0))
        assert len(sites) == 72 and (sites[:8, 0] < 0).all()
        assert sum(sites[:,0] > 0) == n
        assert np.min(np.linalg.norm(sites[:,:2] - [X, -2.05], axis=1)) > .85
    with pytest.raises(ValueError):
        layout(65, 0)


def test_fold_must_be_real_and_roller_clearance_verified():
    joints = dict(TARGETS, hood_pitch=0.)
    assert folding_ready("COMPACT", joints)
    assert not folding_ready("FEEDER_STAGING", joints)
    assert not folding_ready("COMPACT", dict(joints, vertical_lower=0.))
    assert not folding_ready("COMPACT", dict(joints, intake_fold=math.nan))


def test_staging_runs_bed_alone_without_sending_fuel_up():
    from tools.validate_loaded_return import floor_commands
    from frc_rebuilt.rollers import ROLLERS
    cmd = floor_commands(.45)
    assert set(cmd) == {r.joint for r in ROLLERS if r.group == "bed"}
    assert all(v < 0 for v in cmd.values())
    with pytest.raises(ValueError):
        floor_commands(-.3)
    with pytest.raises(ValueError):
        floor_commands(2.)


def test_heavy_load_fixture_stays_on_neutral_carpet_and_clear_of_start():
    from tools.validate_loaded_return import bump_layout, BUMP_X
    for n in (24, 60, 88):
        xy = carpet_layout(bump_layout(n, 0))
        assert len(xy) == 96
        assert sum(xy[:, 0] > 0) == n
        assert np.max(np.abs(xy[:, 1])) < 2.8
        assert np.min(np.linalg.norm(xy[:, :2] - [BUMP_X, -2.05], axis=1)) > .85
    with pytest.raises(ValueError):
        bump_layout(89, 0)
