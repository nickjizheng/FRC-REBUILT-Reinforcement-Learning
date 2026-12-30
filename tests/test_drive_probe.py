"""Offline checks for the isolated, never-scored traction fixtures."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.rl import drive_probe as probe
from frc_rebuilt.rl.spec import decode_policy_actions


def test_probe_matrix_signed_actions_and_mirrors():
    cases = probe.fixtures()
    assert len({c.name for c in cases}) == len(cases)
    free = [c for c in cases if c.surface == "carpet" and c.load == 0]
    for heading in (0, 90):
        assert {c.drive for c in free if c.heading == heading} >= {
            tuple(axis * sign * .3) for axis in np.eye(3) for sign in (-1, 1)}
    for c in cases:
        acts = probe.actions(c, 0)
        requests = decode_policy_actions(acts)
        assert np.allclose(requests.driver[0], c.drive)
        assert np.allclose(requests.driver[1], np.array(c.drive)*[-1, 1, -1])
        assert not any(requests.intake_on | requests.shoot_blue | requests.ferry)
        p, q = c.pose(0), c.pose(1)
        assert p[0] == -q[0] and p[1] == q[1]
        assert np.isclose(p[2] + q[2], np.pi)
        if c.surface == "trench":
            assert not requests.storage_extended.any() and c.load <= 8
        elif c.surface == "bump":
            assert requests.storage_extended.all()
    assert {(c.load, np.sign(c.drive[1])) for c in cases if c.surface == "bump"} == {
        (l, s) for l in (0, 8, 24) for s in (-1, 1)}


def test_wheel_geometry_sign_and_tilt():
    bottom = probe.wheel_bottom
    np.testing.assert_allclose(bottom(0., np.eye(3), np.zeros(4)), 0., atol=1e-7)
    np.testing.assert_allclose(bottom(.025, np.eye(3), np.ones(4)), .025)
    c, s = np.cos(.1), np.sin(.1)
    pitch = np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])
    b = bottom(.05, pitch, np.zeros(4))
    assert b[0] == b[1] < b[2] == b[3]
    assert np.isclose(b[2]-b[0], .55245*s)
    assert np.all(bottom(.05, pitch, np.full(4,np.pi/2)) < b)


def test_drive_response_tracks_signed_wrap_and_no_motion():
    assert np.isclose(probe.response([0,0,1], [[0,0,3.12],[0,0,-3.12]]),
                      2*np.pi-6.24)
    rows = [[0., 1., 0.], [0., .65, 0.]]
    assert np.isclose(probe.response([0,-.4,0],rows),.35)
    assert np.isclose(probe.response([0,.4,0],rows),-.35)
    assert probe.response([-.4,0,0],rows) == 0.


def test_stop_and_deadline_before_touching_sim(tmp_path):
    args=SimpleNamespace(out=tmp_path,probe_out=tmp_path/"probe",end_epoch=1.)
    with pytest.raises(InterruptedError):
        probe.run(args, None)
    (tmp_path/"STOP").touch()
    args.end_epoch=0
    with pytest.raises(InterruptedError):
        probe.run(args, None)
    assert not (args.probe_out/"summary.json").exists()


def test_health_check_rejects_partial_steps():
    obs = {"proprio": np.zeros((2,30))}
    probe.check_step(obs, [0,0], [False,False], {"unhealthy":[]})
    for bad_reward, done, reset in ((1.,True,[]), (np.nan,False,[]), (1.,False,[0])):
        with pytest.raises(RuntimeError):
            probe.check_step(obs, [0,bad_reward],[False,done], {"unhealthy":reset})


def test_fixture_reports_are_write_once(tmp_path):
    f = Path(tmp_path)/"case.json"
    probe.save(f, {"observed":1})
    with pytest.raises(FileExistsError):
        probe.save(f, {"observed":2})
    assert '"observed": 1' in f.read_text()


def test_all_starts_physically_register_their_preloads():
    """Check the actual controller's occupancy sensor without Isaac."""
    from frc_rebuilt.competition_robot import CompetitionRobotController
    from frc_rebuilt.rl.cycle_v2 import CycleV2State
    from frc_rebuilt.rl.custody import CustodyState

    class Robot:
        def set_world_pose(self, xyz, q):
            self.pose = xyz,q

        def get_world_pose(self):
            return self.pose

        def set_velocities_zero(self):
            pass

    class Fuel:
        count = 504

        def __init__(self):
            self.pos = np.zeros((self.count,3),np.float32)

        def set_world_poses(self,positions,indices,orientations=None):
            self.pos[indices]=positions

        def get_world_poses(self):
            return self.pos, None

        def set_linear_velocities(self,values,indices):
            pass

        set_angular_velocities = set_linear_velocities

    field = np.array([(.16*(i%28-14),.16*(i//28-9),.076) for i in range(504)],np.float32)
    env=SimpleNamespace(_reset_slot=lambda s:None,_fuel_home=field,_fuel_home_quat=np.zeros((504,4)))
    robot=CompetitionRobotController()
    robot.articulation=Robot()
    robot._apply_mechanism_visuals=lambda: None
    robot.drive_swerve=lambda *a:None
    for case in probe.fixtures():
        for i in range(2):
            slot=SimpleNamespace(index=i, controller=robot,articulation=robot.articulation,
                                 fuel=Fuel(),custody=CustodyState(),cycle_v2=CycleV2State())
            ids=probe._stage(env,slot,case)
            assert len(ids)==len(robot.magazine)==case.load
            assert robot.balls_collected==0
            assert len(set(ids))==len(ids)
            if ids:
                xyz=slot.fuel.pos[ids]
                d=np.linalg.norm(xyz[:,None]-xyz[None,:],axis=-1)
                assert np.min(d+np.eye(len(ids)))>.15
