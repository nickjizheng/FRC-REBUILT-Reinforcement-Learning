"""BUMP queue protection, including two recorded Plus peer aborts."""
import json
from types import SimpleNamespace as NS

import numpy as np
import pytest

from frc_rebuilt.competition_robot import CompetitionRobotController, DRIVER_CONTROL_DT_S
from frc_rebuilt.rl.approach_space import ApproachSpace
from frc_rebuilt.rl.return_unstick import ReturnUnstick, _free


def scene(side=1):
    p = np.zeros((3, 22), np.float32)
    p[:, :2] = np.array([(1.48*side, -2.80), (1.52*side, .90), (-2.*side, .4)])/8
    p[0, 2:4] = .8, .6*side
    p[:, 8] = np.array([49, 32, 10])/8
    cmd = np.tile(np.array([0., -.74, .21, -1., 1., -1., -1.]), (3, 1))
    p[1, 5] = -.4
    drivers = [NS(starts=0, phase="return", events=[], path=[]) for _ in p]
    slots = [NS(dumping=False, controller=NS(_feed=False, state_machine=NS(),
                chassis_pose=lambda: (None, (1., 0., 0., 0.)))) for _ in p]
    blocked = np.zeros(3, bool)
    space, retry = ApproachSpace(3), ReturnUnstick(3)
    drivers[0].path = [[t, "return", *p[0, :2]*8, 49, 0, 0, *cmd[0]] for t in range(40)]

    def step(tick=40):
        action = cmd.copy()
        mask = space.apply(slots, drivers, p, action, tick, blocked, retry)
        assert mask.dtype == bool and not (mask & blocked).any()
        assert not mask[0] and not mask[2]
        np.testing.assert_array_equal(cmd[~mask], action[~mask])
        np.testing.assert_array_equal(cmd[:, 3:], action[:, 3:])
        assert not action[mask, :3].any()
        drivers[0].path.append([tick, drivers[0].phase, *p[0, :2]*8, 49, 0, 0, *cmd[0]])
        return mask[1]

    return step, space, retry, drivers, slots, p, cmd, blocked


@pytest.mark.parametrize("side", [-1, 1])
def test_real_retry_gets_its_own_reverse_and_releases_follower(side):
    step, space, retry, d, slots, p, cmd, blocked = scene(side)
    p[1, 1] = 1.60/8  # Long enough to start the reverse under the unchanged peer guard.
    d[0].path.pop()
    mask = space.apply(slots, d, p, cmd, 39, blocked, retry)
    assert mask.tolist() == [False, True, False]
    mask |= retry.apply(slots, d, p, cmd, 39, blocked | mask)
    assert mask.tolist() == [True, True, False]
    assert cmd[0, 1] > 0 and cmd[1, 1] == 0
    cmd[1, 1] = -.74
    p[1, 5] = 0.
    assert step(40)  # A stopped follower must not immediately accelerate back into the lane.
    p[0, 1] = -3.7/8
    assert not step(41)
    assert space.report()["robot_s"] == .2
    assert json.loads(json.dumps(d[1].events))[-1]["kind"] == "approach_space_end"


@pytest.mark.parametrize("i", [0, 1])
@pytest.mark.parametrize("why", ["blocked", "dump", "feed", "shot", "fire", "stop", "tilt", "phase", "trip"])
def test_rechecks_priority_and_safety_on_both_robots(i, why):
    step, _, _, d, slots, _, cmd, blocked = scene()
    assert step()
    c = slots[i].controller
    if why == "blocked": blocked[i] = True
    if why == "dump": slots[i].dumping = True
    if why == "feed": c._feed = True
    if why == "shot": cmd[i, 5] = 1.
    if why == "fire": c.state_machine.wants_fire = True
    if why == "stop": c.state_machine.emergency_stop = True
    if why == "tilt": c.chassis_pose = lambda: (None, (.9, .4, 0., 0.))
    if why == "phase": d[i].phase = "exit"
    if why == "trip": d[i].starts = 41
    assert not step(41)


@pytest.mark.parametrize("why", ["clear", "empty", "spent", "moving", "stale", "load", "coast",
                                 "opposite", "third", "away", "pickup", "far", "queued", "wall"])
def test_no_intervention_without_a_safe_inbound_conflict(why):
    step, space, retry, d, _, p, cmd, _ = scene()
    if why == "clear": p[1, 1], p[1, 5], cmd[1, 1] = 1.9/8, 0., -.35
    if why == "empty": p[0, 8] = 2/8
    if why == "spent": retry.used.add((0, 0, False))
    if why == "moving": p[0, 5] = -.25
    if why == "stale": d[0].path[-1][0] = 38
    if why == "load": d[0].path[-1][4] -= 1
    if why == "coast": p[1, :2], cmd[1, 0] = (3.11/8, -1.76/8), -.60
    if why == "opposite": p[1, 0] *= -1
    if why == "third": p[2, :2], p[2, 5] = (1.5/8, 2.8/8), -.45
    if why == "away": cmd[1, 1] = .6
    if why == "pickup": d[1].phase = "collect"
    if why == "far": p[0, 1] *= -1
    if why == "queued": p[1, 1] = -1.7/8
    if why == "wall": p[1, 0] = 3.32/8; cmd[1, 0] = -.60
    assert not step() and not space.report()["starts"]


def test_no_indefinite_brake_or_resume_after_gap():
    step, space, *_ = scene()
    assert sum(step(t) for t in range(40, 110)) == 12
    assert space.report()["timeouts"] == 1
    step, *_ = scene()
    assert step() and not step(42) and not step(43)


@pytest.mark.parametrize("why", ["parallel", "outbound", "trench", "gap", "load", "third", "near"])
def test_collector_has_to_keep_requesting_a_merge_during_a_live_retry(why):
    step, _, retry, d, _, p, cmd, _ = scene()
    retry.active[0] = NS(stage="cross", trip=0, start=24, load=49)
    retry.last = 39
    d[1].phase = "collect"
    p[1, :2] = 3.05/8, -.95/8
    cmd[1, 0] = -.45
    assert step(40)
    retry.last = 40
    if why == "parallel": cmd[1, 0] = 0.
    if why == "outbound": cmd[1, 1] = .1
    if why == "trench": retry.active[0].stage = "trench"
    if why == "gap": retry.last = 39
    if why == "load": retry.active[0].load = 50
    if why == "third": p[2, :2] = 3.05/8, .1/8
    if why == "near": p[1, :2] = 1.8/8, -1.5/8
    assert not step(41)


@pytest.mark.parametrize("match", [254, 255])
def test_plus_recorded_peer_abort_has_braking_margin(match):
    """Replay sampled velocities with drive slew, without simulating contact forces."""
    step, space, retry, d, _, p, cmd, _ = scene()
    if match == 254:
        # Plus 254, leader 0 at 99.3 s, two ticks before reverse began.
        p[0, :4] = -1.4487/8, -2.8258/8, .62679, .77919
        for r in d[0].path:
            r[2:4] = -1.389, -2.704
        p[1, :2] = -2.0135/8, 1.7682/8
        p[1, 4:6] = .36077, -.38888
        cmd[1, :2] = .4957, -.7338
        p[2, :2] = 1.4958/8, -5.5368/8
        ticks, vy = 4, .41*2.5
        abort = [(-1.4701, -2.8575, .00968, -.00467), (-1.6084, 1.1257, .12055, -.40804)]
    else:
        # Plus 255, leader 2 (here slot 0) at 35.0 s, merging collector 1.
        retry.last = 39
        retry.active[0] = NS(stage="cross", trip=0, start=17, load=59)
        p[0, :4] = 1.5127/8, -2.1801/8, .99134, -.13129
        p[0, 8] = 59/8
        p[1, :2] = 3.1931/8, -.6731/8
        p[1, 4:6] = .01940, -.24203
        d[1].phase = "collect"
        cmd[1, :2] = -.1115, -.5854
        p[2, :2] = 3.1475/8, 2.7829/8
        ticks, vy = 5, -.68*2.5
        abort = [(1.5667, -2.6589, .00916, -.15484), (3.0591, -1.1942, -.14853, -.28353)]

    assert step()
    assert space.report()["collectors"] == int(match == 255)
    recorded = p.copy()
    recorded[:2, :2] = np.array(abort)[:, :2]/8
    recorded[:2, 4:6] = np.array(abort)[:, 2:]
    assert not _free(0, recorded, 0., vy)
    # Keep the leader's recorded pose at the abort. Give the follower a
    # full tick of latency, then integrate only its real drive command ramp.
    c = CompetitionRobotController.__new__(CompetitionRobotController)
    c._driver_field_velocity = p[1, 4:6]*4
    c._driver_omega = 0.
    c.chassis_yaw = lambda: np.pi/2
    c.drive_swerve = lambda *args: None
    p[1, :2] += c._driver_field_velocity*(.1/8)
    for _ in range(round((ticks-1)*.1/DRIVER_CONTROL_DT_S)):
        c.drive(0., 0., 0.)
        p[1, :2] += c._driver_field_velocity*(DRIVER_CONTROL_DT_S/8)
    p[1, 4:6] = c._driver_field_velocity/4
    p[0] = recorded[0]
    assert _free(0, p, 0., vy)
