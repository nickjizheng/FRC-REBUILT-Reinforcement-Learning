"""Pair interactions using measured poses in field axes, without Isaac."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from frc_rebuilt.rl.team_spacing import Spacing


def scene(xy, vel, motion, phases=None):
    n = len(xy)
    phases = phases or ["collect"]*n
    traffic = NS(xy=np.array(xy, float), velocity=np.array(vel, float))
    drivers = [NS(phase=p, events=[]) for p in phases]
    slots = [NS(dumping=False, controller=NS(_feed=False)) for _ in xy]
    cmd = np.tile(np.array([0., 0., .2, 1., 1., -1., -1.], np.float32), (n, 1))
    cmd[:, :2] = motion
    prior = np.zeros(n, bool)
    guard = Spacing(n)

    def step(tick=0):
        sent = cmd.copy()
        saved = prior.copy()
        mask = guard.apply(slots, drivers, traffic, sent, tick, prior)
        assert mask.dtype == np.bool_ and mask.shape == (n,)
        np.testing.assert_array_equal(saved, prior)
        np.testing.assert_array_equal(cmd[:, 2:], sent[:, 2:])
        np.testing.assert_array_equal(cmd[~mask], sent[~mask])
        assert not (prior & mask).any() and np.max(abs(sent)) <= 1.
        return mask, sent

    return step, guard, traffic, slots, drivers, cmd, prior


def test_winning_convoy_keeps_moving():
    step, *_ = scene([(-1.5, -3.4), (-1.5, -4.6)], [(0., -1.1)]*2,
                     [(0., -.6)]*2, ["return"]*2)
    assert not step()[0].any()


def test_slowing_front_robot_only_reduces_follower_in_same_lane():
    # Match 55. The first returner has been blocked at the neutral mouth.
    step, *_ = scene([(1.5, .15), (1.4, -1.55)], [(0., -1.6), (0., -.15)],
                     [(0., -.7), (0., -.6)], ["return"]*2)
    mask, cmd = step()
    assert mask.tolist() == [True, False]
    assert cmd[0, 0] == 0 and -.7 < cmd[0, 1] <= 0


def test_two_returns_merge_near_neutral_side_without_blocking_leader():
    # Match 32 around 47.5s. Both loaded, first chassis farther from home.
    step, *_ = scene([(-1.5, .3), (-.4, -1.5)], [(-.2, -1.4), (-.6, -1.2)],
                     [(0., -.9), (-.8, -.2)], ["return"]*2)
    mask, cmd = step()
    assert mask.tolist() == [True, False]
    assert cmd[0, 1] > -.9


def test_clear_crossing_and_retreat_do_not_trigger():
    step, *_ = scene([(-1., .1), (1., -1.4)], [(1., 0.), (-1., 0.)],
                     [(.7, 0.), (-.7, 0.)])
    assert not step()[0].any()
    step, *_ = scene([(-.5, .1), (.5, .1)], [(0., 0.), (0., 0.)],
                     [(-.6, 0.), (.6, 0.)])
    assert not step()[0].any()


def test_head_on_deflection_is_stable_and_releases_when_clear():
    step, guard, traffic, *_ = scene([(-1., 0.), (1., 0.)], [(1., 0.), (-1., 0.)],
                                     [(.6, 0.), (-.6, 0.)])
    mask, cmd = step()
    assert mask.any() and abs(cmd[0, 1]-cmd[1, 1]) > .35
    for t in range(1, 5):
        traffic.xy[1, 1] = .02*(-1)**t
        _, out = step(t)
        assert (cmd[0, 1]-cmd[1, 1])*(out[0, 1]-out[1, 1]) > 0
    traffic.xy[1] = 3., 0.
    assert not step(5)[0].any()
    stats = guard.report()
    assert all(k.startswith("spacing_") for k in stats)
    assert stats["spacing_events"] == 1 and stats["spacing_robot_s"] > 0


@pytest.mark.parametrize("x", [1.5, -1.5, 3.35, -3.35])
def test_no_lateral_move_in_bump_or_trench_and_no_permanent_override(x):
    step, guard, *_ = scene([(x, -2.85), (x, -4.45)], [(0., -1.), (0., 1.)],
                            [(0., -.65), (0., .65)], ["return", "exit"])
    active = []
    for t in range(25):
        mask, cmd = step(t)
        assert not cmd[:, 0].any()
        active.append(mask.any())
    assert active[0] and not all(active)
    assert guard.report()["spacing_timeouts"]


@pytest.mark.parametrize("mode", ["prior", "feed", "dumping", "request", "shoot", "ferry"])
def test_protected_driver_unmodified_even_when_approaching(mode):
    step, _, _, slots, drivers, cmd, prior = scene([(-1., 0.), (1., 0.)],
                                                  [(1., 0.), (-1., 0.)],
                                                  [(.6, 0.), (-.6, 0.)])
    prior[0] = mode == "prior"
    slots[0].controller._feed = mode == "feed"
    slots[0].dumping = mode == "dumping"
    if mode == "request":
        cmd[0, 5] = 1.
    if mode in ("shoot", "ferry"):
        drivers[0].phase = mode
    assert step()[0].tolist() == [False, True]


def test_stationary_shooter_and_third_robot_close_one_side():
    step, *_ = scene([(-1., 0.), (.8, 0.), (-1., -1.5)],
                     [(1.2, 0.), (0., 0.), (0., 0.)], [(.6, 0.), (0., 0.), (0., 0.)],
                     ["collect", "shoot", "ferry"])
    mask, cmd = step()
    assert mask.tolist() == [True, False, False] and cmd[0, 1] > .25


def test_head_on_pair_keeps_existing_passing_side():
    step, *_ = scene([(-1., 0.), (1., 0.)], [(1., .15), (-1., -.15)],
                     [(.6, .15), (-.6, -.15)])
    mask, cmd = step()
    assert mask.all()
    assert cmd[0, 1] > 0 and cmd[1, 1] < 0


def test_returner_clearing_a_merge_keeps_its_drive():
    # A small reverse command from the leader on a loaded BUMP can be a
    # retry. Let it finish while reducing the following robot's command.
    step, *_ = scene([(-1.5, -3.), (-1.5, -4.3)], [(0., -1.), (0., -.2)],
                     [(0., -.8), (0., .15)], ["return"]*2)
    assert step()[0].tolist() == [True, False]


def test_no_steering_through_home_tower_or_wall():
    for x, y in [(0., -6.2), (0., -5.7), (2., -7.2)]:
        step, *_ = scene([(x, y), (x-1.6, y)], [(-1.2, 0.), (0., 0.)],
                         [(-.7, 0.), (0., 0.)], ["home", "shoot"])
        mask, cmd = step()
        assert mask.tolist() == [True, False]
        if y == -5.7:
            assert cmd[0, 1] == 0
        else:
            assert cmd[0, 1] >= 0


def test_stopped_pair_in_lane_released_for_recovery():
    step, *_ = scene([(1.5, -3.4), (1.5, -4.46)], [(0., 0.)]*2,
                     [(0., -.7), (0., 0.)], ["return", "shoot"])
    assert sum(step(t)[0].any() for t in range(10)) <= 5
