"""Replay regression for the front board getting pushed into the pickup."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from frc_rebuilt.competition_robot import CompetitionRobotController
from frc_rebuilt.rl.team_slide import SlideGuard
from frc_rebuilt.rl.team_tempo import Profile
from frc_rebuilt.rollers import ROLLERS, motor_targets


def setup(side=-1):
    # Main 145 at 23.2 s. Mirror for the opposite upright.
    pose = np.zeros((1, 30))
    pose[0, :7] = (side*.2652, .2600, .6463, side*.7631, side*.2806, .2394, -side*.0096)
    d = NS(phase="collect", events=[])
    c = CompetitionRobotController()
    c.intake_on = True
    c.magazine = list(range(13))
    c.intake_transit = {20: 1}
    c._mechanism_indices = dict(horizontal_retract=0)
    q = np.zeros(1)
    c.articulation = NS(get_joint_positions=lambda: q)
    slot = NS(controller=c, dumping=False)
    guard = SlideGuard(1)
    action = np.array([side*.454, .382, .021, 1., 1., -1., -1.])
    def step(t, override=False):
        cmd = action[None, :].copy()
        mask = guard.apply([slot], [d], pose, cmd, t, [override])
        np.testing.assert_array_equal(cmd[0, 3:], action[3:])
        if not mask[0]:
            np.testing.assert_array_equal(action, cmd[0])
        return bool(mask[0]), cmd[0]
    return guard, d, c, slot, q, pose[0], action, step


def test_opt_in_is_compatible_with_earlier_blocks():
    assert "slide_guard" not in Profile(147, .7).record()
    with pytest.raises(ValueError):
        Profile(155, .7, slide_guard=True)
    with pytest.raises(ValueError):
        Profile(155, .7, slide_guard=1, post_clearance=True)
    assert Profile(155, .7, slide_guard=True, post_clearance=True).record()["slide_guard"]


@pytest.mark.parametrize("side", [-1, 1])
def test_predict_outer_edge_strike_while_moving_almost_straight(side):
    g, d, c, slot, q, p, a, step = setup(side)
    active, cmd = step(232)
    assert active and np.all(cmd[:3] == 0.)
    for t in range(233, 235):
        assert step(t)[0]
    assert not step(235)[0]
    assert g.report()["brakes"] == 1
    assert not c.slide_relief
    assert d.events[0]["kind"] == "slide_brake"


@pytest.mark.parametrize("case", ["lane","clear","slow","receding","turning","coasting","stowed","hold","return",
                                   "dumping","feed","shoot","ferry","stop","fold","intake_off"])
def test_no_steering_into_safe_or_owned_manoeuvres(case):
    g, d, c, slot, q, p, a, step = setup()
    if case == "lane": p[0] = -3.36/8
    if case == "clear": p[1] = .05
    if case == "slow": p[4:6] *= .1
    if case == "receding": a[1] = -.1
    if case == "turning": a[2] = -.7
    if case == "coasting": a[:2] = .05
    if case == "stowed": c.intake_extension = .1
    if case == "return": d.phase = "return"
    if case == "dumping": slot.dumping = True
    if case == "feed": c._feed = True
    if case == "shoot": a[5] = 1.
    if case == "ferry": a[6] = 1.
    if case == "stop": c.state_machine.set_emergency_stop(True)
    if case == "fold": a[4] = -1.
    if case == "intake_off": a[3] = -1.
    assert not step(0, override=case=="hold")[0]
    assert not d.events and not c.slide_relief


def test_measured_slide_recovery_bounded_then_rearms_on_actual_reopening():
    g, d, c, slot, q, p, a, step = setup()
    p[1] = .05
    q[0] = -.145
    pulses = []
    for t in range(80):
        step(t)
        if c.slide_relief:
            pulses.append(t)
    assert pulses == [7, 8, 17, 18, 27, 28]
    assert g.report()["pulses"] == 3
    assert not c._feed and c.magazine == list(range(13)) and c.intake_transit == {20: 1}
    q[0] = -.002
    step(80)
    assert g.report()["reopened"] == 1
    q[0] = -.145
    for t in range(81, 89):
        step(t)
    assert c.slide_relief
    step(89, override=True)
    assert not c.slide_relief


def test_pause_does_not_use_event_log_as_a_timer_or_change_the_auto_reset():
    g, d, c, slot, q, p, a, step = setup()
    q[0] = -.145
    p[1] = .05
    for t in range(8):
        step(t)
    assert c.slide_relief
    d.events.append(dict(t=7, kind="camera_pickup"))
    step(8)
    assert c.slide_relief
    c._reset_motors()
    assert not c.slide_relief


def test_brake_releases_when_commanding_away_from_the_post():
    g, d, c, slot, q, p, a, step = setup()
    assert step(0)[0]
    a[:2] *= -1
    assert not step(1)[0]
    a[:2] *= -1
    assert not step(2)[0]


@pytest.mark.parametrize("case", ["noise","brief","gap","overridden","empty","fold","emergency","fire"])
def test_no_spurious_reversal(case):
    g, d, c, slot, q, p, a, step = setup()
    p[1] = .05
    q[0] = -.09 if case == "noise" else -.145
    for t in range(7):
        step(t)
        assert not c.slide_relief
    if case == "brief": q[0] = -.002
    if case == "empty": c.intake_transit.clear()
    if case == "fold": c.set_storage_extended(False)
    if case == "emergency": c.state_machine.set_emergency_stop(True)
    if case == "fire": c.state_machine.press_hold()
    step(10 if case=="gap" else 7, override=case=="overridden")
    assert not c.slide_relief


def test_reverse_both_pinch_surfaces_without_changing_launcher_or_lifting_bed():
    args = dict(intake=True, feed=False, exit_mps=8., pitch_deg=57., small_transfer=True, load=13)
    normal, angle = motor_targets(**args)
    pulse, other = motor_targets(**args, slide_relief=True)
    assert other == angle
    for r in ROLLERS:
        scale = -.35 if r.group in ("intake","transfer") else 1.
        assert pulse[r.joint] == pytest.approx(normal[r.joint]*scale)
    for override in (dict(feed=True), dict(intake=False), dict(intake_deployed=False),
                     dict(clear_pickup=True), dict(clear_throat=True)):
        params = {**args, **override}
        assert motor_targets(**params, slide_relief=True) == motor_targets(**params)
