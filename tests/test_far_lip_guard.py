"""Regression tests for a loaded sweep into the far TRENCH at 10 Hz."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from frc_rebuilt.rl.far_lip_guard import FarLipGuard


def scenario(side=-1, *, rapid=False, **options):
    pose = np.zeros((3, 30), dtype=np.float32)
    pose[:, :2] = np.array([(side * 3.26, 2.556), (1., -3.), (-1., -4.)]) / 8
    pose[0, 5] = .94 / 4
    pose[0, 8] = 52 / 8
    drivers = [NS(phase="collect", events=[]) for _ in pose]
    slots = [NS(dumping=False, controller=NS(_feed=False, compact_feeder_ready=False))
             for _ in pose]
    guard = FarLipGuard(3, rapid=rapid, **options)
    held = np.zeros(3, bool)
    command = np.array([-.05 * side, .41, .62 * side, 1., 1., -1., -1.], dtype=np.float32)

    def step(t):
        cmd = np.tile(command, (3, 1))
        original, prev = cmd.copy(), held.copy()
        mask = guard.apply(slots, drivers, pose, cmd, t, held)
        assert not mask[1:].any()
        assert mask.shape == (3,) and mask.dtype == np.bool_
        np.testing.assert_array_equal(prev, held)
        np.testing.assert_array_equal(cmd[~mask], original[~mask])
        np.testing.assert_array_equal(cmd[:, 3:], original[:, 3:])
        return bool(mask[0]), cmd[0, :3]

    return pose, drivers, slots, held, command, guard, step


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("load", [2, 15, 16, 20, 23, 31, 32, 55])
def test_lower_threshold_only_changes_eligibility_at_the_far_trench(side, load):
    for limit in (16, 32):
        p,d,_,_,a,g,step=scenario(side,min_load=limit)
        p[0,8]=load/8
        p[0,1]=2.20/8
        p[0,5]=.74/4
        assert not step(10)[0]
        p[0,1]=2.65/8
        assert [t for t in range(11,30) if step(t)[0]] == (list(range(11,17)) if load>=limit else [])
        assert g.report().get("early",0)==int(limit<=load<32)
        assert len(d[0].events)==int(load>=limit)


@pytest.mark.parametrize("block", ["fold","override","feed","reverse","traffic","wrong_phase"])
def test_moderate_load_respects_original_interlocks(block):
    p,d,s,held,a,g,step=scenario(min_load=16)
    p[0,8]=21/8
    if block=="fold":s[0].controller.compact_feeder_ready=True
    if block=="override":held[0]=True
    if block=="feed":s[0].controller._feed=True
    if block=="reverse":a[1]=-.3
    if block=="traffic":p[1,:2]=p[0,:2]-[0.,1.5/8]
    if block=="wrong_phase":d[0].phase="return"
    active,move=step(1)
    assert active==(block=="traffic")
    if active:assert not move.any()


def test_lower_threshold_cannot_overlap_rapid_trial():
    with pytest.raises(ValueError):
        FarLipGuard(3,rapid=True,min_load=16)


@pytest.mark.parametrize("side", (-1, 1))
def test_sprint_170_pre_contact_brake(side):
    # Sprint #170, frames 420..430. Approximate vy from preceding 0.2 s.
    # The left robot subsequently stayed near (-3.34, 3.06) for 119 s.
    p, drivers, _, _, command, guard, step = scenario(side)
    trace = [(3.054,1.922,48,1.,.55), (3.211,2.143,48,1.105,.43),
             (3.274,2.369,49,1.13,.50), (3.264,2.556,52,.935,.41),
             (3.191,2.762,54,1.03,.34), (3.198,2.856,55,.47,.35)]
    for t, (x, y, load, speed, drive) in enumerate(trace):
        p[0, 0], p[0, 1], p[0, 5], p[0, 8] = side*x/8, y/8, speed/4, load/8
        command[1] = drive
        active, action = step(t)
        if active:
            break
    assert active and t == 3
    np.testing.assert_allclose(action, [0., -.35, 0.])
    assert drivers[0].events[0]["kind"] == "far_lip_brake"
    assert guard.report()["starts"] == 1


@pytest.mark.parametrize("x,y,speed,load", [(-3.30,2.65,1.,42), (3.32,2.92,.36,64),
                                             (3.39,2.93,.48,54)])
def test_local_loaded_contacts(x,y,speed,load):
    # Main #157, Credit #142 and Credit #130.
    p, *_, step = scenario()
    p[0, 0], p[0, 1], p[0, 5], p[0, 8] = x/8, y/8, speed/4, load/8
    assert step(0)[0]


@pytest.mark.parametrize("case", ["home","other_lane","post","outer_wall","too_late","short",
                                  "slow","moving_out","reverse","prior","dump","feed","shoot",
                                  "intake_off","foldable","ferry","return","exit"])
def test_normal_drive_untouched(case):
    p, d, slots, held, a, _, step = scenario()
    if case == "home": p[0,1] *= -1
    if case == "other_lane": p[0,0] = 1.7/8
    if case == "post": p[0,0] = 2.72/8
    if case == "outer_wall": p[0,0] = 3.9/8
    if case == "too_late": p[0,1] = 3.06/8
    if case == "short": p[0,8] = 31/8
    if case == "slow": p[0,5] = .4/4
    if case == "moving_out": p[0,5] *= -1
    if case == "reverse": a[1] = -.3
    if case == "prior": held[0] = True
    if case == "dump": slots[0].dumping = True
    if case == "feed": slots[0].controller._feed = True
    if case == "shoot": a[5] = 1.
    if case == "intake_off": a[3] = -1.
    if case == "foldable": slots[0].controller.compact_feeder_ready = True
    if case in ("ferry", "return", "exit"): d[0].phase = case
    assert not step(10)[0]


def test_approach_once_with_bounded_pulse():
    p, _, _, _, _, g, step = scenario()
    assert sum(step(t)[0] for t in range(30)) == 6
    assert g.report() == dict(starts=1,robot_s=.6,brake_only_robot_s=0.,timeouts=1)
    p[0,1] = 2./8
    assert not step(30)[0]
    p[0,1] = 2.61/8
    assert step(31)[0]
    assert g.report()["starts"] == 2


@pytest.mark.parametrize("case", ["gap","retreat","phase","feed","override","clear"])
def test_handoff_to_driver(case):
    p, d, slots, held, a, _, step = scenario()
    assert step(10)[0]
    if case == "retreat": a[1] = -.55
    if case == "phase": d[0].phase = "return"
    if case == "feed": slots[0].controller._feed = True
    if case == "override": held[0] = True
    if case == "clear": p[0,1], p[0,5] = 2.3/8, -.2/4
    assert not step(20 if case == "gap" else 11)[0]


def test_backoff_requires_clear_lane_each_tick():
    p, _, _, _, _, g, step = scenario()
    active, cmd = step(0)
    assert active and cmd[1] < 0.
    p[1,:2] = p[0,:2] - [0., 2./8]
    active, cmd = step(1)
    assert active and not cmd.any()
    assert g.report()["brake_only_robot_s"] == .1
    p[1,:2] = [0.,0.]
    active, cmd = step(2)
    assert active and cmd[1] < 0.


@pytest.mark.parametrize("side", [-1, 1])
def test_fast_fill_credit_184(side):
    p, d, _, _, _, guard, step = scenario(side, rapid=True)
    for t, (load,y,vy) in enumerate([(16,1.96,1.27), (19,2.09,1.32),
                                      (22,2.229,1.35), (25,2.37,1.41)],877):
        p[0,8],p[0,1],p[0,5] = load/8, y/8, vy/4
        active, action = step(t)
        assert active == (t == 880)
    assert guard.report()["early"] == 1
    assert d[0].events[-1]["load"] == 25
    np.testing.assert_allclose(action,[0.,-.35,0.])
    p[0,5] = .1/4
    assert sum(step(t)[0] for t in range(881,901)) == 5
    assert guard.report()["starts"] == 1


@pytest.mark.parametrize("case", ["off", "flat", "gap", "slow", "small", "foldable",
                                  "other_phase", "override", "idle", "backing"])
def test_early_brake_requires_continuous_unsafe_approach(case):
    p, d, slots, held, a, guard, step = scenario(rapid=case!="off")
    for t,load in enumerate([19,21,23,25]):
        p[0,8] = (25 if case=="flat" else load-2 if case=="small" else load)/8
        p[0,1] = 2.65/8
        p[0,5] = (.7 if case=="slow" else 1.2)/4
        slots[0].controller.compact_feeder_ready = case=="foldable"
        d[0].phase = "return" if case=="other_phase" and t==1 else "collect"
        a[3] = -1 if case=="idle" and t==1 else 1
        held[0] = case=="override" and t==1
        if case=="backing": a[1]=-.6
        assert not step(t+(case=="gap" and t>=2))[0]
    assert not guard.report()["starts"]


def test_rapid_lip_profile_lasts_only_one_block(tmp_path):
    import json
    from frc_rebuilt.rl.far_lip_guard import rapid_trial
    assert not rapid_trial(tmp_path,195)
    marker=tmp_path/"rapid_lip_0195.json"
    marker.write_text(json.dumps(dict(version=1,first_index=195)))
    assert all(rapid_trial(tmp_path,i) for i in range(195,203))
    assert not rapid_trial(tmp_path,194) and not rapid_trial(tmp_path,203)
    marker.write_text(json.dumps(dict(version=1,first_index=194)))
    with pytest.raises(ValueError):
        rapid_trial(tmp_path,195)
