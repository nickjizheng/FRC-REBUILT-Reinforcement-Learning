"""Physical clearance commands for the isolated blue TRENCH stall in match 56."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from frc_rebuilt.rl.team_trench import TrenchRecovery


def field(x=-3.29, y=-3.31, *, inner_bump=False, return_only=False, protect_lip=False,
          loaded_lip=False):
    pose = np.zeros((3, 30), np.float32)
    pose[:, :2] = np.array([(x, y), (1.52, -4.1), (-1.0, .4)]) / 8
    pose[:, 2] = 1
    # Match 56, near 68s. The chassis faced toward home with a small yaw.
    pose[0, 2:4] = -.98, .21
    pose[0, 8] = 21/8
    drivers = [NS(phase="return", events=[]) for _ in pose]
    slots = [NS(dumping=False) for _ in pose]
    previous = np.zeros(3, bool)
    guard = TrenchRecovery(3, inner_bump=inner_bump, return_only=return_only,
                           protect_lip=protect_lip, loaded_lip=loaded_lip)

    def step(tick, *, motion=None, feed=False, intake=False):
        # Measured alternating return and escape requests in match 56.
        if motion is None:
            motion = (.89, .71, .59) if tick % 12 < 6 else (.68, -.34, .52)
        cmd = np.tile(np.array([*motion, 1 if intake else -1, 1, 1 if feed else -1, -1],
                               np.float32), (3, 1))
        initial = cmd.copy()
        saved = previous.copy()
        extra = guard.apply(slots, drivers, pose, cmd, tick, previous)
        np.testing.assert_array_equal(previous, saved)
        assert extra.dtype == np.bool_ and extra.shape == (3,)
        np.testing.assert_array_equal(cmd[~extra], initial[~extra])
        assert not extra[1:].any()
        return cmd[0], bool(extra[0])

    return pose, drivers, slots, previous, step


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("phase", ["collect", "return", "exit"])
def test_stall_backs_clear_then_relinquishes_drive(side, phase):
    pose, drivers, _, _, step = field(3.29*side)
    drivers[0].phase = phase
    for tick in range(25):
        cmd, active = step(tick)
        if active:
            break
    assert 9 <= tick < 25 and active
    assert cmd[1] > .35 and abs(cmd[0]) < .15 and cmd[2] == 0
    assert np.all(cmd[3:] < 0)  # compact, no intake or fire
    assert np.max(abs(cmd)) <= 1
    pose[0, 1] = -2.8/8
    pose[0, 5] = .8/4
    assert step(tick+1)[1]  # already escaping, keep going until the rear clears
    pose[0, 1] = -2.30/8
    assert not step(tick+2)[1]


def test_home_side_stall_takes_short_exit_and_times_out_if_motionless():
    *_, step = field(3.38, -4.15)
    observations = [step(t) for t in range(50)]
    ticks = [t for t, (_, live) in enumerate(observations) if live]
    assert ticks and all(observations[t][0][1] < 0 for t in ticks)
    assert any(not live for _, live in observations[ticks[0]+1:])


def test_regular_transit_and_brief_pause_keep_driver_control():
    pose, _, _, _, step = field()
    for tick in range(36):
        pose[0, 1] = (-2.85 - min(tick, 12)*.05 - max(0, tick-18)*.05)/8
        pose[0, 5] = 0 if 12 <= tick <= 18 else -.5/4
        assert not step(tick)[1]


def test_crawl_and_self_recovery_keep_original_commands():
    # A 10 cm/s crawl is slow, but it is still making steady progress.
    pose, _, _, _, step = field()
    pose[0, 5] = .10/4
    for tick in range(80):
        pose[0, 1] = (-4.1 + tick*.01)/8
        assert not step(tick, motion=(0., .5, 0.))[1]

    # Match 35 stalled just inside the neutral edge, then the usual driver
    # backed clear in under two seconds. Avoid overriding that manoeuvre.
    pose, _, _, _, step = field(3.19, -3.12)
    for tick in range(16):
        assert not step(tick, motion=(0., .96, 0.))[1]
    pose[0, 1], pose[0, 5] = -3.05/8, .25/4
    assert not step(16, motion=(0., .96, 0.))[1]


@pytest.mark.parametrize("mode", ["idle", "bump", "approach", "shoot", "ferry", "home",
                                  "dump", "feed", "prior", "peer", "crossing"])
def test_no_takeover_of_other_behaviour(mode):
    pose, drivers, slots, previous, step = field()
    if mode == "bump":
        pose[0, 0] = 1.52/8
    if mode == "approach":
        pose[0, 1] = -2.7/8
    if mode in ("shoot", "ferry", "home"):
        drivers[0].phase = mode
    if mode == "peer":
        pose[1, :2] = -3.35/8, -2.1/8
    if mode == "crossing":
        pose[1, :2] = -3.35/8, -1/8
        pose[1, 5] = -2/4
    slots[0].dumping = mode == "dump"
    previous[0] = mode == "prior"
    for tick in range(40):
        assert not step(tick, feed=mode == "feed",
                        motion=(0., 0., 0.) if mode == "idle" else None)[1]


@pytest.mark.parametrize("interruption", ["override", "teammate", "feed", "phase", "time_jump"])
def test_rechecks_clear_path_and_control_authority_during_recovery(interruption):
    pose, drivers, _, previous, step = field()
    for tick in range(25):
        if step(tick)[1]:
            break
    assert tick < 24
    if interruption == "teammate":
        pose[1, :2] = -3.35/8, -2.1/8
    if interruption == "phase":
        drivers[0].phase = "shoot"
    previous[0] = interruption == "override"
    assert not step(tick+(15 if interruption == "time_jump" else 1),
                    feed=interruption == "feed")[1]


def far_field(x=-2.02):
    # Match 57, H. Nine FUEL, intake running and small sideways commands
    # against the support with no actual yaw or movement.
    pose, drivers, slots, prior, step = field(x, 3.09)
    pose[2, :2] = 0., -2/8
    pose[0, 2:4] = 1., 0.
    pose[0, 8] = 9/8
    drivers[0].phase = "collect"
    def advance(t):
        return step(t, motion=(-.08, .06, .08), intake=True)
    return pose, drivers, slots, prior, advance


@pytest.mark.parametrize("x", [-2.02, 2.02, -3.35, 3.35])
def test_far_stall_retracts_and_reverses_downhill_until_clear(x):
    pose, drivers, _, _, advance = far_field(x)
    for t in range(25):
        cmd, active = advance(t)
        if active:
            break
    assert t >= 15 and active
    assert cmd[1] < -.4 and abs(cmd[0]) < .20 and cmd[2] == 0
    assert np.all(cmd[3:] < 0)
    if abs(x) < 2.5:
        assert cmd[0]*x < 0  # clear the outside support
    assert drivers[0].events[-1]["direction"] == -1
    pose[0, 1] = 2.53/8
    assert advance(t+1)[1]
    pose[0, 1] = 2.01/8
    assert not advance(t+2)[1]


@pytest.mark.parametrize("reason", ["gain", "turning", "driving", "peer", "shoot", "center",
                                    "flat", "prior", "feeding"])
def test_far_recovery_leaves_productive_or_protected_driver_alone(reason):
    pose, drivers, slots, prior, advance = far_field()
    if reason == "flat":
        pose[0, 1] = 2.2/8
    if reason == "center":
        pose[0, 0] = .6/8
    if reason == "prior":
        prior[0] = True
    if reason == "peer":
        pose[1, :2] = -2/8, 1.85/8
    if reason == "shoot":
        drivers[0].phase = "shoot"
    if reason == "feeding":
        slots[0].controller = NS(_feed=True)
    for t in range(39):
        if reason == "gain" and t % 10 == 0:
            pose[0, 8] += 1/8
        if reason == "turning":
            pose[0, 2:4] = np.cos(.03*t), np.sin(.03*t)
        if reason == "driving":
            pose[0, 1] = (3.09-.02*t)/8
        assert not advance(t)[1]


@pytest.mark.parametrize("stop", ["timeout", "peer", "gain"])
def test_far_stall_release(stop):
    pose, _, _, _, advance = far_field()
    for t in range(25):
        if advance(t)[1]:
            break
    assert t < 24
    if stop == "peer":
        pose[1, :2] = -2/8, 1.8/8
    if stop == "gain":
        pose[0, 8] += 1/8
    if stop == "timeout":
        assert any(not advance(t+j)[1] for j in range(1, 25))
    else:
        assert not advance(t+1)[1]


@pytest.mark.parametrize("side", [-1, 1])
def test_inner_bump_only_after_three_seconds_of_isolated_stalled_collection(side):
    pose, drivers, _, _, step = field(side*1.09,3.33,inner_bump=True)
    pose[2,:2]=np.array((0.,-2.))/8
    drivers[0].phase="collect"
    pose[0,8]=16/8
    for tick in range(29):
        assert not step(tick, motion=(-.2*side,.01,.12), intake=True)[1]
    cmd, active = step(29, motion=(-.2*side,.01,.12), intake=True)
    assert active and cmd[0]*side > 0 and cmd[1]<0 and cmd[2]==0
    assert drivers[0].events[-1]["reason"]=="inner_bump_stall"
    assert np.all(cmd[3:]<0)
    pose[0,:2]=np.array((side*1.38,2.6))/8
    assert step(30)[1]
    pose[0,:2]=np.array((side*1.5,2.1))/8
    assert not step(31)[1]


@pytest.mark.parametrize("mode", ["off","gain","idle","return","peer","turn","flat","crest","feed"])
def test_inner_bump_keeps_productive_or_protected_controls(mode):
    pose, drivers, _, _, step = field(1.09,3.33,inner_bump=mode!="off")
    drivers[0].phase="return" if mode=="return" else "collect"
    if mode=="peer":
        pose[1,:2]=np.array((1.32,1.98))/8
    if mode=="flat":
        pose[0,1]=2.85/8
    if mode=="crest":
        pose[0,1]=3.79/8
    for tick in range(60):
        if mode=="gain" and tick%20==0:
            pose[0,8]+=1/8
        if mode=="turn":
            pose[0,2:4]=(np.cos(tick*.04),np.sin(tick*.04))
        assert not step(tick, motion=(-.2,0.,0.), intake=mode!="idle",feed=mode=="feed")[1]


def test_far_stall_timer_resets_when_collector_chooses_return():
    pose, drivers, _, _, advance = far_field()
    for t in range(18):
        assert not advance(t)[1]
    drivers[0].phase = "return"
    for t in range(18, 26):
        assert not advance(t)[1]
    pose[0, 5] = -.9/4
    assert not advance(26)[1]


def test_far_low_speed_roll_still_has_control():
    pose, _, _, _, advance = far_field()
    for t in range(19):
        assert not advance(t)[1]
    pose[0, 5] = -.12/4
    assert not advance(19)[1]


@pytest.mark.parametrize("side", [-1, 1])
def test_loaded_return_stalled_just_outside_far_trench(side):
    # Credit 130. A 56-ball load remained at y=3.00 despite alternating
    # return and escape commands. The far TRENCH edge is at y=3.05.
    pose, drivers, _, _, step = field(side*3.41, 3.00, loaded_lip=True)
    pose[0, 8] = 56/8
    for tick in range(20):
        motion = (.76*side, -.41, .6*side) if tick%12<6 else (-.75*side, -.75, 0.)
        command, active = step(tick, motion=motion)
        assert active == (tick == 19)
    assert command[1] < -.4 and command[2] == 0 and np.all(command[3:] < 0)
    assert drivers[0].events[-1]["reason"] == "far_trench_stall"
    pose[0, 1] = 2.1/8
    assert not step(20)[1]


@pytest.mark.parametrize("mode", ["off","empty","collect","outside","peer","motion",
                                   "loading","feed","prior","near","return_only"])
def test_loaded_lip_only_extends_isolated_far_return_detection(mode):
    pose, drivers, _, prior, step = field(3.41, 3., loaded_lip=mode!="off",
                                          return_only=mode=="return_only")
    if mode == "empty":
        pose[0, 8] = 0.
    if mode == "collect":
        drivers[0].phase = "collect"
    if mode == "outside":
        pose[0, 1] = 2.94/8
    if mode == "near":
        # The home lip now has its own loaded-return recovery inside 10 cm.
        pose[0, 1] = -2.94/8
    if mode == "peer":
        pose[1, :2] = 3.41/8, 1.8/8
    if mode == "motion":
        pose[0, 5] = -.2/4
    if mode == "prior":
        prior[0] = True
    for tick in range(40):
        if mode == "loading" and tick%10 == 0:
            pose[0, 8] += 1./8
        assert not step(tick, feed=mode=="feed")[1]


@pytest.mark.parametrize("side", (-1, 1))
def test_plus_170_loaded_return_stalled_2_6_mm_outside_home_roof(side):
    pose, drivers, _, _, step = field(side*3.2506, -3.0474, loaded_lip=True)
    pose[0, 2:4] = -.964, -.266*side
    pose[0, 8] = 37/8
    for t in range(20):
        cmd, active = step(t)
        assert active == (t == 19)
    assert cmd[1] > .4 and cmd[2] == 0 and np.all(cmd[3:] < 0)
    assert drivers[0].events[-1]["reason"] == "trench_lip_stall"
    pose[0, 1] = -2.72/8
    assert step(20)[1]
    pose[0, 1] = -2.4/8
    assert not step(21)[1]


@pytest.mark.parametrize("side", (-1, 1))
def test_sprint_241_alternating_requests_just_outside_roof(side):
    pose, drivers, _, _, step = field(side*3.3017, -3.0018, loaded_lip=True)
    pose[0, 8] = 40/8
    for t in range(20):
        drive = (-side*.943, .9024, side*.7811) if t%27 < 17 else (-side*.7041, -.3673, -side*.555)
        cmd, active = step(t, motion=drive)
        assert active == (t==19)
    assert cmd[1] > .4 and cmd[2] == 0 and np.all(cmd[3:] < 0)
    assert drivers[0].events[-1]["reason"] == "trench_lip_stall"


@pytest.mark.parametrize("mode", ["off", "exit", "collect", "empty", "foldable", "outside",
                                  "gain", "crawl", "yaw", "intake", "peer", "prior", "feed"])
def test_home_lip_margin_only_for_isolated_loaded_return(mode):
    pose, drivers, _, prior, step = field(-3.2506, -3.0474, loaded_lip=mode != "off")
    if mode in ("exit", "collect"):
        drivers[0].phase = mode
    if mode == "empty":
        pose[0, 8] = 0.
    if mode == "foldable":
        pose[0, 8] = 2/8
    if mode == "outside":
        pose[0, 1] = -2.949/8
    if mode == "crawl":
        pose[0, 5] = .11/4
    if mode == "yaw":
        pose[0, 6] = .25/6
    if mode == "peer":
        pose[1, :2] = -3.25/8, -1.8/8
    prior[0] = mode == "prior"
    for t in range(36):
        if mode == "gain" and t%10 == 0:
            pose[0, 8] += 1/8
        assert not step(t, intake=mode=="intake", feed=mode=="feed")[1]


@pytest.mark.parametrize("stop", ["phase", "load", "intake"])
def test_home_lip_does_not_borrow_collection_dwell_or_keep_changed_control(stop):
    pose, drivers, _, _, step = field(-3.25, -3.052, loaded_lip=True)
    drivers[0].phase = "collect"
    for t in range(19):
        assert not step(t)[1]
    drivers[0].phase = "return"
    pose[0, 1] = -3.0474/8
    for t in range(19, 39):
        assert step(t)[1] == (t == 38)
    if stop == "phase":
        drivers[0].phase = "collect"
    if stop == "load":
        pose[0, 8] += 1/8
    assert not step(39, intake=stop=="intake")[1]


@pytest.mark.parametrize("side", (-1, 1))
def test_ferry_77_returns_clear_of_trench_lip_without_turning(side):
    pose, drivers, _, _, step = field(side*3.24, -3.00, return_only=True)
    pose[0,8] = 27/8
    pose[1,:2] = 0., -5.4/8
    for tick in range(20):
        motion = (-.96*side,.96,.73*side) if tick%10 < 6 else (.74*side,-.40,.59*side)
        cmd, active = step(tick, motion=motion)
        assert active == (tick == 19)
    assert cmd[1] > .4 and cmd[2] == 0 and np.all(cmd[3:] < 0)
    assert drivers[0].events[-1]["reason"] == "trench_lip_stall"
    pose[0,1] = -2.62/8
    assert step(20)[1]
    pose[0,1] = -2.44/8
    assert not step(21)[1]


@pytest.mark.parametrize("mode", ["legacy", "far", "collect", "exit", "approach", "rolling",
                                  "pickup", "braking", "peer", "feed", "override"])
def test_return_only_clearance_excludes_unrelated_motion(mode):
    pose, drivers, _, prior, step = field(3.24, -3., return_only=mode!="legacy")
    if mode=="far": pose[0,1]=3.25/8
    if mode in ("collect","exit"): drivers[0].phase=mode
    if mode=="approach": pose[0,1]=-2.86/8
    if mode=="peer": pose[1,:2]=3.24/8, -1.7/8
    if mode=="rolling": pose[0,5]=.22/4
    if mode=="override": prior[0]=True
    for t in range(32):
        if mode=="pickup" and t%12==0: pose[0,8]+=1/8
        motion=(0.,0.,0.) if mode=="braking" else None
        assert not step(t, motion=motion, feed=mode=="feed")[1]


@pytest.mark.parametrize("side",[-1,1])
def test_ferry_84_brakes_before_wedging_and_keeps_the_intake_running(side):
    pose,ds,slots,_,step=field(side*3.11,-2.76,return_only=True,protect_lip=True)
    pose[0,2:4]=-.86,side*.51
    pose[0,5]=-.64/4
    ds[0].phase="collect"
    slots[0].controller=NS(compact_feeder_ready=False)
    cmd,changed=step(1176,motion=(.18,-.19,.08),intake=True)
    assert changed and cmd[1]>0 and cmd[2]==0 and cmd[3]==1
    assert ds[0].events[-1]['kind']=='trench_brake'
    pose[0,1]=-2.45/8
    assert not step(1177,motion=(0.,-.1,.1),intake=True)[1]
    assert ds[0].events[-1]['kind']=='trench_brake_end'


@pytest.mark.parametrize("mode",["empty","exit","away","upfield","flat","clear","shot","prior",
                                  "idle","reverse","normal","dumping","far","under"])
def test_lip_protection_leaves_other_controls_alone(mode):
    pose,ds,slots,prior,step=field(3.18,-2.78,return_only=True,protect_lip=mode!="normal")
    ds[0].phase="exit" if mode=="exit" else "collect"
    slots[0].controller=NS(compact_feeder_ready=mode=="clear")
    if mode=="empty":pose[0,8]=0
    if mode=="away":pose[0,2:4]=1.,0.
    if mode=="upfield":pose[0,1]=-2.1/8
    if mode=="flat":pose[0,0]=1.52/8
    if mode=="far":pose[0,1]=2.78/8
    if mode=="under":pose[0,1]=-3.21/8
    if mode=="prior":prior[0]=True
    if mode=="dumping":slots[0].dumping=True
    dy={"idle":0.,"reverse":.5}.get(mode,-.5)
    for t in range(24):
        assert not step(t,motion=(0.,dy,0.),intake=True,feed=mode=="shot")[1]


def test_near_peer_means_brake_only_and_no_repeated_backouts():
    pose,ds,slots,_,step=field(3.18,-2.78,return_only=True,protect_lip=True)
    ds[0].phase="collect"
    slots[0].controller=NS(compact_feeder_ready=False)
    pose[1,:2]=3.2/8,-1.5/8
    cmd,active=step(0,motion=(.1,-.2,.1),intake=True)
    assert active and np.all(cmd[:3]==0) and cmd[3]>0
    for t in range(1,30):
        step(t,motion=(.1,-.2,.1),intake=True)
    assert len([e for e in ds[0].events if e["kind"]=="trench_brake"])==1
    assert ds[0].events[-1]["timeout"]
    ds[0].phase="return"
    pose[1,:2]=0.,0.
    pose[0,1]=-3.02/8
    for t in range(30,220): step(t)
    assert sum(e.get("reason")=="trench_lip_stall" for e in ds[0].events)==2
