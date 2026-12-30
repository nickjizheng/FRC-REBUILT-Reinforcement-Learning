from types import SimpleNamespace as NS

import numpy as np
import pytest

from frc_rebuilt.rl.cycle_v2 import CyclePhase
from frc_rebuilt.rl.team_recovery import AllianceRecovery, HOLD, tight_turn
from frc_rebuilt.rl.team_play import Coordination, WIDTH


def setup_field(*, tilt_recovery=False, keep_crossing=False, crossing_grace=False, ramp_yield=False,
                efficient_exit=False, crest_retry=False, loaded_turn=False):
    pose = np.zeros((3, 30), np.float32)
    pose[:, :2] = np.array([(1.60, -5.5), (-1.60, -5.5), (0., -6.23)]) / 8
    pose[:, 2] = 1.
    actors = [NS(phase="shoot", starts=0, handoffs=1, events=[],
                 exit_lane=float(s[0]*8)) for s in pose]
    slots = [NS(controller=NS(shots_fired=0, magazine=list(range(57)), _feed=False,
                              last_aim_solution={}, measured_flywheel_rps=lambda: 31.,
                              flywheel_command_rps=31.),
                dumping=False, dump_aborted_this_step=False, clock_s=12.,
                stage_d_first_inactive=None, cycle_v2=NS(phase=CyclePhase.SCORE))
             for _ in actors]
    guard = AllianceRecovery(3, tilt_recovery=tilt_recovery, keep_crossing=keep_crossing,
                             crossing_grace=crossing_grace,ramp_yield=ramp_yield,
                             efficient_exit=efficient_exit,crest_retry=crest_retry,loaded_turn=loaded_turn)
    def step(tick):
        cmd = np.tile(np.array(HOLD, np.float32), (3,1))
        cmd[:,5] = 1.
        return cmd, guard.apply(slots, actors, pose, cmd, tick)
    return slots, actors, pose, step


def closed_field():
    slots, actors, pose, step = setup_field(tilt_recovery=True)
    for slot in slots:
        slot.clock_s = 43.
        slot.stage_d_first_inactive = "blue"
        slot.controller.chassis_pose = lambda: (None, (1., 0., 0., 0.))
    return slots, actors, pose, step


def opposing(side=1):
    slots,actors,pose,step = setup_field(ramp_yield=True)
    actors[0].phase="exit"
    slots[0].controller.magazine=[]
    slots[0].cycle_v2.phase=CyclePhase.LEAVE
    actors[0].exit_lane=side*1.52
    actors[1].phase="return"
    pose[:,:2]=np.array([(side*1.52,-3.54),(side*1.40,-2.35),(side*3.,.5)])/8
    return slots,actors,pose,step


def crest_case(side, enabled=True):
    slots,actors,pose,step=setup_field(ramp_yield=True,keep_crossing=True,crest_retry=enabled)
    actors[0].phase="exit"
    actors[1].phase=actors[2].phase="collect"
    slots[0].controller.magazine=[]
    slots[0].cycle_v2.phase=CyclePhase.LEAVE
    actors[0].exit_lane=side*1.52
    pose[:,:2]=np.array([(side*1.53,-3.55),(-2.70,.1),(2.70,.1)])/8
    return slots,actors,pose,step


@pytest.mark.parametrize("side",[-1,1])
def test_isolated_crest_withdrawal_and_rear_check(side):
    slots,actors,pose,step=crest_case(side)
    for t in range(37):
        cmd,mask=step(t)
        if mask[0]:
            assert cmd[0,1]>0
    cmd,mask=step(37)
    assert list(mask)==[True,False,False] and cmd[0,1]<-.3
    assert actors[0].events[-1]["reason"]=="exit_crest_withdraw"
    pose[1,:2]=np.array([1.53*side,-4.91])/8
    assert not step(38)[0][0,:3].any()
    pose[1,:2]=np.array([-2.70,.1])/8
    assert step(39)[0][0,1]<-.3
    pose[0,1]=-5.36/8
    step(40)
    assert actors[0].events[-1]["reason"]=="ramp_detour"
    assert actors[0].exit_lane*side<0


@pytest.mark.parametrize("case",["off","moving","occupied","approaching","loaded","feeding",
                                "dumping","not_exit","outside","gaps","creeping"])
def test_crest_retry_only_for_confirmed_empty_stall(case):
    slots,actors,pose,step=crest_case(1,enabled=case!="off")
    if case=="occupied": pose[1,:2]=np.array([1.53,-4.91])/8
    if case=="approaching":
        pose[1,:2]=np.array([1.53,-6.1])/8
        pose[1,5]=1.5/4
    if case=="moving":pose[0,5]=.2/4
    if case=="loaded":slots[0].controller.magazine=[0,1,2]
    if case=="feeding":slots[0].controller._feed=True
    if case=="dumping":slots[0].dumping=True
    if case=="not_exit":actors[0].phase="return"
    if case=="outside":pose[0,1]=-4.05/8
    for t in range(60):
        if case=="creeping": pose[0,1]+= .005/8
        step(2*t if case=="gaps" else t)
    assert not any(e["reason"]=="exit_crest_withdraw" for e in actors[0].events)


def test_stall_withdrawal_is_limited_to_one_per_trip():
    _,actors,_,step=crest_case(1)
    for t in range(150):
        step(t)
    assert sum(e["reason"]=="exit_crest_withdraw" for e in actors[0].events)==1
    assert any(e["reason"]=="ramp_withdraw_timeout" for e in actors[0].events)


def test_crest_block_expires(tmp_path):
    import json
    from frc_rebuilt.rl.team_recovery import crest_trial
    assert not crest_trial(tmp_path,203)
    marker=tmp_path/"exit_crest_0203.json"
    marker.write_text(json.dumps(dict(version=1,first_index=203)))
    assert all(crest_trial(tmp_path,i) for i in range(203,211))
    assert not crest_trial(tmp_path,202) and not crest_trial(tmp_path,211)


def test_loaded_turn_latched_only_for_one_requested_block(tmp_path):
    from frc_rebuilt.rl.team_recovery import loaded_turn_trial
    import json
    marker=tmp_path/"loaded_turn_0219.json"
    assert not loaded_turn_trial(tmp_path,219)
    marker.write_text(json.dumps(dict(version=1,first_index=219)))
    assert all(loaded_turn_trial(tmp_path,i) for i in range(219,227))
    assert not loaded_turn_trial(tmp_path,218) and not loaded_turn_trial(tmp_path,227)
    marker.write_text(json.dumps(dict(version=1,first_index=220)))
    with pytest.raises(ValueError):
        loaded_turn_trial(tmp_path,219)


@pytest.mark.parametrize('side',[-1,1])
@pytest.mark.parametrize('case',['clear','off','early','recent_motion','speed','yaw','turning','tilt',
                                'peer','approaching','feed','load','bump','short_history','interrupted'])
def test_loaded_turn_only_after_repeat_failure_and_only_one_outward_stroke(side,case):
    slots,a,p,step=setup_field(loaded_turn=case!='off',ramp_yield=True)
    c=slots[0].controller
    c.magazine=list(range(4))
    c.chassis_pose=lambda: (None,(1.,.10 if case=='tilt' else 0.,0.,0.))
    slots[0].cycle_v2.phase=CyclePhase.LEAVE
    a[0].phase='exit'
    a[0].exit_lane=side*1.52
    a[1].phase=a[2].phase='collect'
    x,y=side*1.62, -5.26
    p[:,:2]=np.array([(x,y),(-side*1.52,-4.6),(0.,1.)])/8.
    p[0,2:4]=np.cos(1.22),-np.sin(1.22)
    # First stall and a retry. The occupied opposite lane keeps our target stable.
    a[0].path=[]
    for t in range(0,96):
        step(t)
        a[0].path.append([t,'exit',x,y,4])
    assert not any(e['reason']=='exit_loaded_turn' for e in a[0].events)
    if case=='early':return
    if case=='recent_motion':a[0].path[-9][2]+=.14
    if case=='speed':p[0,4]=.025
    if case=='yaw':p[0,2:4]=(1.,0.)
    if case=='turning':p[0,6]=.03
    if case=='peer':p[2,:2]=np.array((x,-4.15))/8.
    if case=='approaching':
        p[2,:2]=np.array((side*3.5,y))/8.
        p[2,4]=-side*.14
    if case=='feed':c._feed=True
    if case=='load':c.magazine=[1,2]
    if case=='bump':p[0,1]=-4.65/8.
    if case=='short_history':a[0].path=a[0].path[-8:]
    cmd,mask=step(96)
    fired=lambda:sum(e['reason']=='exit_loaded_turn' for e in a[0].events)
    if case not in ('clear','interrupted'):
        assert not fired()
        return
    assert fired()==1 and mask[0]
    assert np.allclose(cmd[0],[.35*side,0,0,-1,1,-1,-1])
    if case=='interrupted':
        p[2,:2]=np.array((x,-4.15))/8.
        # Normal recovery cancels the turn too while a teammate is this close.
        assert step(97)[0][0,0]*side<=0
        p[2,:2]=(0.,.125)
        assert abs(step(98)[0][0,2])>.1
    else:
        for t in (97,98):
            assert np.allclose(step(t)[0][0],cmd[0])
    assert abs(step(99)[0][0,2])>.1
    for t in range(100,205):
        a[0].path.append([t-1,'exit',x,y,4])
        step(t)
    assert fired()==1


@pytest.mark.parametrize("side",[-1,1])
def test_oncoming_robot_has_priority_until_egress_is_back_on_home_carpet(side):
    slots,actors,pose,step=opposing(side)
    for t in range(5):
        assert not step(t)[1][0]
    cmd,mask=step(5)
    assert mask[0] and cmd[0,1]<-.3 and cmd[0,0]==0 and cmd[0,2]==0
    # The distance has opened, but the incoming robot still needs this lane.
    pose[0,1]=-4.94/8
    cmd,mask=step(6)
    assert mask[0] and cmd[0,1]<0 and cmd[0,0]==0
    pose[0,1]=-5.36/8
    cmd,mask=step(7)
    assert mask[0] and cmd[0,0]*side<0 and actors[0].exit_lane*side<0
    assert actors[0].events[-1]["reason"]=="ramp_detour"
    assert slots[1].controller.magazine==list(range(57))


def test_retreat_brakes_for_peer_on_carpet_and_releases_on_clearance():
    _,actors,pose,step=opposing()
    pose[2,:2]=np.array([1.49,-4.78])/8
    for t in range(6):
        cmd,mask=step(t)
    assert mask[0] and not cmd[0,:3].any()
    pose[2,0]=-2.6/8
    assert step(6)[0][0,1]<0
    assert len([e for e in actors[0].events if e["reason"]=="ramp_withdraw"])==1


@pytest.mark.parametrize("reason",["convoy","other_lane","open_gap","under_trench","prior_motion"])
def test_ramp_yield_is_local_to_persistent_conflicts(reason):
    _,actors,pose,step=opposing()
    if reason=="convoy": actors[1].phase="exit"
    if reason=="other_lane": pose[1,0]=-1.50/8
    if reason=="open_gap": pose[1,1]=-.2/8
    if reason=="under_trench": pose[0,0]=3.33/8
    for tick in range(10):
        if reason=="prior_motion" and tick==4:
            pose[1,1]=.2/8
        step(tick)
    assert not any(e["reason"]=="ramp_withdraw" for e in actors[0].events)


def set_tilt(slot, degrees):
    angle = np.radians(degrees / 2.)
    slot.controller.chassis_pose = lambda: (None, (np.cos(angle), 0., np.sin(angle), 0.))


def test_closed_tilt_uses_live_chassis_not_stale_aim_and_requires_sustained_tilt():
    slots, actors, pose, step = closed_field()
    slots[0].controller.last_aim_solution = {"tilt_deg": 0.}
    slots[1].controller.last_aim_solution = {"tilt_deg": 19.}
    # Pure chassis yaw has no tilt. A stale aim must not move this robot.
    slots[1].controller.chassis_pose = lambda: (None, (0., 0., 0., 1.))
    set_tilt(slots[0], -8.)
    for tick in range(5):
        assert not step(tick)[1].any()
    set_tilt(slots[0], 6.9)
    assert not step(5)[1].any()
    set_tilt(slots[0], 8.)
    for tick in range(6, 11):
        assert not step(tick)[1].any()
    cmd, mask = step(11)
    assert list(mask) == [True, False, False]
    assert cmd[0,5] < 0 and np.linalg.norm(cmd[0,:2]) > 0
    event, = actors[0].events
    assert event["reason"] == "closed_tilt" and event["tilt"] == pytest.approx(8.)
    pose[0,:2] = np.asarray(event["target"])/8
    set_tilt(slots[0], 3.)
    assert step(12)[1][0] and step(13)[1][0] and not step(14)[1][0]
    assert actors[0].events[-1]["reason"] == "reparked"


@pytest.mark.parametrize("blocked", ["dump", "feed", "shots", "empty", "bump", "moving", "grace", "buzzer"])
def test_closed_tilt_only_for_idle_loaded_robots_at_home(blocked):
    slots, actors, pose, step = closed_field()
    slot = slots[0]
    set_tilt(slot, 12.)
    if blocked == "dump":
        slot.dumping = True
    if blocked == "feed":
        slot.controller._feed = True
    if blocked == "empty":
        slot.controller.magazine.clear()
    if blocked == "bump":
        pose[0,1] = -4.0/8
    if blocked == "moving":
        pose[0,4] = .25
    if blocked == "grace":
        slot.clock_s = 32.
    if blocked == "buzzer":
        slot.clock_s = 159.
    for tick in range(20):
        if blocked == "shots" and tick % 4 == 0:
            slot.controller.shots_fired += 1
        assert not step(tick)[1].any()
    assert not actors[0].events


def test_tilt_retries_once_away_from_teammates_then_backs_off():
    slots, actors, pose, step = closed_field()
    set_tilt(slots[0], 10.)
    start = pose[0,:2]*8
    for tick in range(6):
        step(tick)
    target = actors[0].events[-1]["target"]
    pose[0,:2] = np.asarray(target)/8
    for tick in range(6,9):
        assert step(tick)[1][0]
    retry = actors[0].events[-1]
    assert retry["reason"] == "tilt_retry"
    alternate = np.asarray(retry["target"])
    assert np.linalg.norm(alternate-target) >= .75 and np.linalg.norm(alternate-start) >= .75
    assert np.min(np.linalg.norm(pose[1:,:2]*8-alternate, axis=1)) >= 1.3
    pose[0,:2] = alternate/8
    for tick in range(9,12):
        assert step(tick)[1][0]
    for tick in range(12,31):
        assert not step(tick)[1].any()
    assert [e["reason"] for e in actors[0].events] == ["closed_tilt", "tilt_retry", "tilt_timeout"]


def test_live_repark_rejects_tilted_stance_without_canceling_feed():
    slots, actors, pose, step = closed_field()
    slots[0].clock_s = 63.
    set_tilt(slots[0], 9.)
    pose[0,:2] = np.array((1.307,-7.67))/8
    assert step(0)[1][0]
    pose[0,:2] = np.asarray(actors[0].events[0]["target"])/8
    slots[0].controller._feed = True
    for tick in range(1,5):
        assert not step(tick)[1].any()
    slots[0].controller._feed = False
    for tick in range(5,8):
        assert step(tick)[1][0]
    assert [e["reason"] for e in actors[0].events] == ["clearance", "tilt_retry"]


def test_wall_clearance_precedes_fire_and_preserves_unobstructed_peer():
    slots, actors, pose, step = setup_field()
    pose[0,:2] = np.array((1.307,-7.67))/8
    cmd, mask = step(0)
    assert tight_turn(1.307,-7.67) and tight_turn(.974,-6.77)
    assert list(mask)==[True,False,False]
    assert cmd[0,1] > 0 and cmd[0,2] == 0 and cmd[0,5] < 0 and cmd[1,5] > 0
    assert len(slots[0].controller.magazine)==57
    assert actors[0].events[0]["reason"]=="clearance"
    pose[0,:2] = np.asarray(actors[0].events[0]["target"])/8
    assert step(1)[1][0] and step(2)[1][0] and not step(3)[1][0]


@pytest.mark.parametrize("partial", [True,False])
def test_abort_releases_physical_control_before_intervention(partial):
    slots, actors, pose, step = setup_field()
    slot = slots[1]
    for t in range(60):
        if partial and t==17:
            slot.controller.shots_fired = 23
            slot.controller.magazine = [1,2]
        slot.dumping = True
        assert not step(t)[1][1]
    slot.dumping = False
    slot.dump_aborted_this_step = True
    cmd, mask = step(60)
    assert mask[1] and np.linalg.norm(cmd[1,:2]) > 0 and cmd[1,5] == -1
    assert actors[1].events[-1]["reason"]=="no_release"


def test_no_recovery_for_blackout_or_active_feed_or_productive_dump():
    slots, actors, pose, step = setup_field()
    for slot in slots:
        slot.clock_s = 43.
        slot.stage_d_first_inactive = "blue"
    for t in range(100):
        assert not step(t)[1].any()
    for slot in slots:
        slot.clock_s = 63.
    slots[0].controller._feed = True
    for t in range(100,160):
        slots[1].controller.shots_fired += int(t%3==0)
        slots[2].controller.magazine.clear()
        assert not step(t)[1].any()


def test_repeat_only_and_not_steering_through_hub():
    slots, actors, pose, step = setup_field()
    actor, slot = actors[2], slots[2]
    actor.phase = "exit"
    actor.handoffs = 0
    slot.cycle_v2.phase = CyclePhase.LEAVE
    pose[2,:2] = np.array((.3445,-6.2828))/8
    actor.exit_lane = .3445
    assert not step(0)[1][2]
    actor.handoffs, actor.starts = 1, 10
    cmd, mask = step(10)
    assert mask[2] and abs(actor.exit_lane)==1.52
    assert cmd[2,0] > 0 and cmd[2,5] < 0
    pose[2,:2] = np.array((.3445,-4.77))/8
    assert step(11)[0][2,1] < 0
    slot.cycle_v2.phase = CyclePhase.COLLECT
    assert not step(12)[1][2]


def test_stalled_viable_lane_and_ppo_override():
    slots, actors, pose, step = setup_field()
    actors[0].phase = "exit"
    slots[0].cycle_v2.phase = CyclePhase.LEAVE
    assert not step(0)[1][0]
    cmd, mask = step(17)
    assert mask[0]
    expected = cmd[0].copy()
    from frc_rebuilt.rl.team_ppo import TeamPolicy
    coord = Coordination(TeamPolicy(WIDTH),None,3,True)
    coord.state = np.zeros((3,WIDTH), np.float32)
    decision = coord.drive(cmd,actors,overridden=mask)
    assert not decision.mask[0].any()
    np.testing.assert_array_equal(cmd[0], expected)


def test_clear_bump_and_busy_bump():
    slots, actors, pose, step = setup_field()
    slots[2].cycle_v2.phase = CyclePhase.LEAVE
    actors[2].phase = "exit"
    pose[1,:2] = np.array((-3., -5.65))/8
    cmd, mask = step(0)
    assert mask[2] and actors[2].exit_lane < 0
    pose[2,:2] = np.array((-1.52,-5.54))/8
    assert step(1)[0][2,1] > 0
    pose[1,:2] = np.array((-1.53,-4.44))/8
    assert step(2)[0][2,1] <= 0


def test_first_stall_chooses_clear_side_only_once():
    slots, actors, pose, step = setup_field()
    slots[0].cycle_v2.phase = CyclePhase.LEAVE
    actors[0].phase = "exit"
    pose[0,:2] = np.array((1.52, -5.55))/8
    pose[1,:2] = np.array((1.57, -3.))/8
    assert not step(0)[1][0]
    cmd, mask = step(16)
    assert mask[0] and actors[0].exit_lane < 0 and cmd[0,0] < 0
    assert [e["reason"] for e in actors[0].events] == ["exit_stall"]


def recovering_exit(side, enabled):
    slots,actors,pose,step = setup_field(keep_crossing=True,efficient_exit=enabled)
    slots[0].cycle_v2.phase = CyclePhase.LEAVE
    slots[0].controller.magazine = []
    actors[0].phase = "exit"
    actors[0].exit_lane = .3 * side
    actors[1].phase = "return"
    actors[2].phase = "collect"
    pose[:,:2] = np.array([(.3*side,-5.75),(-1.52*side,-3.6),(3.,0.)])/8
    step(0)
    assert actors[0].exit_lane == side*1.52
    return slots,actors,pose,step


@pytest.mark.parametrize("side",(-1,1))
@pytest.mark.parametrize("mode",("clear","off","oncoming","crossing","held","sideways","slow"))
def test_already_aligned_empty_exit_keeps_clear_ramp_instead_of_steering_across_hub(side,mode):
    slots,actors,p,step = recovering_exit(side, mode!="off")
    # Main 115 at 73.0 s. Neighbors pushed this robot into the other
    # approach, already advancing but still aiming across the field.
    p[:,:2] = np.array([(-1.59*side,-5.45),(-2.76*side,-5.13),(-.53*side,-5.87)])/8
    p[:,4:6] = np.array([(-.09*side,.93),(-.03*side,.69),(-.09*side,.04)])/4
    p[0,2:4] = (np.cos(.15),-side*np.sin(.15))
    if mode=="oncoming": p[1,:2] = np.array([-1.52*side,-3.1])/8
    if mode=="crossing": p[1,4] = .30*side
    if mode=="held": slots[0].controller.magazine=[1,2,3]
    if mode=="sideways": p[0,4]=.2
    if mode=="slow": p[0,5]=.04
    cmd,mask=step(26)
    assert mask[0]
    if mode!="clear":
        assert actors[0].exit_lane == side*1.52
        return
    assert actors[0].exit_lane == -side*1.52
    assert abs(cmd[0,0]) < .16 and cmd[0,1] > .6
    p[1,:2]=np.array([-1.52*side,-4.12])/8
    assert step(27)[0][0,1] <= 0


@pytest.mark.parametrize("side",(-1,1))
@pytest.mark.parametrize("mode",("clear","off","approaching","neighbor","loaded","turning","moving","aligned"))
def test_empty_same_lane_retry_can_unstick_a_turn_without_taking_occupied_lane(side,mode):
    slots,actors,p,step = recovering_exit(side,mode!="off")
    # Main 115, 148.7 s. Repeated stationary turn at the same spot, with
    # the opposite BUMP occupied by a loaded teammate.
    p[0,:2]=np.array([1.46*side,-5.81])/8
    p[0,2:4]=(np.cos(2.1),-side*np.sin(2.1))
    if mode=="approaching":
        p[2,:2]=np.array([-.6*side,-5.76])/8
        p[2,4]=.33*side
    if mode=="neighbor": p[2,:2]=np.array([.18*side,-5.45])/8
    if mode=="loaded": slots[0].controller.magazine=[1,2,3]
    if mode=="turning": p[0,6]=.15
    if mode=="moving": p[0,4]=.11
    if mode=="aligned": p[0,2:4]=1.,0.
    step(1)
    assert step(16)[0][0,0]*side > -.3
    cmd,mask=step(17)
    assert mask[0] and actors[0].exit_lane == side*1.52
    if mode!="clear":
        assert cmd[0,0]*side > -.3
        return
    assert cmd[0,0]*side < -.4 and cmd[0,2]*side < -.3
    assert step(18)[0][0,0]*side < -.4
    assert step(23)[0][0,0]*side > -.3
    # Recheck clearance even when a peer was far away on the first tick.
    assert step(33)[0][0,0]*side < -.4
    p[2,:2]=np.array([.18*side,-5.45])/8
    assert step(34)[0][0,0]*side > -.3


@pytest.mark.parametrize("recovering", [False, True])
def test_timeout_does_not_reverse_a_moving_bump_crossing(recovering):
    slots, actors, pose, step = setup_field()
    slots[0].cycle_v2.phase = CyclePhase.LEAVE
    actors[0].phase = "exit"
    actors[0].exit_lane = .4 if recovering else 1.52
    pose[0,:2] = np.array((1.52, -5.55))/8
    assert bool(step(0)[1][0]) == recovering
    pose[0,1] = -2.6/8
    pose[0,2:4] = (np.cos(.32), np.sin(.32))
    pose[0,5] = .8
    cmd, mask = step(48)
    assert bool(mask[0]) == recovering
    if recovering:
        assert cmd[0,1] > 0
    assert all(e["reason"] != "exit_retry" for e in actors[0].events)
    # Real loss of motion must still arm recovery on the very same bump.
    pose[0,5] = 0.
    assert step(65)[1][0]
    assert actors[0].events[-1]["reason"] == ("exit_retry" if recovering else "exit_stall")


@pytest.mark.parametrize("enabled,blocked,vy,kept", [
    (False, False, .403, False),
    (True, True, .403, False),
    (True, False, .024, False),
    (True, False, .403, True),
])
def test_apron_timeout_requires_aligned_progress_in_clear_lane(enabled,blocked,vy,kept):
    slots, actors, pose, step = setup_field(keep_crossing=enabled)
    slots[0].cycle_v2.phase = CyclePhase.LEAVE
    actors[0].phase = "exit"
    actors[0].exit_lane = -.4
    pose[0,:2] = np.array((-1.52, -5.55))/8
    pose[1,:2] = np.array((3., -1.))/8
    assert step(0)[0][0,1] > 0
    # Ferry 59, 123.0 s. The existing crossing is still on the home apron.
    pose[0,:2] = np.array((-1.5555, -4.6734))/8
    pose[0,4:6] = (.0273,vy)
    if blocked:
        pose[1,:2] = np.array((-1.52,-3.52))/8
    cmd, mask = step(45)
    assert mask[0]
    assert (actors[0].exit_lane < 0) == kept
    assert actors[0].events[-1]["reason"] == ("exit_progress" if kept else "exit_retry")
    if kept:
        assert cmd[0,1] > 0
        for t in range(46,61):
            assert step(t)[0][0,1] > 0
        assert len(actors[0].events)==2
        # A completely stuck chassis must still recover despite wheel speed.
        step(61)
        assert actors[0].events[-1]["reason"] == "exit_retry"


def test_lateral_approach_is_not_reversed_at_timeout():
    slots, actors, pose, step = setup_field()
    slots[0].cycle_v2.phase = CyclePhase.LEAVE
    actors[0].phase = "exit"
    actors[0].exit_lane = .34
    pose[0,:2] = np.array((.34, -5.54))/8
    assert step(0)[1][0]
    assert actors[0].exit_lane == 1.52
    # Match 15, tick 1597. The robot is still closing on the staging point.
    pose[0,:2] = np.array((1.2756, -5.5424))/8
    pose[1,:2] = np.array((1.50, -3.61))/8
    pose[2,:2] = np.array((2.68, 2.73))/8
    pose[0,4] = .15
    cmd, mask = step(45)
    assert mask[0] and cmd[0,0] > 0 and actors[0].exit_lane == 1.52
    assert len(actors[0].events) == 1


@pytest.mark.parametrize("mode", ["moving","slow","braking","blocked","off","reverse"])
def test_one_acceleration_sample_after_long_lateral_approach(mode):
    slots, actors, pose, step = setup_field(keep_crossing=True,crossing_grace=mode!="off")
    slots[0].cycle_v2.phase = CyclePhase.LEAVE
    actors[0].phase,actors[0].exit_lane="exit",-.34
    pose[0,:2]=np.array((-.34,-5.54))/8
    pose[1,:2]=np.array((-1.64,-1.85))/8
    pose[2,:2]=np.array((2.,-7.31))/8
    step(0)
    assert actors[0].exit_lane==-1.52
    # Main 87. First forward command at 117.0 s after a long sideways drive.
    pose[0,:2]=np.array((-1.32,-5.536))/8
    pose[1,:2]=np.array((-1.64,-3.04))/8
    pose[0,4:6]=-.12,0.
    assert step(63)[0][0,1]>.5
    pose[0,:2]=np.array((-1.3668,-5.5366))/8
    pose[0,4:6]=-.118,{"braking":0.,"reverse":-.01}.get(mode,.023)
    if mode=="blocked": pose[1,:2]=np.array((-1.53,-4.1))/8
    cmd,mask=step(64)
    assert mask[0]
    if mode in ("off","braking","reverse","blocked"):
        assert actors[0].events[-1]["reason"]=="exit_retry"
        return
    assert cmd[0,1]>.5 and actors[0].events[-1]["reason"]=="exit_accel"
    if mode=="moving": pose[0,5]=.047
    cmd,mask=step(65)
    assert actors[0].events[-1]["reason"]==("exit_progress" if mode=="moving" else "exit_retry")


def test_only_enable_crossing_grace_at_the_planned_boundary(tmp_path):
    from scripts.rl.train_team import crossing_grace
    assert not crossing_grace(tmp_path,91)
    marker=tmp_path/"team_crossing_grace.json"
    marker.write_text('{"first_index":91,"version":1}')
    assert not crossing_grace(tmp_path,90)
    assert crossing_grace(tmp_path,91) and crossing_grace(tmp_path,99)
    marker.write_text('{"first_index":90,"version":1}')
    with pytest.raises(ValueError): crossing_grace(tmp_path,91)


def test_corner_brake_requires_post_clearance_and_a_scheduled_block(tmp_path):
    from types import SimpleNamespace
    from scripts.rl.train_team import corner_brake
    profile = SimpleNamespace(post_clearance=True)
    assert not corner_brake(tmp_path, 123, profile)
    marker = tmp_path / "team_corner_brake.json"
    marker.write_text('{"first_index":123,"version":1}')
    assert not corner_brake(tmp_path, 122, profile)
    assert not corner_brake(tmp_path, 123, None)
    assert not corner_brake(tmp_path, 123, SimpleNamespace(post_clearance=False))
    assert corner_brake(tmp_path, 123, profile)
    assert corner_brake(tmp_path, 124, profile)
    marker.write_text('{"first_index":124,"version":1}')
    with pytest.raises(ValueError):
        corner_brake(tmp_path, 124, profile)
