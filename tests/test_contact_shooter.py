"""CPU checks for the physical launcher's aim and motor commands."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from frc_rebuilt.calibrated_controls import CalibratedRobotControl
from frc_rebuilt.competition_robot import HUB_TARGETS, CompetitionRobotController
from frc_rebuilt.rollers import HOOD_ZERO_DEG, MAX_SURFACE_MPS, ROLLERS, motor_targets


def _aim(distance, velocity=(0.0, 0.0)):
    return CalibratedRobotControl().solve_contact_shot(
        np.zeros(2), np.asarray(velocity), np.array([distance, 0.0])
    )


def test_contact_table_bounds_and_close_range_mechanical_stop():
    near, mid, far = (_aim(d) for d in (1.4, 2.1, 5.7))
    assert not any(s.clamped for s in (near, mid, far))
    assert _aim(1.39).clamped and _aim(5.71).clamped
    assert near.pitch_deg == mid.pitch_deg == HOOD_ZERO_DEG
    assert far.pitch_deg < mid.pitch_deg
    assert 0 < near.exit_speed_mps < mid.exit_speed_mps < far.exit_speed_mps
    assert abs(mid.chassis_yaw_rad) == pytest.approx(math.pi)


@pytest.mark.parametrize("distance", [1.4, 2.23, 3.75, 5.7])
def test_reported_rps_matches_drum_and_opposite_hood_surface_speed(distance):
    shot = _aim(distance)
    targets, angle = motor_targets(
        intake=False, feed=False, exit_mps=shot.exit_speed_mps, pitch_deg=shot.pitch_deg
    )
    assert math.radians(-45.0) <= angle <= 0.0
    assert targets["roller_launch_rear"] == pytest.approx(-math.tau * shot.motor_target_rps)
    surfaces = [targets[r.joint] * r.radius for r in ROLLERS if r.group == "launch"]
    assert 0 < -surfaces[0] <= MAX_SURFACE_MPS
    assert surfaces[1:] == pytest.approx([-surfaces[0], -surfaces[0]])


def test_motion_lead_compensates_lateral_drift_but_ignores_recoil():
    stationary = _aim(3.0)
    assert _aim(3.0, (0.0, 0.03)) == stationary
    left, right = (_aim(3.0, (0.0, v)) for v in (0.45, -0.45))
    assert left.shot_yaw_rad < 0 < right.shot_yaw_rad
    assert left.shot_yaw_rad == pytest.approx(-right.shot_yaw_rad)
    assert left.distance_m == 3.0
    assert _aim(3.0, (0.4, 0.0)).exit_speed_mps < stationary.exit_speed_mps
    assert _aim(5.5, (-0.6, 0.0)).clamped


@pytest.fixture
def shooter():
    """Two chambered balls, a stationary blue robot, adjustable axle sensors."""
    c = CompetitionRobotController()
    origin = np.array([3.5, HUB_TARGETS["blue"][1], 0.0])
    c.chassis_pose = lambda: (origin, np.array([1.0, 0.0, 0.0, 0.0]))
    c.chassis_yaw = lambda: 0.0
    c.chassis_velocity = lambda: (np.zeros(3), 0.0)
    balls = origin + np.array([[-0.31, -0.08, 0.44], [-0.31, 0.08, 0.44]])
    fuel = SimpleNamespace(get_world_poses=lambda: (balls, None))
    c.sync_magazine(fuel)
    c._motor_indices = {
        name: i for i, name in enumerate([r.joint for r in ROLLERS] + ["hood_pitch"])
    }
    velocity = np.zeros(len(c._motor_indices))
    position = np.zeros_like(velocity)
    c.articulation = SimpleNamespace(
        get_joint_velocities=lambda: velocity,
        get_joint_positions=lambda: position,
    )
    # No Isaac motor writes. Measurements change only when the test requests it.
    c._command_rollers = lambda: None

    def at_speed():
        sp = c.solve_auto_aim("blue")["setpoint"]
        targets, hood = motor_targets(
            intake=False, feed=True, exit_mps=sp.exit_speed_mps, pitch_deg=sp.pitch_deg
        )
        for name, speed in targets.items():
            velocity[c._motor_indices[name]] = speed
        position[c._motor_indices["hood_pitch"]] = hood

    def tick(k, fire_mode="score"):
        c.sync_magazine(fuel)
        return c.update(fuel, k / 30.0, "blue", allow_drive=False, fire_mode=fire_mode)

    return SimpleNamespace(
        c=c, tick=tick, at_speed=at_speed, balls=balls, velocity=velocity, position=position
    )


def test_compact_interlock_applies_to_policy_and_motor_commands(shooter):
    c = shooter.c
    assert c.solve_auto_aim("blue")["valid"]
    c.container_extension = 0.0
    assert not c.solve_auto_aim("blue")["valid"]
    c.state_machine.press_hold()
    assert shooter.tick(0)["state"] == "BLOCKED"
    assert not shooter.tick(1)["feeding"] and c._wheel_mps == 0.0


def test_idle_flywheel_matches_range_and_release_brakes_only_the_feeder(shooter):
    c = shooter.c
    c.state_machine.auto_align = False
    shooter.at_speed()
    standby = shooter.tick(0)
    rps = standby["flywheel_command_rps"]
    assert rps > 0 and rps == pytest.approx(standby["solution"]["motor_target_rps"])
    assert not standby["feeding"] and not standby["should_feed"]
    c.state_machine.press_hold()
    assert not shooter.tick(1)["feeding"]
    assert shooter.tick(2)["feeding"]
    c.state_machine.release_hold()
    for k in range(3, 15):
        status = shooter.tick(k)
        assert not status["feeding"] and not status["clearing_bridge"]
        assert status["flywheel_command_rps"] == pytest.approx(rps)
        targets, _ = motor_targets(
            intake=False, feed=c._feed, exit_mps=c._wheel_mps, pitch_deg=c._pitch_deg
        )
        assert all(targets[r.joint] == 0 for r in ROLLERS if r.group in ("feed", "bed"))
        assert all(targets[r.joint] != 0 for r in ROLLERS if r.group == "launch")
    assert c.shots_fired == 0


@pytest.mark.parametrize("block", ["empty", "tilted"])
def test_blocked_shot_keeps_flywheel_running_and_feed_off(shooter, block):
    c = shooter.c
    if block == "empty":
        shooter.balls[:, 2] = 0.075
    else:
        origin, _ = c.chassis_pose()
        half = math.radians(8.0) / 2
        c.chassis_pose = lambda: (origin, np.array([math.cos(half), 0.0, math.sin(half), 0.0]))
        assert not c.solve_auto_aim("blue")["valid"]
    shooter.at_speed()
    c.state_machine.press_hold()
    for k in range(4):
        status = shooter.tick(k)
        assert status["state"] == "BLOCKED"
        assert not status["feeding"] and not status["should_feed"]
        assert status["flywheel_command_rps"] > 0
    assert bool(c.magazine) == (block == "tilted")


def test_refused_ferry_uses_hub_standby_speed_without_borrowing_shot_permission(shooter):
    c = shooter.c
    shooter.at_speed()
    hub = c.solve_auto_aim("blue")
    assert hub["valid"]
    c.state_machine.press_hold()
    for k in range(4):
        status = shooter.tick(k, fire_mode="ferry")
        assert status["state"] == "BLOCKED" and not status["feeding"]
        assert status["solution"]["mode"] == "ferry"
        assert c.last_aim_solution is status["solution"]
        assert not status["solution"]["valid"]
        assert status["flywheel_command_rps"] == pytest.approx(hub["motor_target_rps"])


def test_hub_wheels_spin_while_turning_and_feeder_waits_for_hood(shooter):
    c = shooter.c
    c.state_machine.press_hold()
    c.chassis_yaw = lambda: 0.3
    assert c.solve_auto_aim("blue")["valid"]  # RL must be allowed to start turning.
    assert not shooter.tick(0)["feeding"] and c._wheel_mps > 0.0
    shooter.at_speed()
    turning = shooter.tick(1)
    assert turning["state"] == "TURNING" and not turning["feeding"]
    assert c._wheel_mps > 0.0
    c.chassis_yaw = lambda: 0.0
    assert not shooter.tick(2)["feeding"] and c._wheel_mps > 0.0
    shooter.position[c._motor_indices["hood_pitch"]] -= math.radians(2.0)
    assert not shooter.tick(3)["feeding"]
    shooter.at_speed()
    assert shooter.tick(4)["feeding"]
    assert c.shots_fired == 0


@pytest.mark.parametrize(
    "yaw_deg,rate_dps,speed_mps",
    [
        (0.26, 0.0, 0.0),
        (-0.26, 0.0, 0.0),
        (0.0, -2.01, 0.0),
        (0.0, 0.0, 0.091),
        # Instantaneous yaw and yaw rate pass separately, but the projected
        # error over the next 100 ms exceeds 0.30 degrees in either direction.
        (0.20, 2.0, 0.0),
        (0.20, -2.0, 0.0),
    ],
)
def test_one_bad_sample_stops_hub_feed_and_requires_two_good_ticks(
    shooter, yaw_deg, rate_dps, speed_mps
):
    c = shooter.c
    c.state_machine.set_continuous(True)
    shooter.at_speed()
    assert not shooter.tick(0)["feeding"] and c._wheel_mps > 0.0
    assert shooter.tick(1)["feeding"]
    c.chassis_yaw = lambda: math.radians(yaw_deg)
    c.chassis_velocity = lambda: (np.array([speed_mps, 0.0, 0.0]), math.radians(rate_dps))
    shooter.at_speed()
    assert not shooter.tick(2)["feeding"]
    # Do not brake into an already compressed ball while still on target.
    assert c._wheel_mps > 0.

    c.chassis_yaw = lambda: math.radians(0.14)
    c.chassis_velocity = lambda: (np.zeros(3), math.radians(1.5))
    # Repeated policy feasibility queries must not advance the physical gate.
    for _ in range(3):
        assert c.solve_auto_aim("blue")["valid"]
    shooter.at_speed()
    assert not shooter.tick(3)["feeding"] and c._wheel_mps > 0.0
    assert shooter.tick(4)["feeding"]


@pytest.mark.parametrize("interrupt", ["release", "estop", "reset"])
def test_trigger_interrupt_clears_alignment_history(shooter, interrupt):
    c = shooter.c
    c.state_machine.press_hold()
    shooter.at_speed()
    shooter.tick(0)
    assert shooter.tick(1)["feeding"]
    if interrupt == "release":
        c.state_machine.release_hold()
    elif interrupt == "estop":
        c.state_machine.set_emergency_stop(True)
    else:
        c.reset_match_state()
        assert not c._feed and c._wheel_mps == 0.0
    status = shooter.tick(2)
    assert not status["feeding"] and not status["aim_locked"]
    if interrupt == "estop":
        assert c._wheel_mps == 0.0 and status["flywheel_command_rps"] == 0.0
    else:
        assert c._wheel_mps > 0.0 and status["flywheel_command_rps"] > 0.0
    c.state_machine.set_emergency_stop(False)
    c.state_machine.press_hold()
    assert not shooter.tick(3)["feeding"] and c._wheel_mps > 0.0
    assert shooter.tick(4)["feeding"]


@pytest.mark.parametrize("name", ["roller_launch_rear", "roller_launch_front", "roller_launch_top"])
def test_speed_droop_pauses_feed_and_requires_recovery(shooter, name):
    c = shooter.c
    c.state_machine.set_continuous(True)
    shooter.tick(0)
    shooter.at_speed()
    assert shooter.tick(1)["feeding"]
    index = c._motor_indices[name]
    target = shooter.velocity[index]
    shooter.velocity[index] = target * 0.94
    assert shooter.tick(2)["feeding"]
    shooter.velocity[index] = target * 0.5
    assert not shooter.tick(3)["feeding"] and c._wheel_mps > 0.0
    shooter.velocity[index] = target * 0.94
    assert not shooter.tick(4)["feeding"]
    shooter.at_speed()
    assert shooter.tick(5)["feeding"]


def test_bridge_clear_pulses_only_upstream_rollers_without_inventing_an_exit(shooter):
    c = shooter.c
    c.state_machine.press_hold()
    shooter.at_speed()
    shooter.tick(0)
    pulses = []
    for k in range(1, 15):
        status = shooter.tick(k)
        assert status["feeding"] and not status["fired_indices"]
        if status["clearing_bridge"]:
            pulses.append(k)
    assert pulses == [9, 10, 11, 12]
    args = {"intake": True, "feed": True, "score_feed": True, "exit_mps": 7.0, "pitch_deg": 65.0}
    normal, _ = motor_targets(**args)
    clearing, _ = motor_targets(**args, clear_bridge=True)
    for r in ROLLERS:
        if r.group == "bed" or r.name in ("inner", "crest", "scoop"):
            assert clearing[r.joint] * normal[r.joint] < 0.0
        else:
            assert clearing[r.joint] == normal[r.joint]
    assert clearing["roller_kicker"] > 0.0


def _last_ball(shooter):
    c=shooter.c
    origin,_=c.chassis_pose()
    shooter.balls[:]=origin+np.array([[-.30,-.035,.353],[1.,0.,.08]])
    c.throat_retry_enabled=True
    c.state_machine.press_hold()
    shooter.at_speed()
    shooter.tick(0)


def test_one_short_authorized_reverse_per_continuous_throat_stall(shooter):
    _last_ball(shooter)
    c=shooter.c
    reverse=[]
    for k in range(1,88):
        state=shooter.tick(k)
        assert state["feeding"] and not state["fired_indices"]
        if state["clearing_throat"]:
            assert state["clearing_bridge"] and state["aim_locked"]
            reverse.append(k)
    assert reverse==[25,26,27]
    assert c.throat_pulses==1 and c.magazine==[0] and c.shots_fired==0
    # Geometry still owns the release. A later normal outward crossing
    # must be counted exactly once, independent of the retry history.
    shooter.balls[0,2]=.63
    assert shooter.tick(88)["fired_indices"]==[0]
    assert not shooter.tick(89)["fired_indices"] and c.shots_fired==1


@pytest.mark.parametrize("reason",["disabled","upstream","extra","replaced","release",
                                    "lost_lock","compact","emergency","flywheel","ferry"])
def test_throat_pulse_requires_unbroken_permit_and_same_last_ball(shooter,reason):
    _last_ball(shooter)
    c=shooter.c
    if reason=="disabled": c.throat_retry_enabled=False
    for tick in range(1,25):
        assert not shooter.tick(tick)["clearing_throat"]
    origin,_=c.chassis_pose()
    if reason=="upstream": shooter.balls[0]=origin+[.28,-.02,.22]
    if reason=="extra": shooter.balls[1]=origin+[.1,.02,.31]
    if reason=="replaced": shooter.balls[:]=shooter.balls[::-1].copy()
    if reason=="release": c.state_machine.release_hold()
    if reason=="lost_lock": c.chassis_yaw=lambda:.7
    if reason=="compact": c.container_extension=0.
    if reason=="emergency": c.state_machine.set_emergency_stop(True)
    if reason=="flywheel": shooter.velocity[:]=0.
    for tick in range(25,30):
        assert not shooter.tick(tick,"ferry" if reason=="ferry" else "score")["clearing_throat"]
    assert c.throat_pulses==0


def test_cancelling_authorization_stops_an_active_throat_retry(shooter):
    _last_ball(shooter)
    for k in range(1,26):
        state=shooter.tick(k)
    assert state["clearing_throat"]
    shooter.c.state_machine.release_hold()
    state=shooter.tick(26)
    assert not state["feeding"] and not state["clearing_throat"]
    assert shooter.c._feed_positions()==(0.,0.)
    shooter.c.reset_match_state()
    assert not shooter.c.throat_retry_enabled and shooter.c.throat_pulses==0


def test_throat_reverse_is_limited_to_guides_and_kicker():
    args=dict(feed=True,score_feed=True,exit_mps=7.,pitch_deg=70.,intake=False,
              clear_bridge=True,load=1)
    normal,angle=motor_targets(**args)
    reverse,rev_angle=motor_targets(**args,clear_throat=True)
    assert angle==rev_angle
    for r in ROLLERS:
        if r.group=="feed":
            assert reverse[r.joint]*normal[r.joint]<0.
            assert abs(reverse[r.joint]*r.radius)==pytest.approx(.75)
        else:
            assert reverse[r.joint]==normal[r.joint]
    for changed in (dict(feed=False),dict(score_feed=False),dict(load=2),dict(load=0)):
        config={**args,**changed}
        assert motor_targets(**config,clear_throat=True)==motor_targets(**config)


def test_retry_schedule_cannot_start_partway_through_a_block(tmp_path):
    from scripts.rl.train_team import throat_retry
    assert not throat_retry(tmp_path,99)
    path=tmp_path/"team_throat_retry.json"
    path.write_text('{"first_index":99,"version":1}')
    assert not throat_retry(tmp_path,98)
    assert throat_retry(tmp_path,99) and throat_retry(tmp_path,106)
    path.write_text('{"first_index":100,"version":1}')
    with pytest.raises(ValueError): throat_retry(tmp_path,100)


def test_pending_fold_can_unload_a_high_bridge_with_field_pickup_off(shooter):
    c = shooter.c
    origin, _ = c.chassis_pose()
    shooter.balls[:] = origin + [[-.0758, .0025, .5724], [.3933, -.1556, .2723]]
    c.set_storage_extended(False)
    shooter.at_speed()
    shooter.tick(0)
    c.step_mechanisms()
    assert c.mechanism_phase == "FEEDER_STAGING" and c.intake_deployed
    c.state_machine.press_hold()
    for tick in range(1, 15):
        state = shooter.tick(tick)
        if not state["feeding"]:
            continue
        assert not c.intake_running and not c.intake_on
        targets, _ = motor_targets(
            intake=False, feed=True, exit_mps=7., pitch_deg=70., score_feed=True,
            clear_bridge=state["clearing_bridge"],
        )
        assert all(targets["roller_" + name] == 0 for name in ("pickup", "outer", "scoop"))
        assert targets["roller_transfer"] > 0
        for name in ("crest", "inner"):
            assert (targets["roller_" + name] > 0 if state["clearing_bridge"]
                    else targets["roller_" + name] < 0)
    assert c._feed_ticks >= 12


@pytest.mark.parametrize("overrides", [
    {"feed": False}, {"score_feed": False}, {"intake_deployed": False},
])
def test_internal_transfer_brakes_without_deployed_score_feed(overrides):
    args = dict(intake=False, feed=True, score_feed=True, clear_bridge=True,
                exit_mps=7., pitch_deg=70.)
    targets, _ = motor_targets(**{**args, **overrides})
    assert all(targets[r.joint] == 0 for r in ROLLERS if r.group in ("transfer", "intake"))


def test_gate_and_tilt_follow_permissions_even_when_flywheel_stays_live(shooter):
    c = shooter.c
    shooter.at_speed()
    shooter.tick(0)
    assert c._wheel_mps > 0 and c._feed_positions() == (0., 0.)
    c.state_machine.press_hold()
    assert not shooter.tick(1)["feeding"]
    assert c._feed_positions() == (0., 0.)
    assert shooter.tick(2)["feeding"]
    gate, tilt = c._feed_positions()
    assert gate > .05 and tilt < 0.
    c.state_machine.release_hold()
    shooter.tick(3)
    assert c._wheel_mps > 0 and c._feed_positions() == (0., 0.)
    c.reset_match_state()
    assert c._feed_positions() == (0., 0.)


def test_gate_closes_the_passage_without_touching_preloads_or_open_shot():
    from frc_rebuilt import rollers
    from frc_rebuilt.competition_robot import FEEDER_READY_LOCAL
    from frc_rebuilt.rules import FUEL_RADIUS_M

    gate = np.array(rollers.GATE_CENTER)[[0, 2]]
    clearance = FUEL_RADIUS_M + rollers.GATE_RADIUS
    assert np.linalg.norm(FEEDER_READY_LOCAL[:, [0, 2]] - gate, axis=1).min() > clearance
    assert abs(-.30 - gate[0]) < clearance
    assert abs(-.30 - gate[0] - rollers.GATE_STROKE) > clearance
    assert gate[1] - clearance < rollers.DRUM_Z - rollers.DRUM_RADIUS - FUEL_RADIUS_M


def test_fold_waits_for_measured_bed_clearance_even_after_last_exit(shooter):
    c = shooter.c
    c._motor_indices["bed_tilt"] = 0
    c._feed = True
    c.set_storage_extended(False)
    assert c._feed_positions()[1] == 0.
    c.compact_feeder_ready = True
    shooter.position[0] = math.radians(-8.)
    c.step_mechanisms()
    assert c.intake_extension == 1. and c.mechanism_phase == "FEEDER_STAGING"
    shooter.position[0] = 0.
    c.step_mechanisms()
    assert c.intake_extension < 1.


def test_stalled_last_pickup_can_clear_without_opening_empty_throat(shooter):
    c = shooter.c
    c.intake_on = True
    c.state_machine.press_hold()
    origin, _ = c.chassis_pose()
    shooter.balls[:] = origin + [[.3928, .19, .196], [.8, .2, .075]]
    shooter.at_speed()
    pulses = []
    for k in range(14):
        state = shooter.tick(k)
        assert c.intake_transit and not c.magazine
        assert not state["feeding"] and c._feed_positions() == (0., 0.)
        if state["clearing_pickup"]:
            pulses.append(k)
    assert pulses == [8, 9, 10, 11]
    c.state_machine.release_hold()
    assert not shooter.tick(14)["clearing_pickup"]
    args = dict(intake=True, feed=False, exit_mps=6., pitch_deg=71.)
    normal, _ = motor_targets(**args)
    pulse, _ = motor_targets(**args, clear_pickup=True)
    for r in ROLLERS:
        if r.name in ("inner", "crest", "scoop"):
            assert pulse[r.joint] == -normal[r.joint]
        else:
            assert pulse[r.joint] == normal[r.joint]


@pytest.mark.parametrize("stored", [False, True])
def test_auto_fold_retry_pulses_only_the_intake_without_fire(shooter, stored):
    c = shooter.c
    c.intake_on = True
    c.pickup_clear_request = True
    origin, _ = c.chassis_pose()
    shooter.balls[:] = origin + [[.3928, .19, .196], [-.14, .1, .24] if stored else [.8, .2, .075]]
    c.allow_loaded_clear = stored
    shooter.at_speed()
    pulses = []
    for k in range(14):
        state = shooter.tick(k)
        assert not c.state_machine.wants_fire and not state["feeding"]
        assert c._feed_positions() == (0., 0.) and not c.compact_feeder_ready
        if state["clearing_pickup"]:
            pulses.append(k)
    assert pulses == [8,9,10,11]
    assert len(c.magazine) == int(stored)
    c.pickup_clear_request = False
    assert not shooter.tick(14)["clearing_pickup"]


@pytest.mark.parametrize("stored", [1, 2])
def test_fold_stages_a_retained_crest_ball_until_the_front_is_clear(shooter, stored):
    c = shooter.c
    origin, _ = c.chassis_pose()
    shooter.balls[:] = origin + [[.36, .1, .33], [-.10, -.1, .32] if stored == 2 else [.8, .2, .075]]
    c.allow_loaded_clear = True
    shooter.tick(0)
    assert not c._stage_for_fold and not c.compact_feeder_ready
    c.set_storage_extended(False)
    c.step_mechanisms()
    assert c.mechanism_phase == "FEEDER_STAGING" and c._stage_for_fold
    assert not c.intake_running and not c._feed and c._feed_positions() == (0., 0.)
    args = dict(intake=False, feed=False, exit_mps=6., pitch_deg=71., load=stored)
    idle, _ = motor_targets(**args)
    targets, _ = motor_targets(**args, stage_for_fold=c._stage_for_fold)
    for r in ROLLERS:
        if r.group in ("transfer", "bed"):
            assert 0 < targets[r.joint] * r.radius / r.surface_mps < 1
        else:
            assert targets[r.joint] == idle[r.joint]
    shooter.balls[0] = origin + [.035, .1, .33]
    shooter.tick(1)
    assert c.compact_feeder_ready and not c._stage_for_fold and len(c.magazine) == stored
    c.step_mechanisms()
    assert c.intake_extension < 1. and not c.shots_fired


@pytest.mark.parametrize("block", ["legacy", "fire", "feed", "estop", "folding", "rear", "pickup", "packed"])
def test_fold_staging_interlocks(shooter, block):
    c = shooter.c
    origin, _ = c.chassis_pose()
    shooter.balls[0] = origin + [.36, .1, .33]
    if block == "rear":
        shooter.balls[0] = origin + [-.12, .1, .33]
    if block == "pickup":
        shooter.balls[1] = origin + [.39, -.1, .19]
    c.allow_loaded_clear = block != "legacy"
    c.set_storage_extended(False)
    shooter.tick(0)
    if block == "fire":
        c.state_machine.press_hold()
    elif block == "feed":
        c._feed = True
    elif block == "estop":
        c.state_machine.set_emergency_stop(True)
    elif block == "folding":
        c.intake_extension = .8
    elif block == "packed":
        third = np.vstack((shooter.balls, origin + [.14, .1, .33]))
        c.sync_magazine(SimpleNamespace(get_world_poses=lambda: (third, None)))
        assert len(c.magazine) == 3
    assert not c.compact_feeder_ready and not c._stage_for_fold


def test_single_waits_for_physical_exit_then_stops_feeding_with_ammo_left(shooter):
    c = shooter.c
    c.state_machine.request_single()
    shooter.tick(0)
    c.state_machine.auto_align = False
    assert not shooter.tick(1)["feeding"] and c.state_machine.wants_fire
    shooter.at_speed()
    assert shooter.tick(2)["feeding"] and c.state_machine.wants_fire
    assert c.shots_fired == 0
    shooter.balls[0, 2] = 0.68
    status = shooter.tick(3)
    assert status["fired_indices"] == [0] and status["fired_modes"] == ["score"]
    assert not status["feeding"] and not c.state_machine.wants_fire
    assert c.magazine == [1] and c._wheel_mps > 0.0
    assert not shooter.tick(4)["fired_indices"] and c.shots_fired == 1


@pytest.mark.parametrize("roll", [-3.0, 3.0])
def test_shallow_roll_correction_points_the_launch_ray_at_the_hub(shooter, roll):
    from frc_rebuilt.robot_model import quat_wxyz_to_matrix

    c = shooter.c
    origin, _ = c.chassis_pose()
    level = c.solve_auto_aim("blue")
    angle = math.radians(roll) / 2
    q = np.array([math.cos(angle), math.sin(angle), 0.0, 0.0])
    c.chassis_pose = lambda: (origin, q)
    aimed = c.solve_auto_aim("blue")
    assert aimed["valid"]
    local_yaw = aimed["desired_yaw_rad"] + c.control.mount_yaw_rad
    pitch = math.radians(aimed["pitch_deg"])
    velocity = quat_wxyz_to_matrix(q) @ (
        math.cos(local_yaw) * math.cos(pitch),
        math.sin(local_yaw) * math.cos(pitch),
        math.sin(pitch),
    )
    pitch0 = math.radians(level["pitch_deg"])
    assert velocity == pytest.approx([-math.cos(pitch0), 0.0, math.sin(pitch0)], abs=1e-6)


def test_pitch_correction_keeps_hood_stop_and_ramp_interlock(shooter):
    c = shooter.c
    origin, _ = c.chassis_pose()
    level = c.solve_auto_aim("blue")

    def pitched(deg):
        a = math.radians(deg) / 2
        c.chassis_pose = lambda: (origin, np.array([math.cos(a), 0.0, math.sin(a), 0.0]))
        return c.solve_auto_aim("blue")

    assert pitched(2.0)["pitch_deg"] == pytest.approx(level["pitch_deg"] - 2.0, abs=1e-5)
    assert pitched(-6.0)["pitch_deg"] == HOOD_ZERO_DEG
    assert not pitched(8.0)["valid"]


def test_estop_in_mid_feed_disarms(shooter):
    c = shooter.c
    c.state_machine.press_hold()
    shooter.at_speed()
    shooter.tick(0)
    assert shooter.tick(1)["feeding"]
    c.state_machine.emergency_stop = True
    assert not shooter.tick(2)["feeding"] and c._wheel_mps == 0.0


def test_sustained_command_waits_for_an_exit_and_resets_on_release(shooter):
    c = shooter.c
    c.state_machine.press_hold()
    shooter.at_speed()
    initial = shooter.tick(0)["solution"]
    assert shooter.tick(1)["feeding"]
    for k in range(2, 7):
        assert not shooter.tick(k)["sustained_feed"]
    shooter.balls[0, 2] = 0.68
    assert shooter.tick(7)["fired_indices"] == [0]
    for k in [8, 9]:
        assert not shooter.tick(k)["sustained_feed"]
        assert c.solve_auto_aim("blue")["speed_mps"] == initial["speed_mps"]
    flow = shooter.tick(10)
    assert flow["sustained_feed"] and flow["feeding"]
    assert flow["solution"]["speed_mps"] == pytest.approx(initial["speed_mps"] - 0.1)
    assert flow["solution"]["motor_target_rps"] < initial["motor_target_rps"]
    assert flow["solution"]["pitch_deg"] == initial["pitch_deg"]
    c.state_machine.release_hold()
    assert not shooter.tick(11)["sustained_feed"]
    c.state_machine.press_hold()
    assert shooter.tick(12)["solution"]["speed_mps"] == initial["speed_mps"]


def test_pitched_hood_limits_bed_speed_for_heavy_loads_only():
    def surface(load, pitch):
        speeds, _ = motor_targets(intake=True, feed=True, exit_mps=7., pitch_deg=pitch,
                                 score_feed=True, guide_mps=6.25, load=load)
        return {r.name: speeds[r.joint] * r.radius for r in ROLLERS}

    steady, packed = surface(32, 69.), surface(48, 69.)
    assert steady == surface(48, 71.)
    for r in ROLLERS:
        if r.group == "bed":
            assert steady[r.name] < surface(36, 69.)[r.name] < packed[r.name]
            assert packed[r.name] == pytest.approx(-3.29)
        else:
            assert packed[r.name] == steady[r.name]


def test_guide_and_kicker_speed_change_is_limited_to_sustained_hub_feed():
    args = {"intake": True, "exit_mps": 7.0, "pitch_deg": 65.0}
    normal, _ = motor_targets(**args, feed=True, score_feed=True)
    stream, _ = motor_targets(**args, feed=True, score_feed=True, guide_mps=6.25)
    clearing, _ = motor_targets(
        **args, feed=True, score_feed=True, guide_mps=6.25, clear_bridge=True
    )
    for r in ROLLERS:
        if r.group == "feed":
            assert abs(stream[r.joint] * r.radius) == pytest.approx(6.25)
            assert stream[r.joint] == pytest.approx(1.25 * normal[r.joint])
            assert clearing[r.joint] == stream[r.joint]
        elif r.group == "bed":
            assert abs(normal[r.joint] * r.radius) == pytest.approx(1.939, abs=.002)
            assert abs(stream[r.joint] * r.radius) == pytest.approx(6.087, abs=.002)
            assert abs(stream[r.joint] * r.radius) < 6.25
            assert clearing[r.joint] == pytest.approx(-.6 * stream[r.joint])
        elif r.group in ("intake", "transfer"):
            assert stream[r.joint] * r.radius == pytest.approx(1.85 * r.surface_mps)
            assert normal[r.joint] == stream[r.joint]
        else:
            assert stream[r.joint] == normal[r.joint]
    for feed, score_feed in [(False, True), (True, False)]:
        assert motor_targets(**args, feed=feed, score_feed=score_feed, guide_mps=6.25) == (
            motor_targets(**args, feed=feed, score_feed=score_feed)
        )


@pytest.mark.parametrize(
    "estop,wait,expected", [(True, 2, [0]), (True, 5, []), (False, 2, [0]), (False, 5, [0])]
)
def test_muzzle_tracking_times_out_only_after_wheel_shutdown(shooter, estop, wait, expected):
    c = shooter.c
    c.state_machine.press_hold()
    shooter.at_speed()
    shooter.tick(0)
    assert shooter.tick(1)["feeding"]
    c.state_machine.release_hold()
    c.state_machine.set_emergency_stop(estop)
    for k in range(2, 2 + wait):
        assert not shooter.tick(k)["feeding"]
        assert (c._wheel_mps == 0.0) == estop
    shooter.balls[0, 2] = 0.67
    state = shooter.tick(2 + wait)
    assert state["fired_indices"] == expected
    assert state["fired_modes"] == ["score"] * len(expected)
    assert not shooter.tick(3 + wait)["fired_indices"]


def test_tunnel_speed_tracks_compensated_range_and_the_stream():
    near, middle, long = (_aim(d) for d in (3.35, 3.425, 3.5))
    assert near.guide_mps == pytest.approx(5.0)
    assert middle.guide_mps == pytest.approx(5.625)
    assert long.guide_mps == pytest.approx(6.25)
    assert _aim(3.5, (0.2, 0.0)).guide_mps < long.guide_mps
    streamed = CalibratedRobotControl().solve_contact_shot(
        np.zeros(2), np.zeros(2), np.array([3.35, 0.0]), sustained=True
    )
    assert streamed.guide_mps == pytest.approx(6.25)
    assert streamed.exit_speed_mps == pytest.approx(near.exit_speed_mps - 0.2)


@pytest.mark.parametrize("reach,trim", [(3.15, .08), (3.4, .07), (4.4, .12)])
def test_loaded_feeder_speed_trim_applies_before_both_motor_targets(reach, trim):
    from frc_rebuilt.calibrated_controls import _CONTACT

    base = float(np.interp(reach, _CONTACT[:, 0], _CONTACT[:, 1]))
    cmd = CalibratedRobotControl()
    sp = cmd.solve_contact_shot([0., 0.], [0., 0.], [reach, 0.], sustained=True)
    assert sp.exit_speed_mps == pytest.approx(base - .20 - trim)
    assert sp.motor_target_rps == pytest.approx(sp.exit_speed_mps * 1.30 / (.0508 * math.tau))


def test_aim_loss_stops_feed_immediately_and_keeps_wheels_running(shooter):
    c = shooter.c
    c.state_machine.press_hold()
    shooter.at_speed()
    shooter.tick(0)
    assert shooter.tick(1)["feeding"]
    c.chassis_yaw = lambda: math.radians(.45)
    for k in range(2, 15):
        assert not shooter.tick(k)["feeding"] and c._wheel_mps > 0.
