from __future__ import annotations

import math

import numpy as np
import pytest

from frc_rebuilt.rollers import AXES, DRUM, HOOD_ANGLE, ROLLERS, motor_targets
from frc_rebuilt.rules import FUEL_RADIUS_M

from frc_rebuilt.competition_robot import (
    BLUE_TRENCH_ALLIANCE_EDGE_Y_M,
    BLUE_TRENCH_CLEAR_X_MAX_M,
    BLUE_TRENCH_CLEAR_X_MIN_M,
    BLUE_TRENCH_NEUTRAL_EDGE_Y_M,
    BLUE_TRENCH_START_TRANSLATION,
    BLUE_TRENCH_START_YAW_DEG,
    BUMPER_BOTTOM_M,
    BUMPER_BLUE_RGBA,
    BUMPER_CENTER_X_M,
    BUMPER_DEPTH_M,
    BUMPER_OUTER_HALF_M,
    BUMPER_TOP_M,
    CAMERA_ABLATION_NAMES,
    CAMERA_BASELINE_NAMES,
    CAMERA_HOUSING_COLLIDERS,
    CAMERA_RATE_HZ,
    CAMERA_RESOLUTION,
    CAMERA_RIG,
    CAMERA_RIG_REVISION,
    DRIVER_ACCEL_LIMIT_MPS2,
    DRIVER_CONTROL_DT_S,
    INTAKE_CENTER_LOCAL,
    CAD_VERTICAL_LOWER_M,
    FERRY_MAX_EXIT_SPEED_MPS,
    FERRY_AIM_TOLERANCE_DEG,
    FERRY_FIRE_MAX_SPEED_MPS,
    FERRY_FIRE_MAX_YAW_RATE_DPS,
    FERRY_MIN_EXIT_SPEED_MPS,
    FERRY_PITCH_DEG,
    FRONT_SIDE_POST_COLLIDERS,
    FEEDER_READY_LOCAL,
    FEEDER_TUNNEL_COLLIDERS,
    MUZZLE_LOCAL,
    ROBOT_ROOT_PATH,
    SHOOTER_CAGE_COLLIDERS,
    STORAGE_EXTENDED_POSITION,
    STORAGE_EXTENDED_TOP_M,
    STORAGE_LOWERED_POSITION,
    STORAGE_LOWERED_TOP_M,
    UPPER_SIDE_BOARD_COLLIDERS,
    FRC_PRELOAD_COUNT,
    CompetitionRobotController,
    camera_orientation_wxyz,
    _four_corner_soft_net_collision_blocks,
    NET_EXTENDED_CORNERS,
    _net_side_panels,
    _hopper_slots,
    _storage_curve_segments,
    storage_top_m,
)


class FakeFuel:
    def __init__(self, positions: np.ndarray):
        self.positions = np.asarray(positions, dtype=np.float32).copy()
        self.count = len(self.positions)
        self.linear = np.zeros_like(self.positions)
        self.angular = np.zeros_like(self.positions)

    def get_world_poses(self):
        orientations = np.tile(np.array([1, 0, 0, 0], np.float32), (self.count, 1))
        return self.positions.copy(), orientations

    def set_world_poses(self, positions, indices):
        self.positions[np.asarray(indices, dtype=int)] = np.asarray(positions)

    def set_linear_velocities(self, values, indices):
        self.linear[np.asarray(indices, dtype=int)] = np.asarray(values)

    def set_angular_velocities(self, values, indices):
        self.angular[np.asarray(indices, dtype=int)] = np.asarray(values)


def stationary_controller() -> CompetitionRobotController:
    controller = CompetitionRobotController()
    controller.chassis_pose = lambda: (
        np.array([0.0, 0.0, 0.0], np.float32),
        np.array([1.0, 0.0, 0.0, 0.0], np.float32),
    )
    controller.chassis_velocity = lambda: (np.zeros(3, np.float32), 0.0)
    return controller


def test_hopper_uses_only_frc_starting_preloads_not_a_software_capacity():
    slots = _hopper_slots()
    assert FRC_PRELOAD_COUNT == 8
    assert len(slots) == FRC_PRELOAD_COUNT
    distances = np.linalg.norm(slots[:, None, :] - slots[None, :, :], axis=2)
    distances += np.eye(len(slots), dtype=np.float32) * 10.0
    assert float(distances.min()) >= 0.150 - 1e-5


def test_2026_continuous_bumper_is_uniform_and_external():
    assert BUMPER_BOTTOM_M == pytest.approx(0.065)
    assert BUMPER_TOP_M == pytest.approx(5.75 * 0.0254)
    assert BUMPER_DEPTH_M == pytest.approx(0.062)
    # The STEP metal chassis is +/-0.357 m laterally; the pad lies outside it.
    assert BUMPER_OUTER_HALF_M - BUMPER_DEPTH_M > 0.357
    assert BUMPER_BLUE_RGBA[2] > BUMPER_BLUE_RGBA[0] * 10


def test_compact_start_pose_fits_beneath_blue_trench_and_faces_out():
    x, y, z = BLUE_TRENCH_START_TRANSLATION
    assert BLUE_TRENCH_START_YAW_DEG == pytest.approx(90.0)
    # +90 degrees maps the intake/nose (local +X) toward world +Y / neutral.
    nose_y = y + BUMPER_CENTER_X_M + BUMPER_OUTER_HALF_M
    rear_y = y + BUMPER_CENTER_X_M - BUMPER_OUTER_HALF_M
    assert nose_y <= BLUE_TRENCH_NEUTRAL_EDGE_Y_M
    # The reference setup keeps the complete nose behind the overhead beam
    # instead of aligning to the lower trench base.
    assert nose_y >= BLUE_TRENCH_NEUTRAL_EDGE_Y_M - 0.55
    assert rear_y < BLUE_TRENCH_ALLIANCE_EDGE_Y_M
    assert x - BUMPER_OUTER_HALF_M > BLUE_TRENCH_CLEAR_X_MIN_M
    assert x + BUMPER_OUTER_HALF_M < BLUE_TRENCH_CLEAR_X_MAX_M
    left_clearance = x - BUMPER_OUTER_HALF_M - BLUE_TRENCH_CLEAR_X_MIN_M
    right_clearance = BLUE_TRENCH_CLEAR_X_MAX_M - (x + BUMPER_OUTER_HALF_M)
    assert left_clearance > 0.18
    assert right_clearance > 0.18
    assert z + STORAGE_LOWERED_TOP_M < 0.591


def test_onboard_camera_rig_is_trench_safe_and_bumper_protected():
    assert CAMERA_RIG_REVISION == "roller_clearance_v1"
    assert CAMERA_RESOLUTION == (640, 360)
    assert CAMERA_RATE_HZ == 10
    assert CAMERA_BASELINE_NAMES == ("intake", "shooter", "navigation")
    assert CAMERA_ABLATION_NAMES == ("intake", "shooter", "navigation")
    assert len(CAMERA_HOUSING_COLLIDERS) == 4
    for name, spec in CAMERA_RIG.items():
        center = np.asarray(spec["housing_center"], dtype=np.float64)
        half = np.asarray(spec["housing_half_extents"], dtype=np.float64)
        lower = center - half
        upper = center + half
        assert str(spec["parent_path"]).startswith(ROBOT_ROOT_PATH), name
        # Moving camera housings are specified in their link-local frames.
        assert np.all(half > 0.0), name
        assert np.all(upper > lower), name
        # Existing compact CAD, not a camera, remains the height constraint.
        assert float(spec["compact_top_m"]) < 0.533, name

    # The fixed navigation housing remains inside the bumper footprint.
    navigation = CAMERA_RIG["navigation"]
    center = np.asarray(navigation["housing_center"], dtype=np.float64)
    half = np.asarray(navigation["housing_half_extents"], dtype=np.float64)
    lower, upper = center - half, center + half
    assert upper[0] <= BUMPER_CENTER_X_M + BUMPER_OUTER_HALF_M
    assert lower[0] >= BUMPER_CENTER_X_M - BUMPER_OUTER_HALF_M
    assert upper[1] <= BUMPER_OUTER_HALF_M
    assert lower[1] >= -BUMPER_OUTER_HALF_M


def test_camera_housings_stay_out_of_the_roller_nips():
    intake = CAMERA_RIG["intake"]
    assert intake["parent_path"] == f"{ROBOT_ROOT_PATH}/CADMechanisms/HorizontalExtension"
    assert intake["position"] == pytest.approx((.548, 0., .435))
    assert intake["direction"] == pytest.approx((1., 0., -.66))
    assert intake["hfov_deg"] == pytest.approx(110.0)

    # Center paths through both roller pairs must clear the actual housings.
    for name, center in (("intake", [.395, 0., .240]), ("shooter", MUZZLE_LOCAL)):
        spec = CAMERA_RIG[name]
        gap = np.abs(np.asarray(spec["housing_center"]) - center) - spec["housing_half_extents"]
        assert np.linalg.norm(np.maximum(gap, 0)) > FUEL_RADIUS_M
    shooter = CAMERA_RIG["shooter"]
    navigation = CAMERA_RIG["navigation"]
    assert shooter["position"] == pytest.approx((-.527, .346, .530))
    assert shooter["direction"] == pytest.approx((-1., -.12, .25))
    assert navigation["position"] == pytest.approx((-0.050, 0.430, 0.480))
    assert navigation["direction"] == pytest.approx((0.0, 1.0, -0.100))


def test_camera_quaternions_point_usd_minus_z_along_requested_direction():
    for spec in CAMERA_RIG.values():
        quat = camera_orientation_wxyz(spec["direction"])
        assert float(np.linalg.norm(quat)) == pytest.approx(1.0)
        w, x, y, z = [float(value) for value in quat]
        rotation = np.asarray(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ]
        )
        requested = np.asarray(spec["direction"], dtype=np.float64)
        requested /= np.linalg.norm(requested)
        actual = rotation @ np.asarray([0.0, 0.0, -1.0])
        assert actual == pytest.approx(requested, abs=1e-6)


def test_weidai_square_rectangle_motion_couples_net_and_intake():
    controller = stationary_controller()
    assert controller.intake_deployed


def test_storage_mode_sets_intake_once_but_manual_override_remains():
    controller = stationary_controller()
    controller.set_storage_extended(False)
    assert not controller.intake_on
    controller.set_storage_extended(True)
    assert controller.intake_on
    controller.intake_on = False
    controller.set_storage_extended(True)
    assert not controller.intake_on
    controller.set_storage_extended(False)
    assert not controller.intake_on
    assert storage_top_m(STORAGE_EXTENDED_POSITION) == pytest.approx(STORAGE_EXTENDED_TOP_M)
    controller.set_storage_extended(False)
    for _ in range(90):
        controller.step_mechanisms(1 / 30)
    assert controller.storage_position == pytest.approx(STORAGE_LOWERED_POSITION)
    assert controller.storage_top == pytest.approx(STORAGE_LOWERED_TOP_M)
    assert controller.storage_top < 22.25 * 0.0254
    assert not controller.intake_deployed
    controller.set_storage_extended(True)
    for _ in range(90):
        controller.step_mechanisms(1 / 30)
    assert controller.storage_position == pytest.approx(STORAGE_EXTENDED_POSITION)
    assert controller.intake_deployed


def test_compact_program_retracts_intake_before_lowering_containers():
    controller = stationary_controller()
    controller.set_storage_extended(False)
    controller.step_mechanisms(1 / 30)
    assert controller.mechanism_phase == "INTAKE_RETRACTING"
    assert controller.intake_extension < 1.0
    assert controller.container_extension == pytest.approx(1.0)
    while controller.intake_extension > 0.0:
        previous_container = controller.container_extension
        controller.step_mechanisms(1 / 30)
        assert controller.container_extension == pytest.approx(previous_container)
    controller.step_mechanisms(1 / 30)
    assert controller.mechanism_phase == "CONTAINER_CLOSING"
    assert controller.container_extension < 1.0
    for _ in range(60):
        controller.step_mechanisms(1 / 30)
    assert controller.mechanism_phase == "COMPACT"
    assert controller.intake_extension == pytest.approx(0.0)
    assert controller.container_extension == pytest.approx(0.0)
    assert controller.storage_top < 22.25 * 0.0254

    controller.set_storage_extended(True)
    controller.step_mechanisms(1 / 30)
    assert controller.mechanism_phase == "CONTAINER_OPENING"
    assert controller.intake_extension == pytest.approx(0.0)


def test_reference_four_bar_raises_without_uniformly_scaling_the_frame():
    compact_side, _, compact_links, compact_t = _storage_curve_segments(
        STORAGE_LOWERED_POSITION
    )
    deployed_side, _, deployed_links, deployed_t = _storage_curve_segments(
        STORAGE_EXTENDED_POSITION
    )
    assert compact_t == pytest.approx(0.0)
    assert deployed_t == pytest.approx(1.0)
    # Same curve topology, but actual endpoints articulate independently.
    assert len(compact_side) == len(deployed_side)
    assert len(compact_links) == len(deployed_links) == 8
    compact_upper_z = compact_links[0][1][2]
    deployed_upper_z = deployed_links[0][1][2]
    assert deployed_upper_z - compact_upper_z > 0.30
    # Paired upper pivots remain close in height like a parallelogram carriage.
    assert abs(deployed_links[0][1][2] - deployed_links[1][1][2]) < 0.05


def test_net_contacts_follow_woven_roof_and_cover_the_observed_side_trap():
    from frc_rebuilt.rope_net import NET_SAG_M, NET_THICKNESS_M, rope_points

    points = rope_points(NET_EXTENDED_CORNERS)
    blocks = _four_corner_soft_net_collision_blocks(NET_EXTENDED_CORNERS)
    vertices = np.concatenate(blocks).reshape(-1, 3)
    at_center = np.linalg.norm(vertices[:, :2] - [.3446, .0], axis=1) < 1e-5
    mid = vertices[at_center, 2]
    assert mid.mean() == pytest.approx(.6275 - NET_SAG_M)
    assert np.ptp(mid) == pytest.approx(NET_THICKNESS_M, abs=1e-6)
    assert np.min(np.linalg.norm(points - [.3446, 0., mid.mean()], axis=1)) < .003
    for sign, panel in zip((-1, 1), _net_side_panels()):
        # Was wedged at (.253, .304, .566) between the lower side and roof.
        y = abs(panel[:, :, 1]).min()
        assert .304 < y < .304 + FUEL_RADIUS_M
        assert np.all(sign * panel[:, :, 1] > 0)
        assert panel[:, :, 0].min() < .253 < panel[:, :, 0].max()
        assert panel[:, :, 2].min() < .5 and panel[:, :, 2].max() >= .72


def test_reference_net_has_a_watertight_solid_collision_skin():
    blocks = _four_corner_soft_net_collision_blocks(NET_EXTENDED_CORNERS, resolution=6)
    assert len(blocks) == 36
    assert all(block.shape == (12, 3, 3) for block in blocks)
    # Every tile is a closed prism, not an infinitely thin visual triangle.
    for block in blocks:
        vertices = np.unique(np.round(block.reshape(-1, 3), 6), axis=0)
        assert len(vertices) == 8
        assert np.ptp(vertices[:, 2]) >= 0.018 - 1e-6


def test_braked_and_driven_axles():
    off, _ = motor_targets(intake=False, feed=False, exit_mps=0., pitch_deg=90)
    on, pitch = motor_targets(intake=True, feed=True, exit_mps=7., pitch_deg=70)
    assert not any(off.values())
    assert on["roller_pickup"] > 0 > on["roller_scoop"]
    assert on["roller_launch_front"] > 0 > on["roller_launch_rear"]
    assert on["roller_launch_front"] * .01905 == pytest.approx(-on["roller_launch_rear"] * .0508)
    assert pitch == pytest.approx(math.radians(-1))
    pickup, _ = motor_targets(intake=True, feed=False, exit_mps=0., pitch_deg=90)
    assert pickup["roller_bed_0"] == pickup["roller_bridge"] == 0.
    assert on["roller_bridge"] < 0.
    assert pickup["roller_kicker"] == 0.
    assert len(on) == len(ROLLERS)
    assert all(0 < r.torque_nm < 100 for r in ROLLERS)


def test_preload_anchors_limit_foam_compression_to_1_2_mm_at_reset():
    for roller in ROLLERS:
        center = np.array([roller.x, 0., roller.z])
        if roller.group == "launch" and roller.name != "launch_rear":
            center += DRUM
        gaps = np.linalg.norm((FEEDER_READY_LOCAL - center)[:, [0, 2]], axis=1)
        assert gaps.min() >= FUEL_RADIUS_M + roller.radius - .0012, roller.name


def test_hood_reconstructs_step_positions_and_uniform_squeeze():
    for name, part in (("launch_front", "Hood Roller _1_"), ("launch_top", "Hood Roller _2_")):
        r = next(r for r in ROLLERS if r.name == name)
        c, s = math.cos(HOOD_ANGLE), math.sin(HOOD_ANGLE)
        assert DRUM[0] + c*r.x - s*r.z == pytest.approx(AXES[part][0])
        assert DRUM[2] + s*r.x + c*r.z == pytest.approx(AXES[part][1])
        assert math.hypot(r.x, r.z) - .0508 - r.radius == pytest.approx(.132, abs=.0001)


def test_frozen_contact_never_conveys_fuel_or_generates_reward():
    c = stationary_controller()
    c.intake_on = True
    fuel = FakeFuel([INTAKE_CENTER_LOCAL])
    for _ in range(90):
        assert c.step_intake(fuel, set()) == 0
    assert set(c.intake_transit) == {0}
    assert not c.magazine
    assert np.array_equal(fuel.positions[0], INTAKE_CENTER_LOCAL)
    assert not fuel.linear.any() and not fuel.angular.any()


def test_occupancy_detects_real_entry_excludes_pending_and_forgets_spills():
    c = stationary_controller()
    fuel = FakeFuel([[.16, .10, .30], [.15, -.1, .31], [-.275, -.23, .30]])
    assert c.step_intake(fuel, {1}) == 2
    assert set(c.magazine) == {0, 2}
    assert c.feeder_queue == [2]
    assert c.step_intake(fuel, {1}) == 0
    fuel.positions[0] = [1.8, 0., .075]
    assert c.step_intake(fuel, {1}) == 0
    assert c.captured_indices == c.pen_reserved == {2}
    assert c.balls_collected == 2 and not c.shots_fired


def test_fold_interlock_tracks_actual_obstructions():
    c = stationary_controller()
    fuel = FakeFuel([[.26, 0., .4]])
    c.sync_magazine(fuel)
    c.set_storage_extended(False)
    c.step_mechanisms()
    assert c.intake_extension == 1
    fuel.positions[0] = FEEDER_READY_LOCAL[0]
    c.sync_magazine(fuel)
    c.step_mechanisms()
    assert c.intake_extension < 1


def test_foam_drum_trim_leaves_pitch_and_feeder_unchanged():
    c = _posed_controller(1.52, -5.74)
    stock = c.solve_auto_aim("blue")
    c.score_roller_scale = .94
    calibrated = c.solve_auto_aim("blue")
    assert calibrated["speed_mps"] == pytest.approx(stock["speed_mps"]*.94)
    assert calibrated["motor_target_rps"] == pytest.approx(stock["motor_target_rps"]*.94)
    for name in ("desired_yaw_rad","guide_mps","pitch_deg","valid","aligned"):
        assert calibrated[name] == stock[name]


@pytest.mark.parametrize("point", [[.164, 0., .324], [.42, 0., .15]])
def test_fold_waits_for_bed_or_intake_to_clear(point):
    c = stationary_controller()
    c.sync_magazine(FakeFuel([point]))
    c.set_storage_extended(False)
    c.step_mechanisms()
    assert c.mechanism_phase == "FEEDER_STAGING"
    assert c.intake_extension == 1.


def test_compact_hood_will_not_pitch_above_the_trench_limit():
    c = stationary_controller()
    fuel = FakeFuel(FEEDER_READY_LOCAL)
    c.snap_storage_state(False)
    c.fire_setpoint(fuel, c.solve_auto_aim("blue"), 0.)
    assert not c._feed and c._wheel_mps == 0.
    assert c._pitch_deg == 90.


def test_hub_requires_both_downward_crossings_in_the_same_funnel():
    from frc_rebuilt.isaac_scene import HubRouter

    y = HubRouter.HUBS["blue"]["sensor_y"]
    # A fast drop, a ball already below the rim, a rim miss, an upward
    # flight, a throat miss, and a red shot.
    fuel = FakeFuel([[0, y, 2], [0, y, 1.6], [.6, y, 2],
                     [0, y, 1.2], [.35, y, 2], [0, -y, 2]])
    router = HubRouter(fuel, fuel.count)
    router.step(0.)
    fuel.positions[:, 2] = [1.2, 1.2, 1.6, 2., 1.6, 1.2]
    router.step(.03)
    fuel.positions[[2, 4], 0] = [0., .35]
    fuel.positions[[2, 4], 2] = 1.2
    router.step(.06)
    assert router.detected == 2
    assert sorted(router.score_events) == [("blue", 0), ("red", 5)]
    assert set(router.pending) == {0, 5}
    assert np.linalg.norm(fuel.positions[0] - fuel.positions[5]) > .15
    router.step(4.)
    assert router.released == 2 and not router.pending
    # A slow or stationary robot may possess a returned ball indefinitely.
    fuel.positions[0] = [.4, -6., .45]
    router.step(8.)
    assert fuel.positions[0] == pytest.approx([.4, -6., .45])


def test_rim_bounce_cancels_entry_and_inactive_hub_still_returns_fuel():
    from frc_rebuilt.isaac_scene import HubRouter

    y = HubRouter.HUBS["blue"]["sensor_y"]
    fuel = FakeFuel([[0., y, 2.]])
    router = HubRouter(fuel, 1)
    router.match_first_inactive = "blue"
    for tick, height in enumerate((2., 1.6, 2.)):
        fuel.positions[0, 2] = height
        router.step(40. + .03 * tick)
    assert not router.funnel_entry and not router.detected
    fuel.positions[0, 2] = 1.2
    router.step(40.1)
    assert router.detected == 1 and not router.score_events
    router.step(44.)
    assert router.released == 1


def test_mechanism_collision_proxies_are_complete_and_trench_safe():
    assert len(UPPER_SIDE_BOARD_COLLIDERS) == 2
    assert len(FRONT_SIDE_POST_COLLIDERS) == 2
    assert len(FEEDER_TUNNEL_COLLIDERS) == 4
    assert len(SHOOTER_CAGE_COLLIDERS) == 2
    compact_side_top = max(
        center[2] + half[2] - CAD_VERTICAL_LOWER_M
        for half, center in UPPER_SIDE_BOARD_COLLIDERS
    )
    front_post_top = max(
        center[2] + half[2] for half, center in FRONT_SIDE_POST_COLLIDERS
    )
    assert compact_side_top < 22.25 * 0.0254
    assert front_post_top < 22.25 * 0.0254


def test_fire_request_alone_cannot_move_consume_or_redirect_a_ball():
    c = stationary_controller()
    fuel = FakeFuel(FEEDER_READY_LOCAL)
    c.preload(fuel)
    initial = fuel.positions.copy()
    sol = c.solve_auto_aim("blue")
    for tick in range(20):
        c.fire_setpoint(fuel, sol, tick / 30)
        c.step_intake(fuel, set())
    assert c.magazine == list(range(8))
    assert c.shots_fired == 0
    assert np.array_equal(initial, fuel.positions)
    assert not fuel.linear.any() and not fuel.angular.any()


def test_only_observed_muzzle_exits_produce_a_single_shot_event():
    c = stationary_controller()
    fuel = FakeFuel([[-.28, 0., .46], [-.29, .18, .43], [.05, 0., .45]])
    c.fire_setpoint(fuel, c.solve_auto_aim("blue"), 0.)
    c.step_intake(fuel, set())
    fuel.positions[:] = [[-.34, 0., .64], [-.32, .85, .60], [.05, 0., .9]]
    c.step_intake(fuel, set())
    c.step_intake(fuel, set())
    assert not c.magazine
    assert c.shots_fired == 1
    assert c.update(fuel, .2, "blue", allow_drive=False)["fired_indices"] == [0]
    assert c.update(fuel, .3, "blue", allow_drive=False)["fired_indices"] == []
    c.reset_match_state()
    assert c.shots_fired == 0 and not c._feed


def _posed_controller(x: float, y: float) -> CompetitionRobotController:
    controller = stationary_controller()
    controller.chassis_pose = lambda: (
        np.array([x, y, 0.0], np.float32),
        np.array([1.0, 0.0, 0.0, 0.0], np.float32),
    )
    controller.chassis_yaw = lambda: 0.0
    return controller


def test_ferry_refused_inside_own_court():
    controller = _posed_controller(2.6, -4.5)  # blue robot deep in its own court
    solution = controller.solve_ferry("blue")
    assert not solution["valid"]
    assert "own court" in solution["blocked_reason"]


def test_ferry_blocked_over_the_hub_from_mid_field():
    controller = _posed_controller(0.0, 5.0)  # blue robot centered in red zone
    solution = controller.solve_ferry("blue")
    assert not solution["valid"]
    assert "HUB" in solution["blocked_reason"]


def test_ferry_side_lane_returns_fuel_to_own_half():
    controller = _posed_controller(2.6, 0.5)  # neutral zone, side corridor
    solution = controller.solve_ferry("blue")
    assert solution["valid"]
    setpoint = solution["setpoint"]
    assert setpoint.pitch_deg == pytest.approx(FERRY_PITCH_DEG)
    assert (
        FERRY_MIN_EXIT_SPEED_MPS
        <= setpoint.exit_speed_mps
        <= FERRY_MAX_EXIT_SPEED_MPS
    )
    _, target_y = solution["target_xy"]
    assert target_y < -2.7  # lands in the blue half
    # analytic landing check: the solved speed drops the lob exactly from the
    # muzzle height to the floor over the solved range
    theta = math.radians(FERRY_PITCH_DEG)
    horizontal_range = solution["distance_m"]
    drop = horizontal_range * math.tan(theta) - 9.81 * horizontal_range**2 / (
        2.0 * setpoint.exit_speed_mps**2 * math.cos(theta) ** 2
    )
    assert drop == pytest.approx(FUEL_RADIUS_M - 0.60, abs=1e-6)


def test_ferry_uses_fast_two_degree_alignment_gate():
    controller = _posed_controller(2.6, 0.5)
    desired = controller.solve_ferry("blue")["desired_yaw_rad"]
    controller.chassis_yaw = lambda: desired + math.radians(1.0)
    solution = controller.solve_ferry("blue")
    assert FERRY_AIM_TOLERANCE_DEG == pytest.approx(2.0)
    assert solution["aligned"]

    # The runtime FSM receives the same relaxed moving-shot gates.
    controller.update(
        FakeFuel(np.zeros((1, 3), np.float32)),
        now_s=1.0,
        alliance="blue",
        allow_drive=False,
        fire_mode="ferry",
    )
    assert controller.state_machine.yaw_tolerance_deg == pytest.approx(2.0)
    assert controller.state_machine.max_speed_mps == pytest.approx(
        FERRY_FIRE_MAX_SPEED_MPS
    )
    assert controller.state_machine.max_yaw_rate_dps == pytest.approx(
        FERRY_FIRE_MAX_YAW_RATE_DPS
    )


def test_ferry_reaches_back_from_the_opponent_corner():
    controller = _posed_controller(2.6, 6.5)  # deep red corner, blue alliance
    solution = controller.solve_ferry("blue")
    assert solution["valid"]
    assert solution["speed_mps"] <= FERRY_MAX_EXIT_SPEED_MPS + 1e-6
    _, target_y = solution["target_xy"]
    assert target_y < -2.0  # the big parabola carries FUEL back to blue


def test_blue_alliance_lock_rejects_every_red_target_request():
    controller = CompetitionRobotController(alliance_lock="blue")
    controller.chassis_pose = lambda: (
        np.array([0.0, 0.0, 0.0], np.float32),
        np.array([1.0, 0.0, 0.0, 0.0], np.float32),
    )
    controller.chassis_velocity = lambda: (np.zeros(3, np.float32), 0.0)
    controller.chassis_yaw = lambda: 0.0
    assert controller.solve_auto_aim("red")["alliance"] == "blue"
    assert controller.solve_ferry("red")["alliance"] == "blue"
    with pytest.raises(ValueError):
        CompetitionRobotController(alliance_lock="green")


def test_keyboard_drive_slews_and_release_commands_zero():
    controller = stationary_controller()
    commands = []
    controller.chassis_yaw = lambda: 0.0
    controller.drive_swerve = lambda vx, vy, omega: commands.append((vx, vy, omega))
    controller.drive(1.0, 1.0, 0.0)
    assert commands[-1][0] == pytest.approx(DRIVER_ACCEL_LIMIT_MPS2 * DRIVER_CONTROL_DT_S)
    assert 0.0 < commands[-1][2] < 0.3
    controller.drive(0.0, 0.0, 0.0)
    assert commands[-1] == pytest.approx((0.0, 0.0, 0.0))


def test_rigid_storage_gate_needs_no_scripted_inward_velocity():
    controller = stationary_controller()
    fuel = FakeFuel(np.array([[0.44, 0.0, 0.40]], np.float32))
    controller.captured_indices = {0}
    before = fuel.positions.copy()
    controller.sync_magazine(fuel)
    assert controller.magazine == [0]
    assert fuel.positions == pytest.approx(before)
    assert fuel.linear[0] == pytest.approx([0.0, 0.0, 0.0])
    assert controller.retention_corrections == 0


def test_added_roller_supports_the_dead_spot_and_clears_the_folding_intake():
    from frc_rebuilt.competition_robot import CAD_INTAKE_PIVOT, INTAKE_STOW_ANGLE_DEG

    bridge = next(r for r in ROLLERS if r.name == "bridge")
    point = np.array([bridge.x, bridge.z])
    # At the former jam coordinates the ball center is inside the new shaft.
    assert abs(.266) < bridge.width / 2
    assert np.linalg.norm(point - [.224, .212]) < bridge.radius
    pivot = CAD_INTAKE_PIVOT[[0, 2]]
    angles = np.radians(np.linspace(0, INTAKE_STOW_ANGLE_DEG, 101))
    c, s = np.cos(angles), np.sin(angles)
    for r in ROLLERS:
        if r.group in ("intake", "transfer"):
            x, z = [r.x, r.z] - pivot
            arc = np.column_stack([c * x + s * z, -s * x + c * z]) + pivot
            gap = np.linalg.norm(arc - point, axis=1) - r.radius - bridge.radius
            assert gap.min() > .005, r.name


def test_full_throat_pauses_on_control_ticks_and_restarts_with_progress():
    c = stationary_controller()
    c.intake_on = True
    assert not c.intake_running
    fuel = FakeFuel([[.411, .09, .14], [.0, -.1, .62], [.39, -.08, .22]])
    for _ in range(90):
        c.sync_magazine(fuel)
    assert c.intake_running
    for _ in range(18):
        c.step_mechanisms()
    assert c.intake_on and not c.intake_running
    c._feed = True
    assert c.intake_running
    c._feed = False
    fuel.positions[2] = [.19, -.08, .36]
    c.sync_magazine(fuel)
    assert c.intake_running
    c.chassis_velocity = lambda: (np.array([.55, 0., 0.]), 0.)
    for _ in range(35):
        c.step_mechanisms()
    assert c.intake_running
    c.reset_match_state()
    assert not c.intake_running and not c._intake_stall_s
