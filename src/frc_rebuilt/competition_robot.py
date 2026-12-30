"""Imported the competition robot CAD, swerve drivetrain, intake and shooter controller."""
from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from frc_rebuilt.calibrated_controls import (
    CalibratedRobotControl,
    ShooterSetpoint,
    wrap_angle,
)
from frc_rebuilt import net_suspension
from frc_rebuilt.robot_finishes import build_cad_visual, build_camera_visual, build_hopper_visual
from frc_rebuilt.rope_net import (
    CURVE_COUNTS, NET_SAG_M, NET_THICKNESS_M, ROPE_DIAMETER_M, rope_points,
)
from frc_rebuilt.robot_model import (
    ShooterInputs,
    ShooterState,
    ShooterStateMachine,
    quat_wxyz_to_matrix,
)
from frc_rebuilt.rollers import (
    BED_PIVOT,
    GATE_MASS_KG,
    GATE_STROKE,
    TILT_MASS_KG,
    GUIDE_BASE_MPS,
    GUIDE_STREAM_MPS,
    DRUM_RADIUS,
    MAX_SURFACE_MPS,
    SURFACE_SPEED_RATIO,
    surface_speed,
    HOOD_ZERO_DEG,
    MUZZLE,
    ROLLERS,
    build_rollers,
    motor_targets,
)
from frc_rebuilt.rules import FUEL_RADIUS_M
from frc_rebuilt.swerve import (
    MAX_WHEEL_SPEED_MPS,
    MODULE_ORDER,
    MODULE_POSITIONS,
    WHEEL_RADIUS_M,
    field_to_robot,
    inverse_kinematics,
    optimize_module,
)

PROJECT = Path(__file__).resolve().parents[2]
ASSET_DIR = PROJECT / "assets" / "robot_runtime"
VISUAL_MESH = ASSET_DIR / "visual_mesh.npz"
MECHANISM_ASSET_DIR = ASSET_DIR / "mechanisms"
SPLIT_CAD_ASSETS = {
    "static": MECHANISM_ASSET_DIR / "static_chassis.npz",
    "intake": MECHANISM_ASSET_DIR / "intake.npz",
    "hopper_base": MECHANISM_ASSET_DIR / "hopper_base.npz",
    "hopper_horizontal": MECHANISM_ASSET_DIR / "hopper_horizontal.npz",
    "hopper_vertical": MECHANISM_ASSET_DIR / "hopper_vertical.npz",
    "shooter_retract": MECHANISM_ASSET_DIR / "shooter_retract.npz",
}
ROBOT_ROOT_PATH = "/World/Robot/CompetitionRobot"
ROBOT_MASS_KG = 52.0
# Existing contact-template checkpoints use v6. Newly authored articulations
# have different ground contact points and need a separate physics identity.
PHYSICS_CONTRACT = "rebuilt-2026-roller-v6"
CAD_WHEEL_PHYSICS_CONTRACT = "rebuilt-2026-roller-v7"
GUARDED_PHYSICS_CONTRACT = "rebuilt-2026-roller-v8"
BED_TILT_RAD = math.radians(8.)
TILT_REMAINING = 42
# A command starts the drives. Only observed FUEL crossings count as shots.
SHOOTER_COOLDOWN_S = 0.030
FRC_PRELOAD_COUNT = 8
DRIVER_SPEED_RATE = 0.7
DRIVER_ANGULAR_RATE = 0.95
MAX_ANGULAR_RATE_RAD_S = 0.75 * 2.0 * math.pi
# A keyboard is always 100% stick.  Preserve robot's real limits while scaling
# binary keys to a controllable equivalent joystick deflection.
KEYBOARD_TRANSLATION_SCALE = 0.70
KEYBOARD_TURN_SCALE = 0.65
DRIVER_ACCEL_LIMIT_MPS2 = 2.8
DRIVER_DECEL_LIMIT_MPS2 = 4.0
DRIVER_ANGULAR_ACCEL_LIMIT_RAD_S2 = 5.0
DRIVER_CONTROL_DT_S = 1.0 / 30.0
AUTO_ALIGN_TOLERANCE_DEG = 0.25
FIRE_MAX_YAW_RATE_DPS = 2.0
SCORE_FIRE_MAX_SPEED_MPS = 0.09
# Allow for residual rotation from kicker engagement to the muzzle.
SCORE_RELEASE_TOLERANCE_DEG = 0.30
FEED_TO_RELEASE_S = 0.10
SUSTAINED_AFTER_TICKS = round(.10 / DRIVER_CONTROL_DT_S)
FERRY_AIM_TOLERANCE_DEG = 2.0
FERRY_FIRE_MAX_SPEED_MPS = 3.0
FERRY_FIRE_MAX_YAW_RATE_DPS = 18.0
SCORE_AIM_KP = 10.0
FERRY_AIM_KP = 8.0
SCORE_YAW_DAMPING = .44
FERRY_YAW_DAMPING = .65
SCORE_AIM_MAX_OMEGA_RAD_S = 3.0
FERRY_AIM_MAX_OMEGA_RAD_S = 4.0

HUB_TARGETS = {
    "red": np.array([0.0, 3.6449, 1.8288], dtype=np.float32),
    "blue": np.array([0.0, -3.6449, 1.8288], dtype=np.float32),
}

# ---- Ferry / return lob (2026 meta: "ferry from the opponent zone") -------
NEUTRAL_ZONE_HALF_Y_M = 3.048
# A legal HUB shot must be taken from a stable spot clearly INSIDE the own court -
# not from a ramp/trench crossing right at the neutral-zone edge. Late Stage-C
# policies learned to fire while still ON a bump ramp (tilted) or from the trench
# mouth a few cm past the board; both are marginal/illegitimate firing platforms.
# Two independent gates below fix it (calibrate on-server against real shot poses):
FIRE_OWN_COURT_MARGIN_M = 0.35       # HUB shot legal only past y = board + this margin
                                     # (blue: y < -3.125), so a trench-edge shot at the
                                     # line is refused; deeper court shots are unaffected.
FIRE_MAX_TILT_DEG = 7.0              # refuse a HUB shot while the chassis is tilted on a
                                     # ramp (~0 deg flat, ~15 deg on a bump ramp).
FERRY_HUB_BLOCK_X_HALF_M = 0.95      # hub footprint + FUEL clearance
FERRY_HUB_BLOCK_Y_M = (3.048, 4.2418)
FERRY_HUB_BLOCK_TOP_M = 3.26         # rim 3.059 + FUEL diameter margin
FERRY_PITCH_DEG = 55.0               # the big cross-field parabola
FERRY_SIDE_LANE_X_M = 2.55           # open corridor beside the hubs
FERRY_TARGET_Y_M = 4.35              # own-zone landing row (sign by alliance)
FERRY_TARGET_X_LIMIT_M = 3.35
# Aim the timed-match pass beyond the trench roof and BUMP. These are
# nominal floor targets only. PhysX determines the actual landing point.
MATCH_FERRY_TARGET_Y_M = 5.5
MATCH_FERRY_LANE_X_M = 2.3
MATCH_FERRY_MAX_SPEED_MPS = .25
# Measured median exit speed on the two packed 55° volleys was 3–8%
# above command. Account for that transfer and the forward muzzle offset.
MATCH_FERRY_TRANSFER = 1.06
FERRY_MIN_RANGE_M = 2.5
FERRY_MAX_EXIT_SPEED_MPS = 11.0
FERRY_MIN_EXIT_SPEED_MPS = 6.0
FERRY_MUZZLE_Z_M = 0.60
FERRY_LANDING_Z_M = FUEL_RADIUS_M

MUZZLE_LOCAL = np.array(MUZZLE, dtype=np.float32)
# Resting field ball touching the lower intake roller, for validation only.
INTAKE_CENTER_LOCAL = np.array([0.53, 0.0, FUEL_RADIUS_M], dtype=np.float32)

# Contact surfaces for the roller bed, walls and segmented net lid.
HOPPER_FLOOR_Z = 0.145
# This is the FIXED lower hopper wall.  The split upper sheets and net provide
# containment above it.  Raising this proxy to 0.70 m left a fixed 0.70 m wall
# in compact mode and blocked the 0.591 m FRC trench roof.
HOPPER_WALL_TOP_M = 0.50
HOPPER_MIN_LOCAL = np.array([-0.13, -0.34, HOPPER_FLOOR_Z], dtype=np.float32)
HOPPER_MAX_LOCAL = np.array([0.50, 0.34, 0.82], dtype=np.float32)
# Placement is used only at reset. Both rows rest on the powered floor
# with 1.1 mm nominal foam compression between the kicker and bed.
FEEDER_READY_LOCAL = np.asarray(
    [[x, y, z] for x, z in ((-.2623, .2266), (-.080, .270)) for y in (-.234, -.078, .078, .234)],
    dtype=np.float32,
)

# 2026 FIRST R405: padding fills 2.5-5.75 in above the floor.  The real robot
# bumper is continuous, soft padding outside the whole frame.  It is modeled
# as removable front/rear C assemblies whose side returns meet at mid-frame;
# the intake deploys over/under it and the bumper itself is not a ramp.
# Keep the rigid padding clear of the ramps. The separate compliant lower
# lip can compress at the BUMP crest, where a rigid 20 mm skirt hung up.
BUMPER_BOTTOM_M = 0.065
BUMPER_TOP_M = 5.75 * 0.0254
BUMPER_CENTER_Z_M = 0.5 * (BUMPER_BOTTOM_M + BUMPER_TOP_M)
BUMPER_HALF_HEIGHT_M = 0.5 * (BUMPER_TOP_M - BUMPER_BOTTOM_M)
# The red bumper padding wraps OUTSIDE the CAD 护栏 (hulan) bumper-mount wood,
# not the inner drivetrain base.  Measured 护栏 wood perimeter at bumper height
# in the mesh: X[-0.502,+0.217], Y[+/-0.368], centred X=-0.142 (~0.72x0.74 m,
# matching the standalone A/B护栏 0.734 m board length).  The bumper's inner
# face sits at that perimeter and the noodle extends BUMPER_DEPTH_M outward.
BUMPER_OUTER_HALF_M = 0.43
BUMPER_DEPTH_M = 0.062
BUMPER_CENTER_X_M = -0.142
BUMPER_BLUE_RGBA = (0.025, 0.16, 0.82, 1.0)
# Estimate the static chassis mass at the CAD wheelbase midpoint. The split
# moving links, axles, intake and all carried FUEL retain their own masses.
CHASSIS_COM_M = (BUMPER_CENTER_X_M, 0., .18)
# Position gain, damping and peak torque (N m). At the 155 mm scoop
# lever arm this caps static downward force at about 116 N. The arm can
# yield to FUEL under it instead of jacking the front axle off the carpet.
FOLD_DRIVE = (240., 8., 18.)
LEGACY_FOLD_DRIVE = (500., 50., 180.)


def underbody_rails():
    """Four contiguous strips under the bumper, clear of the folding scoop."""
    outer, depth = BUMPER_OUTER_HALF_M, .035
    bottom = .036
    z, h = (BUMPER_BOTTOM_M + bottom) / 2, (BUMPER_BOTTOM_M - bottom) / 2
    for sign in (-1, 1):
        offset = sign * (outer - depth / 2)
        yield (depth / 2, outer, h), (BUMPER_CENTER_X_M + offset, 0., z)
        yield (outer - depth, depth / 2, h), (BUMPER_CENTER_X_M, offset, z)

# The intake and shooter mounts move with the respective mechanisms.
# The navigation camera is chassis-fixed. Each has a physical housing.
CAMERA_RESOLUTION = (640, 360)
CAMERA_RATE_HZ = 10
CAMERA_RIG_REVISION = "roller_clearance_v1"
CAMERA_TWO_VIEW_NAMES = ("intake", "shooter")
CAMERA_BASELINE_NAMES = ("intake", "shooter", "navigation")
CAMERA_SURROUND_NAMES = (*CAMERA_BASELINE_NAMES, "right")
CAMERA_SURROUND_REVISION = "surround_rgbd_v1"
CAMERA_ABLATION_NAMES = ("intake", "shooter", "navigation")
CAMERA_HORIZONTAL_APERTURE_MM = 20.955
CAMERA_RIG = {
    # Keep the complete body above the intake nip, on the front board.
    # A link-local x=.290 on the folding link put the housing in the ball path.
    "intake": {
        "parent_path": f"{ROBOT_ROOT_PATH}/CADMechanisms/HorizontalExtension",
        "position": (.548, 0., .435),
        "direction": (1.0, 0., -.66),
        "hfov_deg": 110.0,
        "housing_half_extents": (.040, .035, .025),
        "housing_center": (.503, 0., .435),
        "compact_top_m": .460,
        "role": "intake-mouth, complete collection row and near-field FUEL",
    },
    # Put the shooter lens behind the muzzle and its housing clear of
    # the flight corridor. Offset to the side of the drum end plate.
    "shooter": {
        "parent_path": f"{ROBOT_ROOT_PATH}/CADMechanisms/ShooterRetract",
        "position": (-.527, .346, .530),
        "direction": (-1.0, -.12, .25),
        "hfov_deg": 100.0,
        "housing_half_extents": (.040, .035, .025),
        "housing_center": (-.482, .346, .530),
        "compact_top_m": .415,
        "role": "firing axis, HUB opening, shot corridor and reverse travel",
    },
    # High protected chassis view for horizon, trenches and side context.  The
    # lens is at the side guard while the complete housing remains inside the
    # bumper footprint and below the compact CAD crown.
    "navigation": {
        "parent_path": f"{ROBOT_ROOT_PATH}/chassis",
        "position": (-0.050, 0.430, 0.480),
        "direction": (0.0, 1.0, -0.100),
        "hfov_deg": 105.0,
        "housing_half_extents": (0.040, 0.040, 0.025),
        "housing_center": (-0.050, 0.385, 0.480),
        "compact_top_m": 0.505,
        "role": "wide left-side context, trenches, obstacles and distant FUEL",
    },
}
# Render the fourth sensor only on request. Older policies keep their three
# optical transforms, input order and tensor dimensions.
CAMERA_RIG["right"] = {
    **CAMERA_RIG["navigation"],
    "position": (-.050, -.430, .480),
    "direction": (0., -1., -.24),
    "housing_center": (-.050, -.385, .480),
    "role": "right-side near-field FUEL and crossing traffic",
}
CAMERA_PRIM_PATHS = {
    name: f"{spec['parent_path']}/Sensors/Cameras/{name}/OpticalCamera"
    for name, spec in CAMERA_RIG.items()
}
CAMERA_HOUSING_COLLIDERS = tuple(
    (spec["housing_half_extents"], spec["housing_center"])
    for spec in CAMERA_RIG.values()
)

# WeidaiSub.cpp: 22.5:1 actuator, normalized positions 0.99 (StartStorage) and
# 0.02 (CloseStorage).  The 22.25 in FRC/FIRST trench opening is 0.565 m high.
STORAGE_EXTENDED_POSITION = 0.99
STORAGE_LOWERED_POSITION = 0.02
STORAGE_PIVOT_Z_M = 0.30
STORAGE_EXTENDED_TOP_M = 0.74
STORAGE_LOWERED_TOP_M = 0.51
STORAGE_TRAVEL_PER_S = 1.25
# Show ONLY the full reference CAD (which already includes the hopper/intake/shooter).
# The procedural overlay mechanisms (animated Weidai net, intake board, shooter
# cage) are hidden to avoid duplicate/overlapping structures.  Set True to bring
# the animated overlays back.
INCLUDE_PROCEDURAL_MECHANISMS = False
STORAGE_XFORM_PATH = f"{ROBOT_ROOT_PATH}/chassis/StorageNetMotion"
STORAGE_SIDE_NET_PATH = f"{STORAGE_XFORM_PATH}/WhiteSideNet"
STORAGE_TOP_NET_PATH = f"{STORAGE_XFORM_PATH}/BlackTopNet"
STORAGE_LINKAGE_PATH = f"{STORAGE_XFORM_PATH}/FourBarLinkage"
INTAKE_XFORM_PATH = f"{ROBOT_ROOT_PATH}/chassis/IntakeDeployMotion"
INTAKE_STOW_ANGLE_DEG = -72.0
CAD_MECHANISM_ROOT = f"{ROBOT_ROOT_PATH}/CADMechanisms"
CAD_INTAKE_PATH = f"{CAD_MECHANISM_ROOT}/Intake"
CAD_HOPPER_BASE_PATH = f"{ROBOT_ROOT_PATH}/chassis/CADMechanisms/HopperBase"
CAD_HORIZONTAL_PATH = f"{CAD_MECHANISM_ROOT}/HorizontalExtension"
CAD_VERTICAL_PATH = f"{CAD_MECHANISM_ROOT}/VerticalExtension"
CAD_SHOOTER_RETRACT_PATH = f"{CAD_MECHANISM_ROOT}/ShooterRetract"
NET_SUPPORT_ROOT = f"{ROBOT_ROOT_PATH}/NetSupports"
NET_COMPACT_COLLIDER_ROOT = f"{ROBOT_ROOT_PATH}/chassis/NetCollisionCompact"
NET_VISUAL_ROOT = f"{ROBOT_ROOT_PATH}/chassis/NetMotion"
CAD_INTAKE_PIVOT = np.array([.17120, 0., .18089], dtype=np.float32)
CAD_HORIZONTAL_RETRACT_M = 0.145
# Align the 0.7408 m upper assembly with the 0.5328 m lower-frame top.
CAD_VERTICAL_LOWER_M = 0.208
CAD_SHOOTER_LOWER_M = 0.140
# Preserve the staged order.  Two sequential 0.333 s strokes plus transition
# ticks produce a roughly 0.70 s compact/deploy program at 60 Hz.
INTAKE_EXTENSION_PER_S = 3.0
CONTAINER_EXTENSION_PER_S = 3.0
INTAKE_STALL_S = .60
INTAKE_RELIEF_S = 4 / 30
INTAKE_RETRY_S = .50
INTAKE_MAX_RETRIES = 3
FOLD_CLEAR_X_M = .046

# Initial inspection pose beneath the blue TRENCH.  Local +X is the intake/nose;
# +90 degrees points it toward the NEUTRAL ZONE.  With the asymmetric bumper
# envelope, the nose remains behind the trench's neutral-side plan-view edge
# (-3.05 m).  The centre is deliberately shifted 0.150 m farther toward the
# blue alliance wall than the earlier inspection pose so the robot/upper-beam
# alignment matches the top-down reference.  The bumper still leaves about
# 0.21 m clearance to each side of the 1.2786 m clear opening.
BLUE_TRENCH_START_TRANSLATION = (3.3582, -3.8850, 0.01)
BLUE_TRENCH_START_YAW_DEG = 90.0
BLUE_TRENCH_NEUTRAL_EDGE_Y_M = -3.05
BLUE_TRENCH_ALLIANCE_EDGE_Y_M = -4.24
BLUE_TRENCH_CLEAR_X_MIN_M = 2.7189
BLUE_TRENCH_CLEAR_X_MAX_M = 3.9975
NET_EXTENDED_CORNERS = np.asarray(
    [
        [0.1892, -0.35, 0.727], [0.1892, 0.35, 0.727],
        [0.50, -0.35, 0.528], [0.50, 0.35, 0.528],
    ],
    dtype=np.float32,
)

# Convex collision proxies for the visible reference mechanisms.  The STEP-derived
# render meshes are intentionally not used directly as dynamic triangle-mesh
# colliders (PhysX cannot robustly collide moving concave meshes).  These boxes
# follow the measured CAD envelopes closely and are parented to the same moving
# links as their visual counterparts.
UPPER_SIDE_BOARD_COLLIDERS = (
    ((0.182, 0.010, 0.210), (0.006, -0.344, 0.527)),
    ((0.182, 0.010, 0.210), (0.006, 0.344, 0.527)),
)
FRONT_SIDE_POST_COLLIDERS = (
    ((0.014, 0.014, 0.153), (0.486, -0.331, 0.381)),
    ((0.014, 0.014, 0.153), (0.486, 0.336, 0.381)),
)
# The exit is open. The old fixed roof and rear gate sealed the muzzle.
FEEDER_TUNNEL_COLLIDERS = (
    ((.157, .34, .008), (-.290, 0., .127)),
    ((.012, .34, .145), (-.449, 0., .275)),
    ((.157, .012, .180), (-.290, -.345, .305)),
    ((.157, .012, .180), (-.290, .345, .305)),
)
SHOOTER_CAGE_COLLIDERS = (
    ((.170, .012, .100), (-.290, -.345, .522)),
    ((.170, .012, .100), (-.290, .345, .522)),
)
# Low, inset belly pan: closes the under-chassis leak without extending into
# the +X intake mouth or the moving front rollers.
BELLY_PAN_COLLIDER = ((0.340, 0.330, 0.012), (-0.100, 0.0, 0.090))


def _box_triangles(half: tuple[float, float, float], center=(0.0, 0.0, 0.0)) -> np.ndarray:
    hx, hy, hz = half
    vertices = np.array(
        [[x, y, z] for x in (-hx, hx) for y in (-hy, hy) for z in (-hz, hz)],
        dtype=np.float32,
    ) + np.asarray(center, dtype=np.float32)
    faces = np.array(
        [
            [0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5],
            [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6],
            [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3],
        ],
        dtype=np.int32,
    )
    return vertices[faces]


def storage_top_m(position: float) -> float:
    """Physical top of the folding net at a normalized Weidai position."""
    t = float(np.clip(
        (position - STORAGE_LOWERED_POSITION)
        / (STORAGE_EXTENDED_POSITION - STORAGE_LOWERED_POSITION),
        0.0,
        1.0,
    ))
    t = t * t * (3.0 - 2.0 * t)
    return STORAGE_LOWERED_TOP_M + t * (STORAGE_EXTENDED_TOP_M - STORAGE_LOWERED_TOP_M)


def _storage_curve_segments(position: float):
    """reference-style four-bar/net geometry at a normalized Weidai position."""
    t = float(np.clip(
        (position - STORAGE_LOWERED_POSITION)
        / (STORAGE_EXTENDED_POSITION - STORAGE_LOWERED_POSITION), 0.0, 1.0
    ))
    t = t * t * (3.0 - 2.0 * t)
    x0 = -0.08
    x1 = 0.28 + 0.22 * t
    z0 = 0.02
    z1 = 0.20 + 0.24 * t
    z_front = 0.08 + 0.04 * t

    def top_at(x: float) -> float:
        fraction = float(np.clip((x - x0) / max(1e-6, x1 - x0), 0.0, 1.0))
        return z1 + (z_front - z1) * fraction

    side = []
    for y in (-0.315, 0.315):
        side.extend([
            ((x0, y, z0), (x1, y, z0)), ((x0, y, z1), (x1, y, z_front)),
            ((x0, y, z0), (x0, y, z1)), ((x0, y, z1), (x1, y, z0)),
        ])
        for fraction in np.linspace(0.10, 0.90, 7):
            x = x0 + (x1 - x0) * float(fraction)
            top = top_at(x)
            side.append(((x, y, z0), (x, y, top)))
            x_next = min(x1, x + 0.12)
            side.append(((x, y, top), (x_next, y, z0)))

    top = []
    for x in np.linspace(x0, x1, 7):
        z = top_at(float(x))
        top.append(((float(x), -0.30, z), (float(x), 0.30, z)))
    for y in np.linspace(-0.30, 0.30, 7):
        top.append(((x0, float(y), z1), (x1, float(y), z_front)))

    # Two mirrored parallelogram linkages keep the upper roller frame nearly
    # horizontal while it rises, matching the new native reference assembly.
    upper_rear = (-0.02 + 0.01 * t, 0.10 + 0.34 * t)
    upper_front = (0.22 + 0.08 * t, 0.10 + 0.30 * t)
    linkage = []
    for y in (-0.33, 0.33):
        linkage.extend([
            ((-0.06, y, 0.02), (upper_rear[0], y, upper_rear[1])),
            ((0.22, y, 0.02), (upper_front[0], y, upper_front[1])),
            ((upper_rear[0], y, upper_rear[1]),
             (upper_front[0], y, upper_front[1])),
            ((-0.06, y, 0.02), (0.22, y, 0.02)),
        ])
    return side, top, linkage, t


def _four_corner_soft_net_point(
    corners: np.ndarray, u: float, v: float, *, center_sag_m: float = NET_SAG_M
) -> np.ndarray:
    """Point on the corner-supported net surface in robot-local coordinates."""
    anchors = np.asarray(corners, dtype=np.float32)
    if anchors.shape != (4, 3):
        raise ValueError("soft-net corners must have shape (4, 3)")
    rear_left, rear_right, front_left, front_right = anchors
    rear = rear_left * (1.0 - v) + rear_right * v
    front = front_left * (1.0 - v) + front_right * v
    result = rear * (1.0 - u) + front * u
    # Only the four knots are fixed.  The centre and unreinforced edge ropes
    # hang under gravity, matching the real storage net rather than a flat lid.
    center = math.sin(math.pi * u) * math.sin(math.pi * v)
    edge_u = math.sin(math.pi * u) * abs(2.0 * v - 1.0) ** 4
    edge_v = math.sin(math.pi * v) * abs(2.0 * u - 1.0) ** 4
    result = result.copy()
    result[2] -= center_sag_m * (center + 0.42 * (edge_u + edge_v))
    return result


def _net_side_panels() -> list[np.ndarray]:
    """Tapered lacing between the deployed roof and the moving side sheets.

    A 150 mm ball cannot fit between the strands. Two low-friction convex
    skins close the triangular pockets that used to catch compressed FUEL.
    They retract with the tall link and disable with the long roof.
    """
    panels = []
    for sign in (-1., 1.):
        panel = _box_triangles((.156, .010, .118), (.344, sign * .344, .609))
        high = panel[:, :, 2] > .6
        panel[:, :, 2][high] -= .199 * (panel[:, :, 0][high] - .188) / .312
        panels.append(panel)
    return panels


def _four_corner_soft_net_collision_blocks(
    corners: np.ndarray,
    *,
    resolution: int = 6,
    thickness_m: float = NET_THICKNESS_M,
    center_sag_m: float = NET_SAG_M,
) -> list[np.ndarray]:
    """Closed convex tiles forming a continuous solid collision net.

    The visible object remains an open rope mesh, but FUEL is much larger than
    its openings.  Adjacent thin prisms therefore model the rope contact as one
    watertight, curved containment surface that is safe on a moving rigid body.
    """
    resolution = max(2, int(resolution))
    half_t = 0.5 * float(thickness_m)
    params = np.linspace(0.0, 1.0, resolution + 1)
    blocks: list[np.ndarray] = []
    faces = np.asarray(
        [
            [0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6],
            [0, 4, 5], [0, 5, 1], [1, 5, 6], [1, 6, 2],
            [2, 6, 7], [2, 7, 3], [3, 7, 4], [3, 4, 0],
        ],
        dtype=np.int32,
    )
    for iu in range(resolution):
        for iv in range(resolution):
            u0, u1 = float(params[iu]), float(params[iu + 1])
            v0, v1 = float(params[iv]), float(params[iv + 1])
            surface = np.asarray(
                [
                    _four_corner_soft_net_point(corners, u0, v0, center_sag_m=center_sag_m),
                    _four_corner_soft_net_point(corners, u1, v0, center_sag_m=center_sag_m),
                    _four_corner_soft_net_point(corners, u1, v1, center_sag_m=center_sag_m),
                    _four_corner_soft_net_point(corners, u0, v1, center_sag_m=center_sag_m),
                ],
                dtype=np.float32,
            )
            lower, upper = surface.copy(), surface.copy()
            lower[:, 2] -= half_t
            upper[:, 2] += half_t
            vertices = np.concatenate([lower, upper], axis=0)
            blocks.append(vertices[faces])
    return blocks


def _hopper_slots() -> np.ndarray:
    """The eight FRC preloads begin in the two four-wide turret rows."""
    return FEEDER_READY_LOCAL.copy()


def camera_orientation_wxyz(
    direction: tuple[float, float, float] | np.ndarray,
    up: tuple[float, float, float] | np.ndarray = (0.0, 0.0, 1.0),
) -> np.ndarray:
    """Return the USD-camera quaternion for a chassis-local look direction.

    USD cameras view along local ``-Z`` with local ``+Y`` as image-up.
    """

    forward = np.asarray(direction, dtype=np.float64)
    forward /= np.linalg.norm(forward) + 1e-12
    camera_z = -forward
    world_up = np.asarray(up, dtype=np.float64)
    camera_x = np.cross(world_up, camera_z)
    camera_x /= np.linalg.norm(camera_x) + 1e-12
    camera_y = np.cross(camera_z, camera_x)
    rotation = np.stack((camera_x, camera_y, camera_z), axis=1)
    trace = float(np.trace(rotation))
    if trace > 0.0:
        scale = 0.5 / math.sqrt(trace + 1.0)
        w = 0.25 / scale
        x = (rotation[2, 1] - rotation[1, 2]) * scale
        y = (rotation[0, 2] - rotation[2, 0]) * scale
        z = (rotation[1, 0] - rotation[0, 1]) * scale
    else:
        axis = int(np.argmax(np.diag(rotation)))
        if axis == 0:
            root = 2.0 * math.sqrt(
                max(1e-12, 1.0 + rotation[0, 0] - rotation[1, 1] - rotation[2, 2])
            )
            w = (rotation[2, 1] - rotation[1, 2]) / root
            x = 0.25 * root
            y = (rotation[0, 1] + rotation[1, 0]) / root
            z = (rotation[0, 2] + rotation[2, 0]) / root
        elif axis == 1:
            root = 2.0 * math.sqrt(
                max(1e-12, 1.0 + rotation[1, 1] - rotation[0, 0] - rotation[2, 2])
            )
            w = (rotation[0, 2] - rotation[2, 0]) / root
            x = (rotation[0, 1] + rotation[1, 0]) / root
            y = 0.25 * root
            z = (rotation[1, 2] + rotation[2, 1]) / root
        else:
            root = 2.0 * math.sqrt(
                max(1e-12, 1.0 + rotation[2, 2] - rotation[0, 0] - rotation[1, 1])
            )
            w = (rotation[1, 0] - rotation[0, 1]) / root
            x = (rotation[0, 2] + rotation[2, 0]) / root
            y = (rotation[1, 2] + rotation[2, 1]) / root
            z = 0.25 * root
    quat = np.asarray((w, x, y, z), dtype=np.float32)
    return quat / (np.linalg.norm(quat) + 1e-12)


def cad_module_center(name: str) -> tuple[float, float, float]:
    """Convert a swerve-center-relative axle into the STEP chassis frame.

    The module centroid is at the center of the bumper square. Leave the
    relative lever arms used by inverse kinematics in the swerve frame.
    """
    mx, my = MODULE_POSITIONS[name]
    return BUMPER_CENTER_X_M + mx, my, WHEEL_RADIUS_M


class CompetitionRobotArticulationBuilder:
    """Author the lightweight CAD visual plus a physical four-module swerve."""

    def __init__(
        self,
        scene_builder: Any,
        root_path: str = ROBOT_ROOT_PATH,
        # Start fully beneath the blue trench, compact, with the intake/nose
        # facing outward toward the neutral zone.  AUTO deliberately does
        # nothing; the driver can leave through the tunnel in TELEOP.
        spawn_translation: tuple[float, float, float] = BLUE_TRENCH_START_TRANSLATION,
        spawn_yaw_deg: float = BLUE_TRENCH_START_YAW_DEG,
    ):
        self.sb = scene_builder
        self.root_path = root_path
        self.chassis_path = f"{root_path}/chassis"
        self.spawn = spawn_translation
        self.spawn_yaw_deg = spawn_yaw_deg

    def build(self) -> dict[str, Any]:
        from pxr import Gf, UsdGeom, UsdPhysics

        sb, stage = self.sb, self.sb.stage
        if not VISUAL_MESH.is_file():
            raise FileNotFoundError(
                f"Missing optimized robot CAD: {VISUAL_MESH}; run tools/import_robot_step.py"
            )
        asset = np.load(VISUAL_MESH)
        vertices = np.asarray(asset["vertices"], dtype=np.float32)
        faces = np.asarray(asset["faces"], dtype=np.int32)
        use_split_cad = all(path.is_file() for path in SPLIT_CAD_ASSETS.values())
        # Use the FULL reference CAD as-is (Reference Robotapril2519.STEP -> visual_mesh).
        # The CAD already contains the hopper/intake/shooter, so the procedural
        # overlay mechanisms below are hidden (INCLUDE_PROCEDURAL_MECHANISMS)
        # to avoid the earlier duplicate-structure overlap.

        root = UsdGeom.Xform.Define(stage, self.root_path)
        root.AddTranslateOp().Set(Gf.Vec3d(*self.spawn))
        half_yaw = math.radians(self.spawn_yaw_deg) * 0.5
        root.AddOrientOp().Set(Gf.Quatf(math.cos(half_yaw), 0.0, 0.0, math.sin(half_yaw)))
        UsdPhysics.ArticulationRootAPI.Apply(root.GetPrim())
        physx_art = sb.PhysxSchema.PhysxArticulationAPI.Apply(root.GetPrim())
        physx_art.CreateEnabledSelfCollisionsAttr(False)
        physx_art.CreateSolverPositionIterationCountAttr(16)
        physx_art.CreateSolverVelocityIterationCountAttr(4)

        chassis = UsdGeom.Xform.Define(stage, self.chassis_path)
        chassis_prim = chassis.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(chassis_prim)
        mass = UsdPhysics.MassAPI.Apply(chassis_prim)
        # Four 1.5 kg swerve modules, four .75 kg links and .4 kg hood.
        mass.CreateMassAttr(ROBOT_MASS_KG - 9.4 - net_suspension.TOTAL_MASS_KG
                            - GATE_MASS_KG - TILT_MASS_KG - sum(r.mass_kg for r in ROLLERS))
        mass.CreateCenterOfMassAttr(Gf.Vec3f(*CHASSIS_COM_M))
        chassis_rb = sb.PhysxSchema.PhysxRigidBodyAPI.Apply(chassis_prim)
        # Resolve contacts at 240 Hz. With swept CCD a loaded articulation
        # stalled in PhysX at the blue BUMP. Speculative CCD prevented the
        # eight-preload robot from cresting the same obstacle.
        chassis_rb.CreateEnableCCDAttr(False)

        # The eDrawings master export is losslessly partitioned by original
        # assembly path, so the complete CAD remains visible while intake,
        # horizontal container and vertical container receive independent Xforms.
        cad_material = sb._preview_material("competition_robot", (0.62, 0.65, 0.69, 1.0))
        robot_visual_faces = len(faces)
        if use_split_cad:
            UsdGeom.Xform.Define(stage, CAD_MECHANISM_ROOT)
            group_paths = {
                "static": f"{self.chassis_path}/CADMechanisms/StaticChassis",
                "intake": CAD_INTAKE_PATH,
                "hopper_base": CAD_HOPPER_BASE_PATH,
                "hopper_horizontal": CAD_HORIZONTAL_PATH,
                "hopper_vertical": CAD_VERTICAL_PATH,
                "shooter_retract": CAD_SHOOTER_RETRACT_PATH,
            }
            for group, path in group_paths.items():
                xform = UsdGeom.Xform.Define(stage, path)
                if group == "intake":
                    xform.AddTranslateOp().Set(
                        Gf.Vec3d(*[float(value) for value in CAD_INTAKE_PIVOT])
                    )
                part = np.load(SPLIT_CAD_ASSETS[group])
                part_vertices = np.asarray(part["vertices"], dtype=np.float32)
                part_faces = np.asarray(part["faces"], dtype=np.int32)
                if group == "hopper_base":
                    build_hopper_visual(
                        sb, f"{path}/CAD", part_vertices, part_faces,
                        f"{self.root_path}/bed_tilt_body/CAD", BED_PIVOT,
                    )
                else:
                    build_cad_visual(
                        sb, f"{path}/CAD", group, part_vertices, part_faces,
                        pivot=CAD_INTAKE_PIVOT if group == "intake" else None,
                    )
                if group in (
                    "intake", "hopper_horizontal", "hopper_vertical", "shooter_retract"
                ):
                    UsdPhysics.RigidBodyAPI.Apply(xform.GetPrim())
                    UsdPhysics.MassAPI.Apply(xform.GetPrim()).CreateMassAttr(0.75)
                    link_rb = sb.PhysxSchema.PhysxRigidBodyAPI.Apply(xform.GetPrim())
                    # mechanism links ride the chassis at the same speeds
                    link_rb.CreateEnableCCDAttr(False)

            intake_joint = UsdPhysics.RevoluteJoint.Define(
                stage, f"{self.root_path}/joints/intake_fold"
            )
            intake_joint.CreateBody0Rel().SetTargets([self.chassis_path])
            intake_joint.CreateBody1Rel().SetTargets([CAD_INTAKE_PATH])
            intake_joint.CreateAxisAttr("Y")
            intake_joint.CreateLowerLimitAttr(INTAKE_STOW_ANGLE_DEG)
            intake_joint.CreateUpperLimitAttr(0.0)
            intake_joint.CreateLocalPos0Attr(
                Gf.Vec3f(*[float(value) for value in CAD_INTAKE_PIVOT])
            )
            intake_joint.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
            intake_drive = UsdPhysics.DriveAPI.Apply(intake_joint.GetPrim(), "angular")
            intake_drive.CreateTypeAttr("force")
            intake_drive.CreateTargetPositionAttr(0.0)
            intake_drive.CreateStiffnessAttr(math.radians(FOLD_DRIVE[0]))
            intake_drive.CreateDampingAttr(math.radians(FOLD_DRIVE[1]))
            intake_drive.CreateMaxForceAttr(FOLD_DRIVE[2])
            sb.PhysxSchema.PhysxJointAPI.Apply(
                intake_joint.GetPrim()
            ).CreateMaxJointVelocityAttr(abs(INTAKE_STOW_ANGLE_DEG) * INTAKE_EXTENSION_PER_S)

            for path, joint_name, axis, lower in (
                (CAD_HORIZONTAL_PATH, "horizontal_retract", "X", -CAD_HORIZONTAL_RETRACT_M),
                (CAD_VERTICAL_PATH, "vertical_lower", "Z", -CAD_VERTICAL_LOWER_M),
                (CAD_SHOOTER_RETRACT_PATH, "shooter_lower", "Z", -CAD_SHOOTER_LOWER_M),
            ):
                joint = UsdPhysics.PrismaticJoint.Define(
                    stage, f"{self.root_path}/joints/{joint_name}"
                )
                joint.CreateBody0Rel().SetTargets([self.chassis_path])
                joint.CreateBody1Rel().SetTargets([path])
                joint.CreateAxisAttr(axis)
                joint.CreateLowerLimitAttr(lower)
                joint.CreateUpperLimitAttr(0.0)
                joint.CreateLocalPos0Attr(Gf.Vec3f(0.0, 0.0, 0.0))
                joint.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
                # Isaac's conservative default joint-speed cap left the visual
                # link ~63 mm behind its target during the compact animation.
                # The real linear actuators complete this short stroke quickly.
                sb.PhysxSchema.PhysxJointAPI.Apply(
                    joint.GetPrim()
                ).CreateMaxJointVelocityAttr(1.0)
                drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "linear")
                drive.CreateTypeAttr("force")
                drive.CreateTargetPositionAttr(0.0)
                drive.CreateStiffnessAttr(3200.0)
                drive.CreateDampingAttr(180.0)
                drive.CreateMaxForceAttr(2600.0)
            robot_visual_faces = sum(
                len(np.load(path)["faces"]) for path in SPLIT_CAD_ASSETS.values()
            )
        else:
            visual = sb._mesh(
                f"{self.chassis_path}/CADVisual", vertices[faces], (0.62, 0.65, 0.69, 1.0)
            )
            sb.UsdShade.MaterialBindingAPI.Apply(visual).Bind(cad_material)

        # Blue-alliance bumper: two removable C-shaped soft assemblies.
        # Each has one full front/back pad and two half-side returns; together
        # they wrap just outside the native CAD's rigid lower perimeter.
        rail_center = BUMPER_OUTER_HALF_M - BUMPER_DEPTH_M * 0.5
        cx = BUMPER_CENTER_X_M
        front_c_blocks = [
            _box_triangles(
                (BUMPER_DEPTH_M * 0.5, BUMPER_OUTER_HALF_M, BUMPER_HALF_HEIGHT_M),
                (rail_center + cx, 0.0, BUMPER_CENTER_Z_M),
            ),
            _box_triangles(
                (rail_center * 0.5, BUMPER_DEPTH_M * 0.5, BUMPER_HALF_HEIGHT_M),
                (rail_center * 0.5 + cx, rail_center, BUMPER_CENTER_Z_M),
            ),
            _box_triangles(
                (rail_center * 0.5, BUMPER_DEPTH_M * 0.5, BUMPER_HALF_HEIGHT_M),
                (rail_center * 0.5 + cx, -rail_center, BUMPER_CENTER_Z_M),
            ),
        ]
        rear_c_blocks = [
            _box_triangles(
                (BUMPER_DEPTH_M * 0.5, BUMPER_OUTER_HALF_M, BUMPER_HALF_HEIGHT_M),
                (-rail_center + cx, 0.0, BUMPER_CENTER_Z_M),
            ),
            _box_triangles(
                (rail_center * 0.5, BUMPER_DEPTH_M * 0.5, BUMPER_HALF_HEIGHT_M),
                (-rail_center * 0.5 + cx, rail_center, BUMPER_CENTER_Z_M),
            ),
            _box_triangles(
                (rail_center * 0.5, BUMPER_DEPTH_M * 0.5, BUMPER_HALF_HEIGHT_M),
                (-rail_center * 0.5 + cx, -rail_center, BUMPER_CENTER_Z_M),
            ),
        ]
        bumper_blocks = front_c_blocks + rear_c_blocks
        bumper_material = sb._preview_material("bumper_robot_blue", BUMPER_BLUE_RGBA)
        for index, blocks in enumerate((front_c_blocks, rear_c_blocks)):
            bumper_visual = sb._mesh(
                f"{self.chassis_path}/Bumper/{'Front' if index == 0 else 'Rear'}C",
                np.concatenate(blocks),
                BUMPER_BLUE_RGBA,
            )
            sb.UsdShade.MaterialBindingAPI.Apply(bumper_visual).Bind(bumper_material)

        # Physically realizable onboard cameras.  Intake and shooter cameras
        # are children of their moving rigid links; navigation is a chassis
        # child.  Their invisible conservative housing colliders therefore
        # follow the same compact/deploy motion as the real mounts.
        for name, spec in CAMERA_RIG.items():
            camera_root = f"{spec['parent_path']}/Sensors/Cameras"
            UsdGeom.Xform.Define(stage, camera_root)
            mount_path = f"{camera_root}/{name}"
            UsdGeom.Xform.Define(stage, mount_path)
            build_camera_visual(sb, mount_path, spec)
            housing = sb._mesh(
                f"{mount_path}/HousingCollider",
                _box_triangles(
                    spec["housing_half_extents"], spec["housing_center"]
                ),
                (0.1, 0.8, 0.2, 0.12),
                collision=True,
            )
            UsdPhysics.MeshCollisionAPI.Apply(housing).CreateApproximationAttr(
                "convexHull"
            )
            housing_physx = sb.PhysxSchema.PhysxCollisionAPI.Apply(housing)
            housing_physx.CreateContactOffsetAttr(0.004)
            housing_physx.CreateRestOffsetAttr(0.001)
            housing.GetAttribute("visibility").Set(
                "inherited" if sb.debug_colliders else "invisible"
            )
            camera = UsdGeom.Camera.Define(stage, f"{mount_path}/OpticalCamera")
            camera.CreateHorizontalApertureAttr(CAMERA_HORIZONTAL_APERTURE_MM)
            camera.CreateVerticalApertureAttr(
                CAMERA_HORIZONTAL_APERTURE_MM
                * CAMERA_RESOLUTION[1]
                / CAMERA_RESOLUTION[0]
            )
            camera.CreateFocalLengthAttr(
                CAMERA_HORIZONTAL_APERTURE_MM
                / (
                    2.0
                    * math.tan(math.radians(float(spec["hfov_deg"])) * 0.5)
                )
            )
            camera.CreateClippingRangeAttr(Gf.Vec2f(0.04, 100.0))
            camera.AddTranslateOp().Set(Gf.Vec3d(*spec["position"]))
            w, x, y, z = camera_orientation_wxyz(spec["direction"])
            camera.AddOrientOp().Set(
                Gf.Quatf(float(w), float(x), float(y), float(z))
            )

        # Folding storage cage/net.  Curve nodes are updated by a four-bar
        # kinematic model; there is no uniform scale shortcut.
        storage = UsdGeom.Xform.Define(stage, STORAGE_XFORM_PATH)
        storage.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, STORAGE_PIVOT_Z_M))
        white_net = sb._preview_material("competition_robot_net_white", (0.82, 0.84, 0.86, 1.0))
        black_net = sb._preview_material("competition_robot_net_black", (0.015, 0.018, 0.022, 1.0))
        silver = sb._preview_material("competition_robot_frame_silver", (0.68, 0.72, 0.75, 1.0))

        def net_curves(path: str, segments: list[tuple[tuple[float, float, float],
                                                        tuple[float, float, float]]],
                       width: float, material: Any, color: tuple[float, float, float]) -> None:
            curves = UsdGeom.BasisCurves.Define(stage, path)
            points = [Gf.Vec3f(*point) for segment in segments for point in segment]
            curves.CreateTypeAttr(UsdGeom.Tokens.linear)
            curves.CreateWrapAttr(UsdGeom.Tokens.nonperiodic)
            curves.CreateCurveVertexCountsAttr([2] * len(segments))
            curves.CreatePointsAttr(points)
            curves.CreateWidthsAttr([width] * len(points))
            curves.SetWidthsInterpolation(UsdGeom.Tokens.vertex)
            curves.CreateDisplayColorPrimvar(UsdGeom.Tokens.constant).Set([Gf.Vec3f(*color)])
            sb.UsdShade.MaterialBindingAPI.Apply(curves.GetPrim()).Bind(material)

        # These procedural storage overlays (white side net, black top net, silver
        # four-bar linkage) duplicate what the real CAD already contains.  When
        # the CAD is shown they must NOT be created at all: MakeInvisible on their
        # parent Xform does not hide BasisCurves children under PhysX Fabric
        # (inherited visibility is not flat-cached), so they leaked into the view
        # as stray white/silver curves near the base.
        if INCLUDE_PROCEDURAL_MECHANISMS:
            side_segments, top_segments, linkage_segments, _ = _storage_curve_segments(
                STORAGE_EXTENDED_POSITION
            )
            net_curves(
                STORAGE_SIDE_NET_PATH, side_segments, 0.007,
                white_net, (0.82, 0.84, 0.86),
            )
            net_curves(
                STORAGE_TOP_NET_PATH, top_segments, 0.009,
                black_net, (0.015, 0.018, 0.022),
            )
            net_curves(
                STORAGE_LINKAGE_PATH, linkage_segments, 0.018,
                silver, (0.68, 0.72, 0.75),
            )

        # The real reference net is not a rigid rectangular lid.  It is a loose,
        # knotted black rope net tied only to the four upper board corners.  Its
        # rear pair is higher than the front pair, and both the free edges and
        # centre hang visibly into the hopper (as in the supplied robot photos).
        # The four net knots belong to two different moving links, so the net
        # cannot inherit either link transform.  Keep it in chassis-local space
        # and update all ropes/knots from the two joint positions together.
        UsdGeom.Xform.Define(stage, NET_VISUAL_ROOT)
        net_corners = NET_EXTENDED_CORNERS.copy()
        ropes = UsdGeom.BasisCurves.Define(stage, f"{NET_VISUAL_ROOT}/Ropes")
        ropes.CreateTypeAttr(UsdGeom.Tokens.linear)
        ropes.CreateWrapAttr(UsdGeom.Tokens.nonperiodic)
        ropes.CreateCurveVertexCountsAttr(list(CURVE_COUNTS))
        ropes.CreatePointsAttr(sb.Vt.Vec3fArray.FromNumpy(rope_points(net_corners)))
        ropes.CreateWidthsAttr([ROPE_DIAMETER_M])
        ropes.SetWidthsInterpolation(UsdGeom.Tokens.constant)
        ropes.CreateDisplayColorPrimvar(UsdGeom.Tokens.constant).Set([Gf.Vec3f(.018, .020, .024)])
        sb.UsdShade.MaterialBindingAPI.Apply(ropes.GetPrim()).Bind(black_net)
        # Small knots make the four actual attachment points readable in the
        # viewport and guarantee that no edge appears to float off a board.
        for anchor_index, anchor in enumerate(net_corners):
            knot = UsdGeom.Sphere.Define(
                stage, f"{NET_VISUAL_ROOT}/CornerKnot_{anchor_index}"
            )
            knot.CreateRadiusAttr(0.008)
            knot.AddTranslateOp().Set(Gf.Vec3d(*[float(value) for value in anchor]))
            knot.CreateDisplayColorPrimvar(UsdGeom.Tokens.constant).Set(
                [Gf.Vec3f(0.018, 0.020, 0.024)]
            )
            sb.UsdShade.MaterialBindingAPI.Apply(knot.GetPrim()).Bind(black_net)

        # Silver shooter cage overlay.  Another procedural duplicate of the real
        # CAD shooter - only build it with the procedural mechanisms, since a
        # BasisCurves overlay cannot be reliably hidden under Fabric.
        if INCLUDE_PROCEDURAL_MECHANISMS:
            shooter_frame: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = []
            for y in (-0.325, 0.325):
                shooter_frame.extend([
                    ((-0.47, y, 0.30), (-0.47, y, 0.69)),
                    ((-0.47, y, 0.69), (-0.08, y, 0.62)),
                    ((-0.08, y, 0.62), (-0.08, y, 0.30)),
                    ((-0.47, y, 0.30), (-0.08, y, 0.30)),
                    ((-0.47, y, 0.30), (-0.08, y, 0.62)),
                ])
            for x, z in [(-0.47, 0.30), (-0.47, 0.69), (-0.08, 0.30), (-0.08, 0.62)]:
                shooter_frame.append(((x, -0.325, z), (x, 0.325, z)))
            net_curves(
                f"{self.chassis_path}/ShooterMetalCage", shooter_frame, 0.018,
                silver, (0.68, 0.72, 0.75),
            )

        # The large intake board is part of the same square->triangle mode
        # change described by the real robot: it folds up/in when compact and
        # swings out underneath the Weidai when the storage/net extends.
        intake_motion = UsdGeom.Xform.Define(stage, INTAKE_XFORM_PATH)
        intake_motion.AddTranslateOp().Set(Gf.Vec3d(0.30, 0.0, 0.24))
        intake_motion.AddRotateYOp().Set(0.0)
        # Same as the storage nets: this procedural board+roller overlay duplicates
        # the real CAD intake and, because parent MakeInvisible does not flat-cache
        # to its children under Fabric, would otherwise leak into view.  Only build
        # it when the procedural mechanisms are actually requested.
        if INCLUDE_PROCEDURAL_MECHANISMS:
            intake_board = sb._mesh(
                f"{INTAKE_XFORM_PATH}/BlackIntakeBoard",
                _box_triangles((0.17, 0.29, 0.018), (0.17, 0.0, -0.115)),
                (0.018, 0.022, 0.028, 1.0),
            )
            sb.UsdShade.MaterialBindingAPI.Apply(intake_board).Bind(black_net)
            intake_roller = UsdGeom.Cylinder.Define(
                stage, f"{INTAKE_XFORM_PATH}/IntakeRoller"
            )
            intake_roller.CreateAxisAttr("Y")
            intake_roller.CreateRadiusAttr(0.045)
            intake_roller.CreateHeightAttr(0.62)
            intake_roller.AddTranslateOp().Set(Gf.Vec3d(0.31, 0.0, -0.155))
            intake_roller.CreateDisplayColorPrimvar(UsdGeom.Tokens.constant).Set(
                [Gf.Vec3f(0.015, 0.018, 0.022)]
            )
            sb.UsdShade.MaterialBindingAPI.Apply(intake_roller.GetPrim()).Bind(black_net)

        # (Removed: 3 black "accent" rollers.  They were a procedural overlay on
        # the shooter whose typeless parent prim never took the MakeInvisible, so
        # they showed through as floating black rollers.  The silver CAD body
        # already contains the real shooter, so they are simply not created.)

        # Show only the full reference CAD: hide the procedural overlay mechanisms
        # (they duplicate hopper/intake/shooter that the CAD already contains).
        if not INCLUDE_PROCEDURAL_MECHANISMS:
            for _overlay in (
                STORAGE_XFORM_PATH, INTAKE_XFORM_PATH,
                f"{self.chassis_path}/ShooterMetalCage",
                f"{self.chassis_path}/BlackAccents",
            ):
                _prim = stage.GetPrimAtPath(_overlay)
                if _prim and _prim.IsValid():
                    UsdGeom.Imageable(_prim).MakeInvisible()

        # Chassis envelope and enclosed hopper.            Intake enters through
        # the central throat in the +X wall; balls then remain dynamic and stack,
        # collide and jam naturally instead of being pinned to software slots.
        # Moving storage container (Weidai).  FUEL is held purely
        # by these colliders that match the real hopper boards - there are no
        # velocity "walls".  Balls fill the whole volume from just above the
        # roller bed (HOPPER_FLOOR_Z) up to the supports, where the compliant
        # net forms the lid.  The +X front is split around the intake throat.
        fz = HOPPER_FLOOR_Z
        wtop = HOPPER_WALL_TOP_M
        wcz, whz = 0.5 * (fz + wtop), 0.5 * (wtop - fz)
        # Curves and compliant tiles share their knots, sag and span. The two
        # side curtains fold flat when the roof meets the horizontal board.
        net_suspension.build_supports(sb, self.root_path, CAD_VERTICAL_PATH, NET_SUPPORT_ROOT)
        net_collision_blocks = _four_corner_soft_net_collision_blocks(net_corners)
        net_collision_blocks.extend(_net_side_panels())
        compact_net_corners = net_corners.copy()
        compact_net_corners[:2, 2] -= CAD_VERTICAL_LOWER_M
        compact_net_corners[2:, 0] -= CAD_HORIZONTAL_RETRACT_M
        compact_net_collision_blocks = _four_corner_soft_net_collision_blocks(
            compact_net_corners
        )
        base_collision_blocks = [
            _box_triangles((.20, .36, .010), (.06, 0., fz - .010)),
            _box_triangles((.012, .34, .087), (-.129, 0., .422)),
            _box_triangles((.035, .018, whz), (-.115, .352, wcz)),
            _box_triangles((.035, .018, whz), (-.115, -.352, wcz)),
            _box_triangles((.018, .36, .120), (.507, 0., .420)),
            _box_triangles((.1646, .335, .010), (.0246, 0., .727)),
            # Upper rear sheet in hopper_vertical.npz, x=-154.58 to
            # -151.58 mm. Its perforations are smaller than a FUEL ball.
            # The lower wall already covers the feed side up to z=.509.
            _box_triangles((.0015, .331, .090), (-.15308, 0., .640)),
        ]
        upper_side_board_start = len(base_collision_blocks)
        base_collision_blocks.extend(
            _box_triangles(half, center)
            for half, center in UPPER_SIDE_BOARD_COLLIDERS
        )
        upper_side_board_stop = len(base_collision_blocks)
        front_side_post_start = len(base_collision_blocks)
        base_collision_blocks.extend(
            _box_triangles(half, center)
            for half, center in FRONT_SIDE_POST_COLLIDERS
        )
        # Match the moving 582 mm sheets, continuing down to the intake
        # guides. Only the short returns behind x = -80 mm stay fixed.
        base_collision_blocks.extend(
            _box_triangles((.291, .008, .194), (.209, sign * .342, .339))
            for sign in (-1., 1.)
        )
        front_side_post_stop = len(base_collision_blocks)
        feeder_tunnel_start = len(base_collision_blocks)
        base_collision_blocks.extend(
            _box_triangles(half, center)
            for half, center in FEEDER_TUNNEL_COLLIDERS
        )
        feeder_tunnel_stop = len(base_collision_blocks)
        shooter_cage_start = len(base_collision_blocks)
        base_collision_blocks.extend(
            _box_triangles(half, center)
            for half, center in SHOOTER_CAGE_COLLIDERS
        )
        shooter_cage_stop = len(base_collision_blocks)
        belly_pan_start = len(base_collision_blocks)
        base_collision_blocks.append(_box_triangles(*BELLY_PAN_COLLIDER))
        belly_pan_stop = len(base_collision_blocks)
        net_collision_start = len(base_collision_blocks)
        net_collision_stop = net_collision_start + len(net_collision_blocks)
        compact_net_start = net_collision_stop
        compact_net_stop = compact_net_start + len(compact_net_collision_blocks)
        collision_blocks = (
            base_collision_blocks + net_collision_blocks
            + compact_net_collision_blocks + bumper_blocks
        )
        chassis_collider_count = compact_net_stop
        UsdGeom.Xform.Define(stage, NET_COMPACT_COLLIDER_ROOT)

        bumper_physics = sb.UsdShade.Material.Define(
            stage, "/World/PhysicsMaterials/CompetitionRobotSoftBumper"
        )
        bumper_api = UsdPhysics.MaterialAPI.Apply(bumper_physics.GetPrim())
        # Low friction so FUEL slides off the bumper skirt instead of gripping and
        # getting dragged/stuck; a little restitution nudges balls away from it.
        bumper_api.CreateStaticFrictionAttr(0.30)
        bumper_api.CreateDynamicFrictionAttr(0.22)
        bumper_api.CreateRestitutionAttr(0.10)
        # A smooth facing on the lower edge lets compressed foam slide.
        # The default average would largely inherit the grip of FUEL rubber.
        sb.PhysxSchema.PhysxMaterialAPI.Apply(
            bumper_physics.GetPrim()).CreateFrictionCombineModeAttr("min")
        skirt = sb.UsdShade.Material.Define(stage, "/World/PhysicsMaterials/UnderbodyLip")
        face = UsdPhysics.MaterialAPI.Apply(skirt.GetPrim())
        face.CreateStaticFrictionAttr(.16)
        face.CreateDynamicFrictionAttr(.12)
        face.CreateRestitutionAttr(0.)
        flex = sb.PhysxSchema.PhysxMaterialAPI.Apply(skirt.GetPrim())
        flex.CreateFrictionCombineModeAttr("min")
        # Effective contact stiffness and damping, pending physical calibration.
        flex.CreateCompliantContactStiffnessAttr(3200.)
        flex.CreateCompliantContactDampingAttr(65.)
        rubber = (.028, .033, .038, 1.)
        finish = sb._preview_material("underbody_lip", rubber)
        rails = list(underbody_rails())
        for idx, (half, center) in enumerate(rails):
            lip = sb._mesh(f"{self.chassis_path}/Underbody/Lip_{idx}",
                           _box_triangles(half, center), rubber, collision=True)
            UsdPhysics.MeshCollisionAPI.Apply(lip).CreateApproximationAttr("convexHull")
            contact = sb.PhysxSchema.PhysxCollisionAPI.Apply(lip)
            contact.CreateContactOffsetAttr(.004)
            contact.CreateRestOffsetAttr(.001)
            binding = sb.UsdShade.MaterialBindingAPI.Apply(lip)
            binding.Bind(finish)
            binding.Bind(skirt, materialPurpose="physics")
        net_physics = sb.UsdShade.Material.Define(
            stage, "/World/PhysicsMaterials/RobotStorageNet"
        )
        net_api = UsdPhysics.MaterialAPI.Apply(net_physics.GetPrim())
        net_api.CreateStaticFrictionAttr(0.38)
        net_api.CreateDynamicFrictionAttr(0.28)
        net_api.CreateRestitutionAttr(0.06)
        # The damped net material yields under the FUEL pile. The rendered
        # ropes follow local compression using the cached ball sensors.
        try:
            net_physx = sb.PhysxSchema.PhysxMaterialAPI.Apply(net_physics.GetPrim())
            net_physx.CreateCompliantContactStiffnessAttr(12000.0)
            net_physx.CreateCompliantContactDampingAttr(250.0)
        except Exception as exc:  # pragma: no cover - schema availability guard
            print(f"compliant net contacts unavailable: {exc}", flush=True)
        for index, triangles in enumerate(collision_blocks):
            if index == 4:
                collider_path = f"{CAD_HORIZONTAL_PATH}/Colliders/FrontBoard"
            elif index in (1, 2, 3):
                collider_path = f"{CAD_HOPPER_BASE_PATH}/Colliders/Wall_{index}"
            elif index == 5:
                collider_path = f"{CAD_VERTICAL_PATH}/Colliders/UpperBoard"
            elif index == 6:
                collider_path = f"{CAD_VERTICAL_PATH}/Colliders/UpperRearSheet"
            elif upper_side_board_start <= index < upper_side_board_stop:
                # These are the two tall upper hopper sheets.  They ride the
                # vertical link and therefore lower below trench clearance in
                # compact mode instead of remaining as static invisible walls.
                collider_path = (
                    f"{CAD_VERTICAL_PATH}/Colliders/"
                    f"UpperSideBoard_{index-upper_side_board_start:02d}"
                )
            elif front_side_post_start <= index < front_side_post_stop:
                collider_path = (
                    f"{CAD_HORIZONTAL_PATH}/Colliders/"
                    f"FrontSidePost_{index-front_side_post_start:02d}"
                )
            elif feeder_tunnel_start <= index < feeder_tunnel_stop:
                feeder_index = index - feeder_tunnel_start
                collider_path = f"{CAD_HOPPER_BASE_PATH}/Colliders/FeederTunnel_{feeder_index:02d}"
            elif shooter_cage_start <= index < shooter_cage_stop:
                collider_path = (
                    f"{CAD_SHOOTER_RETRACT_PATH}/Colliders/"
                    f"ShooterCage_{index-shooter_cage_start:02d}"
                )
            elif belly_pan_start <= index < belly_pan_stop:
                collider_path = f"{self.chassis_path}/Colliders/BellyPan"
            elif net_collision_start <= index < net_collision_stop:
                # The net lid also rides the vertical link so it drops below the
                # trench height when compact instead of staying up at 0.73 m.
                tile = index - net_collision_start
                panel = net_suspension.panel_for_tile(tile)
                parent = (f"{NET_SUPPORT_ROOT}/{panel.name}" if panel else
                          f"{CAD_VERTICAL_PATH}/NetColliders")
                collider_path = f"{parent}/C{tile:02d}"
            elif compact_net_start <= index < compact_net_stop:
                collider_path = f"{NET_COMPACT_COLLIDER_ROOT}/C{index-compact_net_start:02d}"
            else:
                collider_path = f"{self.chassis_path}/Colliders/C{index:02d}"
            prim = sb._mesh(
                collider_path,
                triangles,
                (0.1, 0.8, 0.2, 0.12),
                collision=True,
            )
            UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
            # The default ~20 mm contact envelope on both the robot and field
            # inflated a real 18-29 mm trench gap into an invisible collision.
            # Millimetre-scale offsets match these detailed rigid mechanisms
            # while retaining a positive rest separation (no tunnelling).
            physx_collision = sb.PhysxSchema.PhysxCollisionAPI.Apply(prim)
            physx_collision.CreateContactOffsetAttr(0.004)
            physx_collision.CreateRestOffsetAttr(0.001)
            if net_collision_start <= index < compact_net_stop:
                sb.UsdShade.MaterialBindingAPI.Apply(prim).Bind(
                    net_physics, materialPurpose="physics"
                )
            elif index >= chassis_collider_count:
                sb.UsdShade.MaterialBindingAPI.Apply(prim).Bind(
                    bumper_physics, materialPurpose="physics"
                )
            prim.GetAttribute("visibility").Set(
                "inherited" if sb.debug_colliders else "invisible"
            )
            if compact_net_start <= index < compact_net_stop:
                UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(False)

        if not use_split_cad:
            raise RuntimeError("Driven rollers require the split competition CAD mechanisms")
        build_rollers(sb, self.root_path, CAD_INTAKE_PIVOT)
        wheel_material = sb.UsdShade.Material.Define(
            stage, "/World/PhysicsMaterials/CompetitionRobotWheelRubber"
        )
        wheel_api = UsdPhysics.MaterialAPI.Apply(wheel_material.GetPrim())
        wheel_api.CreateStaticFrictionAttr(1.05)
        wheel_api.CreateDynamicFrictionAttr(0.90)
        wheel_api.CreateRestitutionAttr(0.0)

        for name in MODULE_ORDER:
            module_center = cad_module_center(name)
            steer_path = f"{self.root_path}/module_{name}"
            steer = UsdGeom.Xform.Define(stage, steer_path)
            steer.AddTranslateOp().Set(Gf.Vec3d(*module_center))
            UsdPhysics.RigidBodyAPI.Apply(steer.GetPrim())
            UsdPhysics.MassAPI.Apply(steer.GetPrim()).CreateMassAttr(0.5)
            sb.PhysxSchema.PhysxRigidBodyAPI.Apply(steer.GetPrim())

            steer_joint = UsdPhysics.RevoluteJoint.Define(
                stage, f"{steer_path}/steer_{name}"
            )
            steer_joint.CreateBody0Rel().SetTargets([self.chassis_path])
            steer_joint.CreateBody1Rel().SetTargets([steer_path])
            steer_joint.CreateAxisAttr("Z")
            steer_joint.CreateLocalPos0Attr(Gf.Vec3f(*module_center))
            steer_joint.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
            steer_drive = UsdPhysics.DriveAPI.Apply(steer_joint.GetPrim(), "angular")
            steer_drive.CreateTypeAttr("force")
            steer_drive.CreateTargetPositionAttr(0.0)
            steer_drive.CreateStiffnessAttr(220.0)
            steer_drive.CreateDampingAttr(22.0)
            steer_drive.CreateMaxForceAttr(45.0)

            wheel_path = f"{self.root_path}/wheel_{name}"
            wheel = UsdGeom.Xform.Define(stage, wheel_path)
            wheel.AddTranslateOp().Set(Gf.Vec3d(*module_center))
            UsdPhysics.RigidBodyAPI.Apply(wheel.GetPrim())
            UsdPhysics.MassAPI.Apply(wheel.GetPrim()).CreateMassAttr(1.0)
            sb.PhysxSchema.PhysxRigidBodyAPI.Apply(wheel.GetPrim())
            cylinder = UsdGeom.Cylinder.Define(stage, f"{wheel_path}/collider")
            cylinder.CreateAxisAttr("Y")
            cylinder.CreateRadiusAttr(WHEEL_RADIUS_M)
            cylinder.CreateHeightAttr(0.045)
            cylinder.CreateDisplayColorPrimvar(UsdGeom.Tokens.constant).Set(
                [Gf.Vec3f(0.035, 0.035, 0.04)]
            )
            UsdPhysics.CollisionAPI.Apply(cylinder.GetPrim())
            sb.UsdShade.MaterialBindingAPI.Apply(cylinder.GetPrim()).Bind(
                wheel_material, materialPurpose="physics"
            )
            cylinder.GetPrim().GetAttribute("visibility").Set("invisible")

            drive_joint = UsdPhysics.RevoluteJoint.Define(
                stage, f"{wheel_path}/drive_{name}"
            )
            drive_joint.CreateBody0Rel().SetTargets([steer_path])
            drive_joint.CreateBody1Rel().SetTargets([wheel_path])
            drive_joint.CreateAxisAttr("Y")
            drive_joint.CreateLocalPos0Attr(Gf.Vec3f(0.0, 0.0, 0.0))
            drive_joint.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
            drive = UsdPhysics.DriveAPI.Apply(drive_joint.GetPrim(), "angular")
            drive.CreateTypeAttr("force")
            drive.CreateTargetVelocityAttr(0.0)
            drive.CreateStiffnessAttr(0.0)
            drive.CreateDampingAttr(9.0)
            drive.CreateMaxForceAttr(6.5)

        return {
            "robot_name": "Competition Robot (Reference Robot CAD)",
            "robot_visual_triangles": int(robot_visual_faces),
            "robot_split_cad_mechanisms": bool(use_split_cad),
            "robot_visual_vertices": int(len(vertices)),
            "robot_chassis_colliders": len(collision_blocks) + len(rails),
            "robot_underbody_rails": len(rails),
            "robot_bumper_assemblies": 2,
            "robot_bumper_collision_pads": len(bumper_blocks),
            "robot_bumper_zone_m": [BUMPER_BOTTOM_M, BUMPER_TOP_M],
            "robot_bumper_continuous": True,
            "robot_bumper_alliance": "blue",
            "robot_bumper_profile": "front and rear C-shaped external soft assemblies",
            "robot_camera_resolution": list(CAMERA_RESOLUTION),
            "robot_camera_rate_hz": CAMERA_RATE_HZ,
            "robot_camera_rig_revision": CAMERA_RIG_REVISION,
            "robot_camera_baseline": list(CAMERA_BASELINE_NAMES),
            "robot_camera_surround": list(CAMERA_SURROUND_NAMES),
            "robot_camera_surround_revision": CAMERA_SURROUND_REVISION,
            "robot_camera_ablation": list(CAMERA_ABLATION_NAMES),
            "robot_camera_max_envelope_z_m": max(
                float(spec["compact_top_m"])
                for spec in CAMERA_RIG.values()
            ),
            "robot_storage_net": "gravity-suspended rope roof with six spring sections and two yielding sides",
            "robot_storage_motion": "reference-style four-bar compact -> raised horizontal carriage; intake below",
            "robot_storage_height_m": [STORAGE_LOWERED_TOP_M, STORAGE_EXTENDED_TOP_M],
            "robot_trench_clearance_m": 22.25 * 0.0254,
            "robot_wheels": 4,
            "powered_rollers": len(ROLLERS),
            "physics_contract": GUARDED_PHYSICS_CONTRACT,
            "robot_mass_kg": ROBOT_MASS_KG,
            "robot_articulated": True,
            "robot_drive": "competition four-module swerve",
            "robot_control": "calibrated shooter + moving-aim vector compensation",
        }


def _ramped_turn_scale(speed_scale: float) -> float:
    """Turn authority follows the translation ramp so heading control keeps
    pace with travel speed (both reach 1.0 together)."""
    span = max(1e-6, 1.0 - KEYBOARD_TRANSLATION_SCALE)
    f = (float(speed_scale) - KEYBOARD_TRANSLATION_SCALE) / span
    f = max(0.0, min(1.0, f))
    return KEYBOARD_TURN_SCALE + (1.0 - KEYBOARD_TURN_SCALE) * f


class CompetitionRobotController:
    # Policy trials may raise translation independently of the yaw calibration.
    # The default keyboard and solo control paths retain their existing mapping.
    keyboard_translation_scale = KEYBOARD_TRANSLATION_SCALE

    def __init__(
        self,
        alliance_lock: str | None = None,
        usd_root_path: str = ROBOT_ROOT_PATH,
        guarded: bool = True,
    ):
        if alliance_lock is not None and alliance_lock not in HUB_TARGETS:
            raise ValueError(f"unknown alliance lock: {alliance_lock!r}")
        self.alliance_lock = alliance_lock
        self.large_hopper = False
        self.score_roller_scale = 1.0
        self.compressed_shot = None
        self.sender_commands = None
        self.match_ferry = False
        self.ferry_target_y_m = self.ferry_lane_x_m = 0.
        self.fold_drive = FOLD_DRIVE if guarded else LEGACY_FOLD_DRIVE
        # Vectorized RL clones the robot under /World/envs/env_i/...; every
        # absolute USD path the controller touches is rebased onto this root
        # so mechanism visuals and the net collision swap hit THIS robot.
        self.usd_root_path = usd_root_path
        self.articulation: Any = None
        self.control = CalibratedRobotControl()
        self.state_machine = ShooterStateMachine(
            cooldown_s=SHOOTER_COOLDOWN_S,
            yaw_tolerance_deg=AUTO_ALIGN_TOLERANCE_DEG,
            max_speed_mps=SCORE_FIRE_MAX_SPEED_MPS,
            max_yaw_rate_dps=FIRE_MAX_YAW_RATE_DPS,
        )
        self._steer_indices: dict[str, int] = {}
        self._drive_indices: dict[str, int] = {}
        self._mechanism_indices: dict[str, int] = {}
        self.preload_slots = _hopper_slots()
        self.magazine: list[int] = []
        self.captured_indices: set[int] = set()
        self.intake_transit: dict[int, int] = {}
        self.feeder_queue: list[int] = []
        self.pen_reserved: set[int] = set()
        self.intake_on = False
        self.intake_retry_enabled = True
        self.last_shot_time = -1.0
        self.last_aim_solution: dict[str, Any] = {}
        self.shots_fired = 0
        self.balls_collected = 0
        self.volleys_fired = 0
        self.last_fired_indices: list[int] = []
        self._muzzle_watch: set[int] = set()
        self._last_module_angles = {name: 0.0 for name in MODULE_ORDER}
        self._driver_field_velocity = np.zeros(2, dtype=np.float32)
        self._driver_omega = 0.0
        self.retention_corrections = 0
        self.storage_position = STORAGE_EXTENDED_POSITION
        self.storage_target = STORAGE_EXTENDED_POSITION
        self.intake_extension = 1.0
        self.container_extension = 1.0
        self.mechanism_phase = "DEPLOYED"
        self.mechanism_transitions = 0
        self._last_rope_points: np.ndarray | None = None
        self._slides_in_motion = False
        self._net_collision_compact: bool | None = None
        self.compact_feeder_ready = True
        self._net_indices: list[int] = []
        self._motor_indices: dict[str, int] = {}
        self._reset_motors()

    def _reset_motors(self) -> None:
        self._feed = False
        self.pickup_clear_request = False
        self.slide_relief = False
        self.allow_loaded_clear = False
        self.pickup_prespin = False
        self._pickup_wait_ticks = 0
        self._wheel_mps = 0.0
        self._guide_mps = GUIDE_BASE_MPS
        self._intake_stall_s = 0.
        self._pitch_deg = 90.0
        self._muzzle_watch = set()
        self._previous_local: np.ndarray | None = None
        self._shot_events: list[int] = []
        self._shot_modes: list[str] = []
        self._wheel_mode = self._watched_mode = "score"
        self._ferry_release_until = -1.
        self.last_ferry_feed_xy = None
        self._single_started_s = None
        self._locked_hub: str | None = None
        self._score_hub: str | None = None
        self._score_start_load: int | None = None
        self._ticks_from_first_exit: int | None = None
        self._coast_ticks = 0
        self._feed_ticks = 0
        self._clear_bridge = False
        self.throat_retry_enabled = False
        self.throat_pulses = 0
        self._throat_id = None
        self._throat_ticks = 0
        self._clear_throat = False
        self.compact_feeder_ready = True

    def initialize(self, articulation: Any) -> None:
        self.articulation = articulation
        names = list(articulation.dof_names)
        for module in MODULE_ORDER:
            self._steer_indices[module] = names.index(f"steer_{module}")
            self._drive_indices[module] = names.index(f"drive_{module}")
        for joint_name in (
            "intake_fold", "horizontal_retract", "vertical_lower", "shooter_lower"
        ):
            if joint_name in names:
                self._mechanism_indices[joint_name] = names.index(joint_name)
        required = [r.joint for r in ROLLERS] + ["hood_pitch", "throat_gate", "bed_tilt"]
        net_joints = [s.name for s in net_suspension.SUPPORTS]
        missing = set(required + net_joints) - set(names)
        if missing:
            raise RuntimeError(
                "Template lacks physical roller joints. Rebuild with "
                "scripts/rl/export_env_template.py and select the new USD via --template."
            )
        self._net_indices = [names.index(name) for name in net_joints]
        self._motor_indices = {name: names.index(name) for name in required}
        count = len(names)
        kps = np.zeros(count, dtype=np.float32)
        kds = np.zeros(count, dtype=np.float32)
        for index in self._steer_indices.values():
            kps[index], kds[index] = 220.0, 22.0
        for index in self._drive_indices.values():
            kps[index], kds[index] = 0.0, 12.0
        for name, index in self._mechanism_indices.items():
            kps[index], kds[index] = self.fold_drive[:2] if name == "intake_fold" else (3200., 180.)
        for i, support in zip(self._net_indices, net_suspension.SUPPORTS):
            kps[i], kds[i] = support.stiffness, support.damping
        # A four-wide row loads the common drum at once. Recover axle speed
        # and hood position under that load without raising torque limits.
        for roller in ROLLERS:
            gain = 1.5 if roller.name == "launch_rear" else .45 if roller.group == "launch" else .35
            kds[self._motor_indices[roller.joint]] = gain
        hood = self._motor_indices["hood_pitch"]
        kps[hood], kds[hood] = 1350., 10.
        gate, bed = self._motor_indices["throat_gate"], self._motor_indices["bed_tilt"]
        kps[gate], kds[gate] = 8500., 75.
        kps[bed], kds[bed] = 400., 10.
        controller = articulation.get_articulation_controller()
        controller.set_gains(kps=kps, kds=kds)
        efforts = np.full(count, 9.0, dtype=np.float32)
        for index in self._steer_indices.values():
            efforts[index] = 45.0
        for name, index in self._mechanism_indices.items():
            efforts[index] = self.fold_drive[2] if name == "intake_fold" else 2600.
        for roller in ROLLERS:
            efforts[self._motor_indices[roller.joint]] = roller.torque_nm
        efforts[hood] = 50.
        efforts[gate], efforts[bed] = 120., 20.
        efforts[self._net_indices] = 60.
        try:
            controller.set_max_efforts(efforts)
        except AttributeError:
            articulation.set_max_efforts(efforts)

    def reset_match_state(self) -> None:
        """Reset EVERY piece of per-episode logic state (vectorized RL resets).

        Clears ball custody, feeder/intake pipelines, shooter FSM latches and
        cooldowns, drive slew memory, and counters - so nothing (including the
        internal driver velocity or a held fire request) leaks into the next
        episode.  Physical robot/FUEL poses are the caller's responsibility.
        """
        self.magazine = []
        self.captured_indices = set()
        self.intake_transit.clear()
        self.feeder_queue = []
        self.pen_reserved = set()
        self._muzzle_watch = set()
        self.intake_on = False
        self.last_shot_time = -1.0
        self.last_aim_solution = {}
        self.shots_fired = 0
        self.balls_collected = 0
        self.volleys_fired = 0
        self.retention_corrections = 0
        self.last_fired_indices = []
        self._reset_motors()
        self._command_rollers()
        # drive slew memory (field velocity + omega ramps)
        self._driver_field_velocity = np.zeros(2, dtype=np.float32)
        self._driver_omega = 0.0
        self._last_module_angles = {name: 0.0 for name in MODULE_ORDER}
        # fresh shooter FSM (drops hold/continuous latches and cooldown state)
        self.state_machine = ShooterStateMachine(
            cooldown_s=SHOOTER_COOLDOWN_S,
            yaw_tolerance_deg=AUTO_ALIGN_TOLERANCE_DEG,
            max_speed_mps=SCORE_FIRE_MAX_SPEED_MPS,
            max_yaw_rate_dps=FIRE_MAX_YAW_RATE_DPS,
        )

    def snap_storage_state(self, extended: bool) -> None:
        """Set the initial mechanism pose before the first live physics frame.

        This is only for MATCH staging/reset.  Runtime C/N commands continue to
        use :meth:`step_mechanisms` and therefore retain their physical motion.
        """

        value = 1.0 if extended else 0.0
        self.storage_target = (
            STORAGE_EXTENDED_POSITION if extended else STORAGE_LOWERED_POSITION
        )
        self.storage_position = self.storage_target
        self.container_extension = value
        self.intake_extension = value
        self.intake_on = bool(extended)
        self._slides_in_motion = False
        self.mechanism_phase = "DEPLOYED" if extended else "COMPACT"
        if self.articulation is not None and self._mechanism_indices:
            positions = self._np(self.articulation.get_joint_positions()).astype(
                np.float32, copy=True
            )
            targets = {
                "intake_fold": 0.0 if extended else math.radians(INTAKE_STOW_ANGLE_DEG),
                "horizontal_retract": 0.0 if extended else -CAD_HORIZONTAL_RETRACT_M,
                "vertical_lower": 0.0 if extended else -CAD_VERTICAL_LOWER_M,
                "shooter_lower": 0.0 if extended else -CAD_SHOOTER_LOWER_M,
            }
            for name, index in self._mechanism_indices.items():
                positions[index] = float(targets[name])
            # A stationary swerve command still chooses 0 or pi from the
            # measured angle. Stage all modules at the same physical pose so
            # the previous episode cannot change the first steering target.
            zero_joints = (*self._steer_indices.values(), *self._drive_indices.values(),
                           *self._motor_indices.values(), *self._net_indices)
            for index in zero_joints:
                positions[index] = 0.
            self.articulation.set_joint_positions(positions)
            try:
                velocities = self._np(
                    self.articulation.get_joint_velocities()
                ).astype(np.float32, copy=True)
                for index in (*self._mechanism_indices.values(), *zero_joints):
                    velocities[index] = 0.0
                self.articulation.set_joint_velocities(velocities)
            except (AttributeError, RuntimeError):
                pass
        self._apply_mechanism_visuals()
        self._command_mechanism_joints()

    @staticmethod
    def _np(value: Any) -> np.ndarray:
        return value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)

    def _p(self, absolute_path: str) -> str:
        """Rebase a module-level absolute robot prim path onto this instance."""
        return absolute_path.replace(ROBOT_ROOT_PATH, self.usd_root_path, 1)

    def chassis_pose(self) -> tuple[np.ndarray, np.ndarray]:
        position, orientation = self.articulation.get_world_pose()
        return self._np(position).astype(np.float32), self._np(orientation).astype(np.float32)

    def chassis_yaw(self) -> float:
        _, q = self.chassis_pose()
        w, x, y, z = (float(v) for v in q)
        return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

    def chassis_velocity(self) -> tuple[np.ndarray, float]:
        linear = self._np(self.articulation.get_linear_velocity()).astype(np.float32)
        angular = self._np(self.articulation.get_angular_velocity()).astype(np.float32)
        return linear, float(angular[2])

    @property
    def storage_top(self) -> float:
        return storage_top_m(self.storage_position)

    @property
    def intake_deployed(self) -> bool:
        return self.intake_extension >= 0.95 and self.container_extension >= 0.95

    def set_storage_extended(self, extended: bool) -> None:
        """Select the source-faithful staged deploy/compact sequence."""
        target = STORAGE_EXTENDED_POSITION if extended else STORAGE_LOWERED_POSITION
        if target != self.storage_target:
            self.mechanism_transitions += 1
            self.mechanism_phase = "CONTAINER_OPENING" if extended else "PREP_CLEARANCE"
            # Storage commands provide a one-time intake default.  The separate
            # intake button remains free to override it afterward.
            self.intake_on = bool(extended)
        self.storage_target = target

    def toggle_storage(self) -> None:
        self.set_storage_extended(self.storage_target < 0.5)

    def _apply_mechanism_visuals(self) -> None:
        """Drive the split full-CAD assemblies and their flexible net."""
        try:
            import omni.usd
            from pxr import Gf, UsdPhysics, Vt

            stage = omni.usd.get_context().get_stage()
            # The rendered ropes deform continuously, while collision uses two
            # closed tiled surfaces.  Swap to the correctly shortened compact
            # surface during contraction; leaving the extended surface active
            # gives the invisible net the wrong +X footprint under the trench.
            joints = None
            horizontal_offset = -CAD_HORIZONTAL_RETRACT_M * (1.0 - self.container_extension)
            vertical_offset = -CAD_VERTICAL_LOWER_M * (1.0 - self.container_extension)
            if (0. < self.container_extension < 1. or self._slides_in_motion) and (
                "horizontal_retract" in self._mechanism_indices
                and "vertical_lower" in self._mechanism_indices
            ):
                # The slides lag the command. Sample while travelling, including
                # the settling tail. Avoid another readback at steady state.
                joints = self._np(self.articulation.get_joint_positions())
                dx = float(joints[self._mechanism_indices["horizontal_retract"]])
                dz = float(joints[self._mechanism_indices["vertical_lower"]])
                self._slides_in_motion = max(abs(dx - horizontal_offset), abs(dz - vertical_offset)) > .002
                horizontal_offset, vertical_offset = dx, dz
            compact_collision = horizontal_offset < -.5 * CAD_HORIZONTAL_RETRACT_M
            if compact_collision != self._net_collision_compact:
                for root_path, enabled in (
                    (self._p(f"{CAD_VERTICAL_PATH}/NetColliders"), not compact_collision),
                    *((self._p(f"{NET_SUPPORT_ROOT}/{sp.name}"), not compact_collision)
                      for sp in net_suspension.SUPPORTS),
                    (self._p(NET_COMPACT_COLLIDER_ROOT), compact_collision),
                ):
                    root = stage.GetPrimAtPath(root_path)
                    if not root or not root.IsValid():
                        continue
                    for child in root.GetChildren():
                        enabled_attr = UsdPhysics.CollisionAPI(
                            child
                        ).GetCollisionEnabledAttr()
                        if enabled_attr:
                            enabled_attr.Set(bool(enabled))
                        if self.large_hopper and child.GetName() == "FrontCurtain":
                            child.GetAttribute("visibility").Set(
                                "inherited" if enabled else "invisible")
                self._net_collision_compact = compact_collision
            if INCLUDE_PROCEDURAL_MECHANISMS:
                side, top, linkage, _ = _storage_curve_segments(self.storage_position)
                for path, segments in (
                    (self._p(STORAGE_SIDE_NET_PATH), side),
                    (self._p(STORAGE_TOP_NET_PATH), top),
                    (self._p(STORAGE_LINKAGE_PATH), linkage),
                ):
                    points = [Gf.Vec3f(*point) for segment in segments for point in segment]
                    proc_prim = stage.GetPrimAtPath(path)
                    if proc_prim and proc_prim.IsValid():
                        proc_prim.GetAttribute("points").Set(points)

            # Chassis-local net: high/rear knots follow the vertical link; low/
            # front knots follow the horizontal link.  No inherited transform or
            # inverse compensation means Fabric sees one unambiguous coordinate
            # system and cannot leave four stretched endpoint remnants.
            net_corners = NET_EXTENDED_CORNERS.copy()
            net_corners[:2, 2] += vertical_offset
            net_corners[2:, 0] += horizontal_offset
            net_motion = {}
            if self.large_hopper:
                from frc_rebuilt.rl.hopper import measured_corners, SAG_M
                net_corners = measured_corners(horizontal_offset, vertical_offset)
                if not compact_collision:
                    net_motion["sag_m"] = SAG_M
            if self._net_indices and not compact_collision:
                if joints is None:
                    joints = self._np(self.articulation.get_joint_positions())
                dz, dy = net_suspension.deflections(joints[self._net_indices])
                net_motion.update(roof_dz=dz, side_dy=dy)
            points = rope_points(net_corners, self._previous_local, **net_motion)
            # Most frames have a stationary roof with no contact. Avoid
            # uploading the identical curves through USD and Fabric twice.
            if (self.intake_extension == 1. and self._last_rope_points is not None
                    and np.max(np.abs(points - self._last_rope_points)) < .00025):
                return
            self._last_rope_points = points if self.intake_extension == 1. else None
            rope_path = self._p(f"{NET_VISUAL_ROOT}/Ropes")
            rope_prim = stage.GetPrimAtPath(rope_path)
            if rope_prim and rope_prim.IsValid():
                rope_prim.GetAttribute("points").Set(Vt.Vec3fArray.FromNumpy(points))
            # PhysX Fabric renders curves from its own flatcache buffers and
            # ignores the plain USD point write above, so push the same geometry
            # through the runtime (usdrt) stage so the top edge actually deforms.
            try:
                from usdrt import Gf as _RtGf
                from usdrt import Sdf as _RtSdf
                from usdrt import Usd as _RtUsd
                from usdrt import Vt as _RtVt

                _rt = _RtUsd.Stage.Attach(omni.usd.get_context().get_stage_id())
                _rope = _rt.GetPrimAtPath(_RtSdf.Path(rope_path))
                if _rope and _rope.IsValid():
                    _pts_attr = _rope.GetAttribute("points")
                    if _pts_attr and _pts_attr.IsValid():
                        _pts_attr.Set(
                            _RtVt.Vec3fArray(
                                [
                                    _RtGf.Vec3f(float(p[0]), float(p[1]), float(p[2]))
                                    for p in points
                                ]
                            )
                        )
                for index, corner in enumerate(net_corners):
                    _knot = _rt.GetPrimAtPath(
                        _RtSdf.Path(self._p(f"{NET_VISUAL_ROOT}/CornerKnot_{index}"))
                    )
                    if _knot and _knot.IsValid():
                        _translate = _knot.GetAttribute("xformOp:translate")
                        if _translate and _translate.IsValid():
                            _translate.Set(
                                _RtGf.Vec3d(
                                    float(corner[0]), float(corner[1]), float(corner[2])
                                )
                            )
            except Exception as net_runtime_error:
                if not getattr(self, "_reported_net_runtime_error", False):
                    print(f"NET_RUNTIME_UPDATE_FAILED {net_runtime_error!r}", flush=True)
                    self._reported_net_runtime_error = True
            for index, corner in enumerate(net_corners):
                knot = stage.GetPrimAtPath(self._p(f"{NET_VISUAL_ROOT}/CornerKnot_{index}"))
                if knot and knot.IsValid():
                    knot.GetAttribute("xformOp:translate").Set(
                        Gf.Vec3d(float(corner[0]), float(corner[1]), float(corner[2]))
                    )

            # Deployment sequence from the native assembly: the under-frame
            # intake starts moving first, then the paired links lift the upper
            # carriage.  Retraction follows the same collision-safe path back.
            stage.GetPrimAtPath(self._p(INTAKE_XFORM_PATH)).GetAttribute(
                "xformOp:rotateY"
            ).Set(INTAKE_STOW_ANGLE_DEG * (1.0 - self.intake_extension))
        except (AttributeError, RuntimeError, ImportError):
            # Unit tests deliberately run without a live USD stage.
            pass

    def step_mechanisms(self, dt_s: float = 1.0 / 30.0) -> float:
        """Advance the robot clearance -> intake -> container sequence."""
        dt = max(0.0, float(dt_s))
        wants_extended = self.storage_target == STORAGE_EXTENDED_POSITION
        intake_step = INTAKE_EXTENSION_PER_S * dt
        container_step = CONTAINER_EXTENSION_PER_S * dt
        if wants_extended:
            if self.container_extension < 1.0:
                self.mechanism_phase = "CONTAINER_OPENING"
                self.container_extension = min(1.0, self.container_extension + container_step)
            elif self.intake_extension < 1.0:
                self.mechanism_phase = "INTAKE_DEPLOYING"
                self.intake_extension = min(1.0, self.intake_extension + intake_step)
            else:
                self.mechanism_phase = "DEPLOYED"
        else:
            # RobotContainer.cpp first opens the storage for clearance, then
            # retracts intake to 0.03, and only then closes Weidai to 0.02.
            # The bridge travels through part of the folded crest's sweep.
            # Wait for the physical shaft, even if the hopper is already empty.
            bed = self._motor_indices.get("bed_tilt")
            folding = self.intake_extension > 0.
            bed_raised = (folding and bed is not None and
                          float(self._np(self.articulation.get_joint_positions())[bed])
                          < -math.radians(.5))
            if not self.compact_feeder_ready or bed_raised:
                # Do not sweep the retracting front board through loose FUEL.
                # Clear the front rollers before closing the container.
                self.mechanism_phase = "FEEDER_STAGING"
            elif self.container_extension < 1.0 and self.intake_extension > 0.0:
                self.mechanism_phase = "PREP_CLEARANCE"
                self.container_extension = min(1.0, self.container_extension + container_step)
            elif self.intake_extension > 0.0:
                self.mechanism_phase = "INTAKE_RETRACTING"
                self.intake_extension = max(0.0, self.intake_extension - intake_step)
            elif self.container_extension > 0.0:
                self.mechanism_phase = "CONTAINER_CLOSING"
                self.container_extension = max(0.0, self.container_extension - container_step)
            else:
                self.mechanism_phase = "COMPACT"
        self.storage_position = STORAGE_LOWERED_POSITION + self.container_extension * (
            STORAGE_EXTENDED_POSITION - STORAGE_LOWERED_POSITION
        )
        self._apply_mechanism_visuals()
        self._command_mechanism_joints()
        # An occupied throat and high-level beam, with no new entries
        # while stationary, mean the pickup is compressing a packed pile.
        # Advance on control ticks only, never on extra occupancy polls.
        if (self.intake_on and self.intake_deployed and self.intake_transit
                and not self._feed and self._previous_local is not None
                and any(self._previous_local[i, 2] > .60 for i in self.magazine)
                and np.linalg.norm(self.chassis_velocity()[0][:2]) < .22):
            self._intake_stall_s += dt
        else:
            self._intake_stall_s = 0.
        return self.storage_position

    def _command_mechanism_joints(self) -> None:
        """Send stable joint targets; never mutate live collider Xforms."""
        if self.articulation is None or not self._mechanism_indices:
            return
        try:
            from isaacsim.core.utils.types import ArticulationAction

            positions = np.full(len(self.articulation.dof_names), np.nan, dtype=np.float32)
            targets = {
                "intake_fold": math.radians(
                    INTAKE_STOW_ANGLE_DEG * (1.0 - self.intake_extension)
                ),
                "horizontal_retract": -CAD_HORIZONTAL_RETRACT_M
                * (1.0 - self.container_extension),
                "vertical_lower": -CAD_VERTICAL_LOWER_M
                * (1.0 - self.container_extension),
                "shooter_lower": -CAD_SHOOTER_LOWER_M
                * (1.0 - self.container_extension),
            }
            for name, index in self._mechanism_indices.items():
                positions[index] = float(targets[name])
            self.articulation.apply_action(ArticulationAction(joint_positions=positions))
        except (AttributeError, RuntimeError, ImportError):
            pass

    def drive_swerve(self, vx: float, vy: float, omega: float) -> None:
        from isaacsim.core.utils.types import ArticulationAction

        states = inverse_kinematics(float(vx), float(vy), float(omega))
        positions = np.full(len(self.articulation.dof_names), np.nan, dtype=np.float32)
        velocities = np.full(len(self.articulation.dof_names), np.nan, dtype=np.float32)
        try:
            measured = self._np(self.articulation.get_joint_positions())
        except (AttributeError, RuntimeError):
            measured = None
        for module in MODULE_ORDER:
            steer_index = self._steer_indices[module]
            current = (
                float(measured[steer_index]) if measured is not None else self._last_module_angles[module]
            )
            state = optimize_module(states[module], current)
            positions[steer_index] = state.angle_rad
            velocities[self._drive_indices[module]] = state.speed_mps / WHEEL_RADIUS_M
            self._last_module_angles[module] = state.angle_rad
        self.articulation.apply_action(
            ArticulationAction(joint_positions=positions, joint_velocities=velocities)
        )

    def drive(
        self,
        forward: float,
        turn: float,
        strafe: float = 0.0,
        *,
        keyboard_scale: bool = True,
        speed_scale: float | None = None,
    ) -> None:
        """robot default teleop: field-centric closed-loop swerve request."""
        target_field = np.array(
            [np.clip(forward, -1.0, 1.0), np.clip(strafe, -1.0, 1.0)],
            dtype=np.float32,
        ) * (MAX_WHEEL_SPEED_MPS * DRIVER_SPEED_RATE * (
            float(speed_scale)
            if speed_scale is not None
            else (self.keyboard_translation_scale if keyboard_scale else 1.0)
        ))
        delta = target_field - self._driver_field_velocity
        limit = (
            DRIVER_DECEL_LIMIT_MPS2
            if np.linalg.norm(target_field) < np.linalg.norm(self._driver_field_velocity)
            else DRIVER_ACCEL_LIMIT_MPS2
        ) * DRIVER_CONTROL_DT_S
        norm = float(np.linalg.norm(delta))
        if norm > limit:
            delta *= limit / norm
        self._driver_field_velocity += delta

        target_omega = (
            float(np.clip(turn, -1.0, 1.0))
            * MAX_ANGULAR_RATE_RAD_S
            * DRIVER_ANGULAR_RATE
            * (
                _ramped_turn_scale(speed_scale)
                if speed_scale is not None
                else (KEYBOARD_TURN_SCALE if keyboard_scale else 1.0)
            )
        )
        omega_delta = float(np.clip(
            target_omega - self._driver_omega,
            -DRIVER_ANGULAR_ACCEL_LIMIT_RAD_S2 * DRIVER_CONTROL_DT_S,
            DRIVER_ANGULAR_ACCEL_LIMIT_RAD_S2 * DRIVER_CONTROL_DT_S,
        ))
        self._driver_omega += omega_delta
        vx_robot, vy_robot = field_to_robot(
            float(self._driver_field_velocity[0]),
            float(self._driver_field_velocity[1]),
            self.chassis_yaw(),
        )
        self.drive_swerve(
            vx_robot,
            vy_robot,
            self._driver_omega,
        )

    def preload(
        self,
        fuel_view: Any,
        count: int = FRC_PRELOAD_COUNT,
        start_index: int = 0,
        indices: list[int] | None = None,
    ) -> None:
        if indices:
            # Formal match: preload the designated "preloads/*" FUEL bodies so
            # the depot/row/warehouse layout stays exactly official.
            chosen = [
                int(i) for i in indices[:count] if 0 <= int(i) < fuel_view.count
            ][: len(self.preload_slots)]
            self.magazine = chosen
        else:
            count = min(count, fuel_view.count - start_index, len(self.preload_slots))
            self.magazine = list(range(start_index, start_index + max(0, count)))
        self.captured_indices = set(self.magazine)
        self.pen_reserved = set(self.magazine)
        self.intake_transit.clear()
        self.feeder_queue.clear()
        self._reset_motors()
        self._command_rollers()
        if not self.magazine:
            return
        position, orientation = self.chassis_pose()
        rotation = quat_wxyz_to_matrix(orientation)
        positions = position + self.preload_slots[: len(self.magazine)] @ rotation.T
        indices = np.asarray(self.magazine, dtype=np.int32)
        zeros = np.zeros((len(indices), 3), dtype=np.float32)
        fuel_view.set_world_poses(positions=positions.astype(np.float32), indices=indices)
        fuel_view.set_linear_velocities(zeros, indices=indices)
        fuel_view.set_angular_velocities(zeros, indices=indices)

    @property
    def intake_retry_phase(self) -> str:
        """Let a packed entrance relax, then retry pickup for a bounded time.

        The existing stall clock resets on new entries or motion. Repeated
        roller commands and occupancy polls never advance this sequence.
        """
        # Keep nominal tick boundaries stable at both 30 and 60 Hz.
        elapsed = self._intake_stall_s - INTAKE_STALL_S + 1e-9
        if (elapsed < 0 or self._feed or not self.intake_on
                or not self.intake_deployed or not self.intake_transit):
            return "idle"
        if (not self.intake_retry_enabled or self.storage_target != STORAGE_EXTENDED_POSITION
                or self.state_machine.emergency_stop or self.state_machine.wants_fire):
            return "blocked"
        attempt, offset = divmod(elapsed, INTAKE_RELIEF_S + INTAKE_RETRY_S)
        if attempt >= INTAKE_MAX_RETRIES:
            return "blocked"
        return "relief" if offset < INTAKE_RELIEF_S else "retry"

    @property
    def intake_running(self) -> bool:
        """An optional pickup command spins the rollers before beam contact."""
        armed = (self.pickup_prespin and self.storage_target == STORAGE_EXTENDED_POSITION
                 and not self.state_machine.emergency_stop and not self.state_machine.wants_fire)
        return self.intake_on and self.intake_deployed and (
            self._feed or ((armed or bool(self.intake_transit)) and self.intake_retry_phase in ("idle", "retry"))
        )

    def _feed_positions(self) -> tuple[float, float]:
        """Return gate travel and bed angle. Zero is the stowed, closed state."""
        if not self._feed:
            return 0., 0.
        tip = ((self._wheel_mode == "score" or self.match_ferry) and self.intake_deployed
               and self.storage_target == STORAGE_EXTENDED_POSITION
               and 0 < len(self.pen_reserved) <= TILT_REMAINING)
        return GATE_STROKE, -BED_TILT_RAD if tip else 0.

    @property
    def _clear_pickup(self) -> bool:
        ticks = self._pickup_wait_ticks
        return ticks > 8 and (ticks - 9) % 16 < 4

    @property
    def _stage_for_fold(self) -> bool:
        """Roll a retained front ball aft while the mechanism waits for clearance."""
        return (self.allow_loaded_clear and self.storage_target == STORAGE_LOWERED_POSITION
                and self.intake_deployed and not self.compact_feeder_ready
                and not self.intake_transit and not self._clear_pickup
                and not self._feed and not self.state_machine.wants_fire
                and not self.state_machine.emergency_stop
                and 0 < len(self.magazine) <= 2 and self._previous_local is not None
                and any(self._previous_local[i, 0] > FOLD_CLEAR_X_M for i in self.magazine))

    def _command_rollers(self) -> None:
        if not self._motor_indices:
            return
        from isaacsim.core.utils.types import ArticulationAction

        speeds, pitch = motor_targets(
            small_transfer=self.large_hopper,
            intake=self.intake_running,
            intake_deployed=self.intake_deployed,
            feed=self._feed,
            exit_mps=self._wheel_mps,
            pitch_deg=self._pitch_deg,
            score_feed=self._wheel_mode == "score" or self.match_ferry,
            clear_bridge=self._clear_bridge,
            clear_throat=self._clear_throat,
            clear_pickup=self._clear_pickup,
            slide_relief=(self.slide_relief and self.storage_target == STORAGE_EXTENDED_POSITION
                          and not self.state_machine.wants_fire and not self.state_machine.emergency_stop),
            stage_for_fold=self._stage_for_fold,
            load=len(self.pen_reserved),
            guide_mps=self._guide_mps,
            bed_override_mps=(self.compressed_shot.floor(len(self.pen_reserved), self._sustained_feed,
                                                         self._pitch_deg)
                              if self.compressed_shot is not None and self._wheel_mode == "score"
                              and self._feed else None),
        )
        velocities = np.full(len(self.articulation.dof_names), np.nan, np.float32)
        positions = np.full_like(velocities, np.nan)
        for name, speed in speeds.items():
            velocities[self._motor_indices[name]] = speed
        positions[self._motor_indices["hood_pitch"]] = pitch
        gate, tilt = self._feed_positions()
        positions[self._motor_indices["throat_gate"]] = gate
        positions[self._motor_indices["bed_tilt"]] = tilt
        self.articulation.apply_action(
            ArticulationAction(joint_positions=positions, joint_velocities=velocities)
        )

    def sync_magazine(self, fuel_view: Any, excluded=()) -> int:
        """Read actual occupancy and detect outward crossings in chassis space."""
        position, orientation = self.chassis_pose()
        raw, _ = fuel_view.get_world_poses()
        local = (self._np(raw) - position) @ quat_wxyz_to_matrix(orientation)
        x, y, z = local.T
        available = np.abs(y) <= .315
        if excluded:
            available[list(excluded)] = False
        roof = self.storage_top - .035
        front = .46 - CAD_HORIZONTAL_RETRACT_M * (1.0 - self.container_extension)
        throat = MUZZLE[2]
        hopper = (x >= -.155) & (x <= front) & (z < roof) & ((x < .32) | (z > .305))
        tunnel = (x >= -.39) & (x < -.155) & (z <= throat + .055)
        # A shallow launch can move aft of the drum before crossing the
        # sensor. Only extend the tube for an already tracked ball.
        for i in self._muzzle_watch:
            if -.445 <= x[i] < -.39 and .47 <= z[i] <= throat + .055:
                tunnel[i] = True
        inside = available & (z >= .175) & (hopper | tunnel)
        current = set(map(int, np.flatnonzero(inside)))
        entered = current - self.captured_indices
        self.balls_collected += len(entered)
        if entered:
            self._intake_stall_s = 0.
        # Track an in-flight ball until it crosses the open end of the
        # shooter. Interpolate to reject overflights and lateral spills.
        previous = self._previous_local
        if previous is not None and self._muzzle_watch:
            for i in self._muzzle_watch:
                before, after = previous[i], local[i]
                plane = throat + .055
                if before[2] <= plane < after[2] and i not in excluded:
                    t = (plane - before[2]) / (after[2] - before[2])
                    hit = before + t * (after - before)
                    if -.445 <= hit[0] <= -.17 and abs(hit[1]) <= .315:
                        self._shot_events.append(i)
                        self._shot_modes.append(self._watched_mode)
                        self.shots_fired += 1
                        current.discard(i)
        self._previous_local = local
        # A ball can emerge after the driver changes modes or releases fire.
        # Attribute it to the command that accelerated it in the throat.
        if self._wheel_mps > 0.:
            self._watched_mode = self._wheel_mode
            self._muzzle_watch = {i for i in current if x[i] < -.155}
        elif self._coast_ticks:
            # Ball inertia can carry a previously driven ball across the
            # sensor after braking. Never arm new balls while stopped.
            self._muzzle_watch.intersection_update(i for i in current if x[i] < -.155)
        else:
            self._muzzle_watch.clear()
        self.captured_indices = current
        self.magazine = [i for i in self.magazine if i in current] + sorted(current.difference(self.magazine))
        self.feeder_queue = [i for i in self.magazine if x[i] < -.155]
        at_intake = available & ~inside & (x > .305) & (x < .56) & (z > .035) & (z <= .305)
        self.intake_transit = {
            int(i): 1 for i in np.flatnonzero(at_intake) if self.intake_deployed
        }
        self.pen_reserved = current | set(self.intake_transit)
        # Clearance interlock follows the swept volume, independent of count.
        # The folded crest center reaches x=.150, z=.323. Include its
        # radius and a FUEL radius in the clearance check.
        self.compact_feeder_ready = not self.intake_transit and not any(
            x[i] > FOLD_CLEAR_X_M or z[i] > (.30 if x[i] < -.15 else .40) for i in current
        )
        return len(entered)

    def step_intake(self, fuel_view: Any, hub_pending: set[int], dt_s: float = 1 / 30) -> int:
        """Motors run between physics ticks. Extra polls cannot advance a ball."""
        self._command_rollers()
        return self.sync_magazine(fuel_view, hub_pending)

    def _hub_target(self, alliance: str | None) -> tuple[str, np.ndarray]:
        if self.alliance_lock is not None:
            alliance = self.alliance_lock
        if alliance in HUB_TARGETS:
            return str(alliance), HUB_TARGETS[str(alliance)].copy()
        position, _ = self.chassis_pose()
        selected = min(HUB_TARGETS, key=lambda h: np.linalg.norm(HUB_TARGETS[h][:2] - position[:2]))
        return selected, HUB_TARGETS[selected].copy()

    def solve_auto_aim(self, alliance: str | None = None) -> dict[str, Any]:
        selected, target = self._hub_target(alliance)
        position, orientation = self.chassis_pose()
        linear, _ = self.chassis_velocity()
        setpoint = self.control.solve_contact_shot(
            position[:2], linear[:2], target[:2],
            sustained=self._sustained_feed and self._score_hub == selected,
        )
        # The alliance board on the neutral-zone line physically blocks a hub shot
        # taken from the neutral/opponent side: the robot must be PAST the board, in
        # its OWN court, to score. The parabolic solver would otherwise lob the ball
        # over the board (a sim gap the GUI physics catches but this solver did not).
        # Gate it out explicitly, mirroring solve_ferry's own-court test (~line 2309).
        own_sign = 1.0 if selected == "red" else -1.0
        court_depth_m = float(position[1]) * own_sign      # + = deeper into our own court
        in_own_court = court_depth_m > NEUTRAL_ZONE_HALF_Y_M + FIRE_OWN_COURT_MARGIN_M
        # On-ramp guard: reject shots taken while the chassis is tilted climbing a bump ramp.
        # orientation is Isaac WXYZ; the body up-axis' world-z component is 1 - 2*(x^2 + y^2),
        # so tilt from vertical = acos(that).  ~0 deg on flat floor, ~15 deg on a bump ramp.
        _, qx, qy, _ = (float(v) for v in orientation)
        up_cos = max(-1.0, min(1.0, 1.0 - 2.0 * (qx * qx + qy * qy)))
        tilt_deg = math.degrees(math.acos(up_cos))
        on_flat = tilt_deg <= FIRE_MAX_TILT_DEG
        yaw = self.chassis_yaw()
        if on_flat and tilt_deg > 0.5:
            # Express the desired launch ray in the tilted chassis frame.
            # Small contact oscillations on level carpet need no correction.
            pitch, bearing = math.radians(setpoint.pitch_deg), setpoint.shot_yaw_rad
            ray = (
                math.cos(pitch) * math.cos(bearing),
                math.cos(pitch) * math.sin(bearing),
                math.sin(pitch),
            )
            x, y, z = quat_wxyz_to_matrix(orientation).T @ ray
            chassis = wrap_angle(yaw + math.atan2(y, x) - self.control.mount_yaw_rad)
            setpoint = replace(
                setpoint,
                chassis_yaw_rad=chassis,
                pitch_deg=min(HOOD_ZERO_DEG, math.degrees(math.atan2(z, math.hypot(x, y)))),
            )
        yaw_error = wrap_angle(setpoint.chassis_yaw_rad - yaw)
        nominal_exit = setpoint.exit_speed_mps
        if self.compressed_shot is not None:
            setpoint = self.compressed_shot.target(
                setpoint, len(self.pen_reserved), self._sustained_feed and self._score_hub == selected,
                initial_load=self._score_start_load if self._score_hub == selected else None)
        elif self.score_roller_scale != 1.:
            # Calibration of the actual wheel request only. Keep the same
            # ballistic bearing, measured spin-up gate and feeder drive.
            setpoint = replace(setpoint,
                exit_speed_mps=setpoint.exit_speed_mps * self.score_roller_scale,
                motor_target_rps=setpoint.motor_target_rps * self.score_roller_scale)
        deployed = self.container_extension >= .99
        valid = (
            deployed and not setpoint.clamped
            and 1.4 <= setpoint.distance_m <= 5.7
            and in_own_court
            and on_flat
        )
        result = {
            "alliance": selected,
            "distance_m": setpoint.distance_m,
            "speed_mps": setpoint.exit_speed_mps,
            "pitch_deg": setpoint.pitch_deg,
            "motor_target_rps": setpoint.motor_target_rps,
            "guide_mps": setpoint.guide_mps,
            "desired_yaw_rad": setpoint.chassis_yaw_rad,
            "shot_yaw_rad": setpoint.shot_yaw_rad,
            "flight_time_s": setpoint.flight_time_s,
            "yaw_error_deg": math.degrees(yaw_error),
            "aligned": abs(math.degrees(yaw_error)) <= AUTO_ALIGN_TOLERANCE_DEG,
            "valid": valid,
            "blocked_reason": (
                "" if valid
                else "deploy shooter before firing" if not deployed
                else "on a ramp / chassis tilted - not a legal firing platform"
                if not on_flat
                else "at the neutral-zone edge - drive deeper into own court to fire"
                if not in_own_court
                else "outside robot calibrated range 1.4-5.7 m"
            ),
            "court_depth_m": court_depth_m,
            "tilt_deg": tilt_deg,
            "setpoint": setpoint,
        }
        if self.sender_commands is not None:
            result["exit_change_mps"] = float(setpoint.exit_speed_mps - nominal_exit)
        self.last_aim_solution = result
        return result

    def solve_ferry(self, alliance: str | None = None) -> dict[str, Any]:
        """Solve the long return lob that throws FUEL back toward our zone.

        The 2026 meta shot (reference: "ferry from the opponent zone").  Available
        in every match phase, but refused while the robot is inside its OWN
        court (nothing to return from there).  The hub structures block
        mid-field trajectories, so the solver tries the straight lane first,
        then the two side corridors, sampling the 55-degree parabola over
        both measured hub boxes.  Ranges beyond the flywheel envelope are
        shortened along the same bearing ("as far back as it can throw"),
        and the winning setpoint reuses the exact fire_setpoint stream.
        """
        requested = self.alliance_lock if self.alliance_lock is not None else alliance
        selected = requested if requested in HUB_TARGETS else "blue"
        own_sign = 1.0 if selected == "red" else -1.0
        position, orientation = self.chassis_pose()
        x0, y0 = float(position[0]), float(position[1])
        theta = math.radians(FERRY_PITCH_DEG)
        drop = FERRY_LANDING_Z_M - FERRY_MUZZLE_Z_M

        def refuse(reason: str) -> dict[str, Any]:
            result = {
                "alliance": selected,
                "mode": "ferry",
                "valid": False,
                "aligned": False,
                "yaw_error_deg": 0.0,
                "distance_m": 0.0,
                "speed_mps": 0.0,
                "pitch_deg": FERRY_PITCH_DEG,
                "blocked_reason": reason,
                "setpoint": None,
                "target_xy": None,
            }
            self.last_aim_solution = result
            return result

        if y0 * own_sign > NEUTRAL_ZONE_HALF_Y_M:
            return refuse("in own court - ferry from neutral/opponent side")
        if self.match_ferry:
            if self.container_extension < .99:
                return refuse("deploy shooter before ferrying")
            _, qx, qy, _ = map(float, orientation)
            if 1. - 2. * (qx*qx + qy*qy) < math.cos(math.radians(FIRE_MAX_TILT_DEG)):
                return refuse("chassis tilted - move to level carpet")

        def speed_for_range(horizontal_range: float) -> float:
            denominator = 2.0 * math.cos(theta) ** 2 * (
                horizontal_range * math.tan(theta) - drop
            )
            return math.sqrt(
                9.81 * horizontal_range * horizontal_range / max(1e-6, denominator)
            )

        def max_range() -> float:
            limit = FERRY_MAX_EXIT_SPEED_MPS
            if self.match_ferry:
                limit = min(limit, MAX_SURFACE_MPS / SURFACE_SPEED_RATIO)
            v2 = limit ** 2
            sin2t = math.sin(2.0 * theta)
            disc = (v2 * sin2t) ** 2 - 8.0 * 9.81 * v2 * math.cos(theta) ** 2 * drop
            return (v2 * sin2t + math.sqrt(max(0.0, disc))) / (2.0 * 9.81)

        def blocked_by_hub(tx: float, ty: float, rng_m: float, v: float) -> bool:
            for hub_sign in (1.0, -1.0):
                y_band = sorted(
                    (hub_sign * FERRY_HUB_BLOCK_Y_M[0], hub_sign * FERRY_HUB_BLOCK_Y_M[1])
                )
                dy_total = ty - y0
                if abs(dy_total) < 1e-6:
                    continue
                f0 = (y_band[0] - y0) / dy_total
                f1 = (y_band[1] - y0) / dy_total
                f_lo = max(0.0, min(f0, f1))
                f_hi = min(1.0, max(f0, f1))
                if f_lo >= f_hi:
                    continue
                for k in range(7):
                    f = f_lo + (f_hi - f_lo) * k / 6.0
                    if abs(x0 + (tx - x0) * f) > FERRY_HUB_BLOCK_X_HALF_M:
                        continue
                    horizontal = f * rng_m
                    z = (
                        FERRY_MUZZLE_Z_M
                        + horizontal * math.tan(theta)
                        - 9.81 * horizontal * horizontal
                        / (2.0 * v * v * math.cos(theta) ** 2)
                    )
                    if z < FERRY_HUB_BLOCK_TOP_M:
                        return True
            return False

        if self.match_ferry:
            lane = self.ferry_lane_x_m or MATCH_FERRY_LANE_X_M
            target_y = self.ferry_target_y_m or MATCH_FERRY_TARGET_Y_M
            # At midfield select the nearer bearing, avoiding left/right
            # oscillation as the chassis rocks across x=0 during alignment.
            side = x0 if abs(x0) > .20 else math.cos(self.chassis_yaw() + self.control.mount_yaw_rad)
            candidates = [math.copysign(lane, side)]
        else:
            target_y = FERRY_TARGET_Y_M
            candidates = [float(np.clip(x0, -FERRY_TARGET_X_LIMIT_M, FERRY_TARGET_X_LIMIT_M))]
            for lane in (FERRY_SIDE_LANE_X_M, -FERRY_SIDE_LANE_X_M):
                if all(abs(lane - existing) > 0.2 for existing in candidates):
                    candidates.append(lane)
            candidates.sort(key=lambda c: abs(c - x0))
        reach = max_range()
        last_reason = "no clear ferry lane"
        for lane_x in candidates:
            tx, ty = lane_x, own_sign * target_y
            rng_m = math.hypot(tx - x0, ty - y0)
            if rng_m < FERRY_MIN_RANGE_M:
                last_reason = "too close to own zone - just drive in"
                continue
            if rng_m > reach:
                if self.match_ferry:
                    return refuse("landing lane outside flywheel range")
                scale = reach / rng_m
                tx = x0 + (tx - x0) * scale
                ty = y0 + (ty - y0) * scale
                rng_m = reach
            expected = speed_for_range(rng_m)
            if self.match_ferry:
                v = max(FERRY_MIN_EXIT_SPEED_MPS,
                        speed_for_range(rng_m - abs(MUZZLE[0])) / MATCH_FERRY_TRANSFER)
            else:
                v = max(FERRY_MIN_EXIT_SPEED_MPS, expected)
            if blocked_by_hub(tx, ty, rng_m, min(expected, v) if self.match_ferry else v):
                last_reason = "HUB blocks the return lob - move to a side lane"
                continue
            shot_yaw = math.atan2(ty - y0, tx - x0)
            chassis_yaw = wrap_angle(shot_yaw - self.control.mount_yaw_rad)
            yaw_error = wrap_angle(chassis_yaw - self.chassis_yaw())
            setpoint = ShooterSetpoint(
                distance_m=rng_m,
                exit_speed_mps=v,
                pitch_deg=FERRY_PITCH_DEG,
                motor_target_rps=surface_speed(v) / (math.tau * DRUM_RADIUS) if self.match_ferry else float(
                    np.interp(
                        v, self.control.motor_speed_axis, self.control.motor_target_rps
                    )
                ),
                chassis_yaw_rad=chassis_yaw,
                shot_yaw_rad=shot_yaw,
                flight_time_s=rng_m / max(1e-6, v * math.cos(theta)),
                clamped=False,
                guide_mps=GUIDE_STREAM_MPS if self.match_ferry else GUIDE_BASE_MPS,
            )
            result = {
                "alliance": selected,
                "mode": "ferry",
                "valid": True,
                "distance_m": rng_m,
                "speed_mps": v,
                "pitch_deg": FERRY_PITCH_DEG,
                "motor_target_rps": setpoint.motor_target_rps,
                "desired_yaw_rad": chassis_yaw,
                "shot_yaw_rad": shot_yaw,
                "flight_time_s": setpoint.flight_time_s,
                "yaw_error_deg": math.degrees(yaw_error),
                "aligned": abs(math.degrees(yaw_error)) <= FERRY_AIM_TOLERANCE_DEG,
                "blocked_reason": "",
                "setpoint": setpoint,
                "target_xy": (float(tx), float(ty)),
            }
            self.last_aim_solution = result
            return result
        return refuse(last_reason)

    @property
    def _sustained_feed(self) -> bool:
        ticks = self._ticks_from_first_exit
        return ticks is not None and ticks >= SUSTAINED_AFTER_TICKS

    def _update_score_stream(self, hub: str | None) -> None:
        # Count control ticks, never sensor polls or queries for an aim solution.
        # The first exit starts the transition for the rest of this trigger hold.
        if hub is None or hub != self._score_hub:
            # Keep the chosen curve through the last rows of this trigger hold.
            self._score_start_load = len(self.pen_reserved) if hub is not None else None
            self._ticks_from_first_exit = None
            self._locked_hub = None
        elif self._ticks_from_first_exit is not None:
            self._ticks_from_first_exit = min(
                self._ticks_from_first_exit + 1, SUSTAINED_AFTER_TICKS
            )
        elif "score" in self._shot_modes:
            self._ticks_from_first_exit = 0
        self._score_hub = hub

    def _stop_launcher(self, pitch_deg: float = 90.) -> None:
        if self._wheel_mps > 0.:
            self._coast_ticks = round(FEED_TO_RELEASE_S / DRIVER_CONTROL_DT_S)
        elif self._coast_ticks:
            self._coast_ticks -= 1
        self._guide_mps = GUIDE_BASE_MPS
        self._feed, self._wheel_mps, self._pitch_deg = False, 0., pitch_deg
        self._feed_ticks = 0
        self._clear_bridge = False
        self._throat_id = None
        self._throat_ticks = 0
        self._clear_throat = False
        self._command_rollers()

    @property
    def flywheel_command_rps(self) -> float:
        """Drum target magnitude. Measured axle speed still gates the feed."""
        return surface_speed(self._wheel_mps) / (math.tau * DRUM_RADIUS)

    def measured_flywheel_rps(self) -> float | None:
        """Read drum speed for the local dashboard or logger on demand."""
        if not self._motor_indices:
            return None
        actual = self._np(self.articulation.get_joint_velocities())
        return -float(actual[self._motor_indices["roller_launch_rear"]]) / math.tau

    def _launcher_ready(self) -> bool:
        if not self._motor_indices:
            return True  # controller-only tests with no articulation
        target, hood = motor_targets(
            intake=False, feed=True, exit_mps=self._wheel_mps, pitch_deg=self._pitch_deg
        )
        actual = self._np(self.articulation.get_joint_velocities())
        # Use the local 8011 initial tolerance (0.7 revolutions/s). Once
        # feeding, tolerate normal contact transients but pause on a stall.
        for roller in ROLLERS:
            if roller.group != "launch":
                continue
            speed = target[roller.joint]
            tolerance = .18 * abs(speed) if self._feed else .7 * math.tau
            if not abs(float(actual[self._motor_indices[roller.joint]]) - speed) < tolerance:
                return False
        measured = self._np(self.articulation.get_joint_positions())
        error = float(measured[self._motor_indices["hood_pitch"]]) - hood
        return abs(error) < math.radians(3. if self._feed else 1.)

    def fire_setpoint(self, fuel_view: Any, solution: dict[str, Any], now_s: float,
                      *, enable_feed: bool = True) -> None:
        """Apply an authorized wheel command and check actual speeds before feeding."""
        if self.container_extension < .99 or self.state_machine.emergency_stop:
            # A pitched upper roller can rise through the trench roof.
            self._stop_launcher()
            return
        sp = solution["setpoint"]
        self._wheel_mps = float(sp.exit_speed_mps)
        self._guide_mps = sp.guide_mps
        self._wheel_mode = solution.get("mode", "score")
        # The occupancy poll precedes motor commands. Arm any already
        # chambered balls now, before the first 1/30 s of acceleration.
        if self._wheel_mps > 0.0 and not self._muzzle_watch:
            self._watched_mode = self._wheel_mode
            self._muzzle_watch.update(self.feeder_queue)
        self._pitch_deg = float(sp.pitch_deg)
        self._feed = bool(enable_feed and solution["valid"] and self._launcher_ready())
        if self.match_ferry:
            # A FUEL already in the nip may clear the sensor after a release
            # changes the standby wheel command back to HUB aim.
            if self._feed and self._wheel_mode == "ferry":
                self._ferry_release_until = now_s + FEED_TO_RELEASE_S
                # The 10 Hz driver may see HUB standby by the time the
                # last muzzle event arrives. Latch only the commanded lane.
                self.last_ferry_feed_xy = solution.get("target_xy")
            if now_s <= self._ferry_release_until and self._muzzle_watch:
                self._watched_mode = "ferry"
        if self.last_fired_indices or not self._feed:
            self._feed_ticks = 0
        if self._feed:
            self._feed_ticks += 1
        # Count consecutive 30 Hz feeding ticks without a muzzle exit.
        # Reverse only the upstream rollers for four ticks every half second.
        self._clear_bridge = (
            (self._wheel_mode == "score" or self.match_ferry) and self._feed_ticks > 8
            and (self._feed_ticks - 9) % 16 < 4
        )
        # Main 92 and ferry 58. After 0.8 s of uninterrupted authorized
        # scoring feed with one unchanged throat occupant, back the guides
        # and kicker off for 100 ms, once per stall. Tick only here, never
        # during sensor polls. A lost permit cancels the pulse immediately.
        retry = (self.throat_retry_enabled and self._feed and self._wheel_mode == "score"
                 and not self.last_fired_indices and len(self.pen_reserved) == 1
                 and len(self.feeder_queue) == 1)
        occupant = self.feeder_queue[0] if retry else None
        if occupant is None or occupant != self._throat_id:
            self._throat_ticks = 0
        self._throat_id = occupant
        if retry:
            self._throat_ticks += 1
        self._clear_throat = 25 <= self._throat_ticks <= 27
        if self._throat_ticks == 25:
            self.throat_pulses += 1
        self._clear_bridge |= self._clear_throat
        self._command_rollers()
        # Count forward scoring commands after the readiness gate. These
        # are motor requests, not measured velocities or shot outcomes.
        row = self.sender_commands
        if (row is not None and self._feed and self._wheel_mode == "score"
                and not self._clear_bridge and self.compressed_shot is not None):
            delta = solution.get("exit_change_mps", 0.)
            row["score_ticks"] += 1
            row["speed_adjusted_ticks"] += int(abs(delta) > 1e-6)
            row["deck_override_ticks"] += int(self.compressed_shot.applies(self._pitch_deg))
            row["min_exit_change_mps"] = min(row["min_exit_change_mps"], delta)
            row["max_guide_mps"] = max(row["max_guide_mps"], float(self._guide_mps))

    def update(
        self,
        fuel_view: Any,
        now_s: float,
        alliance: str | None = None,
        hub_active: bool = True,
        allow_drive: bool = True,
        fire_mode: str = "score",
    ) -> dict[str, Any]:
        ferry_mode = fire_mode == "ferry"
        wants_score = not ferry_mode and self.state_machine.wants_fire and bool(self.magazine)
        self._update_score_stream(self._hub_target(alliance)[0] if wants_score else None)
        if ferry_mode:
            solution = self.solve_ferry(alliance)
        else:
            solution = self.solve_auto_aim(alliance)
        # Ferry lands in a broad zone and can safely use a much quicker gate.
        # HUB shots require the chassis to settle before the feeder starts.
        self.state_machine.yaw_tolerance_deg = (
            FERRY_AIM_TOLERANCE_DEG if ferry_mode else AUTO_ALIGN_TOLERANCE_DEG
        )
        self.state_machine.max_speed_mps = (
            MATCH_FERRY_MAX_SPEED_MPS if ferry_mode and self.match_ferry
            else FERRY_FIRE_MAX_SPEED_MPS if ferry_mode else SCORE_FIRE_MAX_SPEED_MPS
        )
        self.state_machine.max_yaw_rate_dps = (
            FERRY_FIRE_MAX_YAW_RATE_DPS if ferry_mode else FIRE_MAX_YAW_RATE_DPS
        )
        linear, yaw_rate = self.chassis_velocity()
        # REBUILT: shooting at an INACTIVE hub is always allowed - the FUEL
        # simply earns no points (the router gates scoring).  The hub state
        # therefore never blocks the shooter FSM; ``hub_active`` is kept for
        # signature compatibility.
        if self.container_extension < .99:
            solution.update(valid=False, blocked_reason="deploy shooter before firing")
        inputs = ShooterInputs(
            magazine_count=len(self.magazine),
            hub_active=True,
            shot_valid=bool(solution["valid"]),
            yaw_error_deg=float(solution["yaw_error_deg"]),
            chassis_speed_mps=float(np.linalg.norm(linear[:2])),
            yaw_rate_dps=math.degrees(abs(yaw_rate)),
            muzzle_clear=(now_s - self.last_shot_time) >= SHOOTER_COOLDOWN_S,
            blocked_reason=str(solution["blocked_reason"]),
        )
        # Keep a single request latched through spin-up. A physical exit,
        # a blocked shot, cancellation or a one-second timeout ends the request.
        timed_out = self._single_started_s is not None and now_s - self._single_started_s > 1.
        if (self._shot_events or self.state_machine.emergency_stop or not self.magazine
                or not solution["valid"] or timed_out):
            self.state_machine.finish_single()
        initial_mode = self.state_machine.request_mode()
        if initial_mode != "SINGLE":
            self._single_started_s = None
        # Reserve enough of the release angle for another 100 ms of yaw
        # motion in the worst direction. Only the feeder waits for alignment.
        # A rolling ball may finish through the nip for one transit time.
        settled = (
            inputs.shot_valid and inputs.magazine_count > 0
            and self.state_machine.wants_fire and not ferry_mode
            and inputs.chassis_speed_mps <= SCORE_FIRE_MAX_SPEED_MPS
            and inputs.yaw_rate_dps <= FIRE_MAX_YAW_RATE_DPS
            and abs(inputs.yaw_error_deg) <= AUTO_ALIGN_TOLERANCE_DEG
            and abs(inputs.yaw_error_deg) + FEED_TO_RELEASE_S * inputs.yaw_rate_dps
            <= SCORE_RELEASE_TOLERANCE_DEG
        )
        aim_locked = settled and self._locked_hub == solution["alliance"]
        self._locked_hub = solution["alliance"] if settled else None
        if not ferry_mode and not aim_locked:
            inputs.muzzle_clear = False
        status = self.state_machine.tick(inputs, now_s, wait_for_exit=True)
        status["aim_locked"] = aim_locked
        if initial_mode == "SINGLE" and status["should_feed"] and self._single_started_s is None:
            self._single_started_s = now_s
        if allow_drive:
            if status["state"] != ShooterState.IDLE.value:
                # The aim controller now owns the drive. Do not reapply a
                # stale manual velocity when the trigger is released.
                self._driver_field_velocity.fill(0.)
                self._driver_omega = 0.
            if status["state"] in (ShooterState.ACQUIRE_TARGET.value, ShooterState.TURNING.value):
                error = math.radians(inputs.yaw_error_deg)
                kp = FERRY_AIM_KP if ferry_mode else SCORE_AIM_KP
                omega_limit = (
                    FERRY_AIM_MAX_OMEGA_RAD_S
                    if ferry_mode
                    else SCORE_AIM_MAX_OMEGA_RAD_S
                )
                damping = FERRY_YAW_DAMPING if ferry_mode else SCORE_YAW_DAMPING
                omega = kp * error - damping * yaw_rate
                self.drive_swerve(
                    0.0, 0.0, float(np.clip(omega, -omega_limit, omega_limit))
                )
            elif status["state"] != ShooterState.IDLE.value:
                self.drive_swerve(0.0, 0.0, 0.0)
            else:
                # Releasing WASD must decelerate to zero; previously the last
                # wheel velocity command remained latched indefinitely.
                self.drive(0.0, 0.0, 0.0)
        self.last_fired_indices, self._shot_events = self._shot_events, []
        status["fired_modes"], self._shot_modes = self._shot_modes, []
        if self.last_fired_indices:
            self.last_shot_time = now_s
            self.volleys_fired += 1
        requested = initial_mode in ("HOLD", "CONTINUOUS", "SINGLE")
        # A final ball can bridge the intake before it reaches the magazine.
        # The empty-magazine interlock disables the usual deck reversal, so
        # pulse the inner pickup alone while the intake beam stays blocked.
        # A wing awaiting a safe fold can ask for the same inner-roller
        # pulse without issuing a fire request. This cannot enable the bed.
        clearing = self.pickup_clear_request and not self._feed and not self.state_machine.wants_fire
        clear_with_cargo = clearing and self.allow_loaded_clear and len(self.magazine) <= 2
        waiting = ((requested or clearing) and not ferry_mode and (not self.magazine or clear_with_cargo) and self.intake_transit
                   and self.intake_running and not self.state_machine.emergency_stop)
        self._pickup_wait_ticks = self._pickup_wait_ticks + 1 if waiting else 0
        if not requested or status["state"] == "BLOCKED":
            self._update_score_stream(None)
        # Keep the drum and hood rollers at the range-dependent speed. The
        # feeder and kicker brake on release or loss of lock. A separate
        # fold request can run the deck to clear the front of the hopper.
        # A refused ferry has no setpoint. Retain the normal HUB standby
        # command without borrowing its permission to feed.
        if self.state_machine.emergency_stop or self.container_extension < .99:
            self._stop_launcher()
        else:
            standby = solution
            if solution["setpoint"] is None:
                standby = self.solve_auto_aim(alliance)
                self.last_aim_solution = solution
            self.fire_setpoint(
                fuel_view, standby, now_s,
                enable_feed=bool(requested and inputs.shot_valid
                                 and status["should_feed"] and (ferry_mode or aim_locked)),
            )
        status["flywheel_command_rps"] = self.flywheel_command_rps
        status["sustained_feed"] = self._sustained_feed
        status["feeding"] = self._feed
        status["clearing_bridge"] = self._clear_bridge
        status["clearing_throat"] = self._clear_throat
        status["clearing_pickup"] = self._clear_pickup
        status["staging_for_fold"] = self._stage_for_fold
        gate, tilt = self._feed_positions()
        status["gate_target_m"] = gate
        status["bed_target_deg"] = math.degrees(tilt)
        status["fired_index"] = self.last_fired_indices[0] if self.last_fired_indices else None
        status["fired_indices"] = self.last_fired_indices[:]
        status["solution"] = solution
        return status

    def stats(self) -> dict[str, Any]:
        return {
            "robot": "Competition Robot",
            "alliance_lock": self.alliance_lock,
            "magazine": len(self.magazine),
            "intake_transit": len(self.intake_transit),
            "intake_running": self.intake_running,
            "intake_retry_phase": self.intake_retry_phase,
            "feeder_staged": len(self.feeder_queue),
            "retention_corrections": self.retention_corrections,
            "storage_position": self.storage_position,
            "storage_target": self.storage_target,
            "storage_top_m": self.storage_top,
            "storage_mode": "rectangle/deployed" if self.storage_position >= 0.82 else "square/compact",
            "intake_deployed": self.intake_deployed,
            "mechanism_transitions": self.mechanism_transitions,
            "balls_collected": self.balls_collected,
            "shots_fired": self.shots_fired,
            "volleys_fired": self.volleys_fired,
            "shooter_state": self.state_machine.state.value,
            "flywheel_command_rps": self.flywheel_command_rps,
            "auto_aim": {k: v for k, v in self.last_aim_solution.items() if k != "setpoint"},
        }
