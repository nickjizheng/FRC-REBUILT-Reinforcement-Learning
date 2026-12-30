"""Compare physical shooter behavior on fixed poses with an active HUB.

Run with the Isaac Python interpreter from the repository root. The game
pieces are staged once at reset. Scores only come from the real HubRouter.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

if __package__:
    from .validate_robot_drive_intake import CONTROL_HZ, SUBSTEPS, ValidationRig
else:
    from validate_robot_drive_intake import CONTROL_HZ, SUBSTEPS, ValidationRig

from frc_rebuilt.competition_robot import (
    FEEDER_READY_LOCAL,
    HUB_TARGETS,
    PHYSICS_CONTRACT,
    SCORE_RELEASE_TOLERANCE_DEG,
)
from frc_rebuilt.isaac_scene import HubRouter
from frc_rebuilt.rl.vec_env import _LIVE_EXTRA_LOCAL
from frc_rebuilt.robot_model import quat_wxyz_to_matrix
from frc_rebuilt.rules import FIELD_LENGTH_M, FIELD_WIDTH_M


def below_carpet(position):
    """A long miss can fall past z=0 outside the finite field mesh."""
    x, y, z = position
    return z < 0 and abs(x) <= FIELD_WIDTH_M / 2 and abs(y) <= FIELD_LENGTH_M / 2


@dataclass(frozen=True)
class Trial:
    range_m: float
    bearing_deg: float
    yaw_offset_deg: float = 0.0
    balls: int = 8
    side: str = "blue"
    intake: bool = True
    jitter_m: float = 0.0
    duration_s: float = 3.2
    seed: int = 777
    bridge: bool = False


# Two measured chassis-frame snapshots from the same teleop match. The
# last ball in each group was between the pickup and storage beams.
BRIDGE_LOCAL_M = {
    21: (
        (.4159, .2516, .4335), (.1945, .2541, .6060), (.1400, -.1304, .6393),
        (.2644, -.1242, .5566), (.3630, .0135, .3254), (-.0645, -.2585, .5634),
        (-.0795, .2583, .5917), (.0630, -.2584, .6414), (.1283, .1247, .6411),
        (.3460, -.0057, .5166), (-.0756, -.1308, .6408), (.3883, -.1059, .4136),
        (.3664, .1742, .3181), (.2259, -.2679, .5699), (-.0214, .1275, .6342),
        (.0554, .2575, .6433), (.0564, -.0066, .6413), (.4139, .1028, .4403),
        (-.0758, .0025, .5724), (.3262, .2615, .5448), (.3933, -.1556, .2723),
    ),
    6: (
        (.4124, .2580, .4340), (.3621, .0092, .3271), (.3112, -.2580, .3473),
        (.3658, .1711, .3211), (.4130, .0934, .4403), (.3928, -.1556, .2740),
    ),
}
BRIDGE_TRIALS = tuple(
    Trial(3.0, bearing, balls=n, intake=False, duration_s=5., bridge=True)
    for bearing in (-41, -14) for n in BRIDGE_LOCAL_M
)


# Distinct from the range and motor sweeps used to fit the shooter.
TRIALS = (
    Trial(1.80, 12),
    Trial(2.23, -21, jitter_m=0.0015),
    Trial(2.73, 25, 24, duration_s=5),
    Trial(3.23, -30),
    Trial(3.78, 35, -39, duration_s=5),
    Trial(4.22, -34, jitter_m=0.0015),
    Trial(4.55, 36),
    Trial(2.32, 18, balls=28, jitter_m=0.0015, duration_s=4.5),
    Trial(3.32, -29, balls=28, duration_s=4.5),
    Trial(4.10, 30, balls=28, duration_s=4.5),
    Trial(2.60, -17, side="red", intake=False),
    Trial(3.67, -34, 47, side="red", duration_s=5),
)


# Second, separately staged group. Run from a fresh process for comparable contacts.
EXTRA_TRIALS = (
    Trial(1.95, 14, jitter_m=0.001, seed=7),
    Trial(2.56, -18, 50, duration_s=4.5),
    Trial(3.13, 28, balls=28, jitter_m=0.001, seed=8, duration_s=5),
    Trial(3.90, -35, balls=28, jitter_m=0.001, seed=9, duration_s=5),
    Trial(4.35, 37, balls=28, jitter_m=0.001, seed=10, duration_s=5),
    Trial(2.68, -15, balls=28, side="red", duration_s=5),
    Trial(3.54, -37, 57, side="red", duration_s=5),
    Trial(4.45, 39, -27, duration_s=5),
)


# Hold pose and hopper size fixed. Vary only the sub-ball-scale packing.
REPEAT_TRIALS = tuple(
    Trial(d, bearing, balls=28, jitter_m=0.0015, seed=seed, duration_s=5)
    for d, bearing in ((3.00, 24), (4.00, -36))
    for seed in range(21, 26)
)


# Additional poses chosen after freezing the motor curve and control logic.
CHECK_TRIALS = (
    Trial(2.08, -8, -32, duration_s=4.5),
    Trial(2.48, 21, balls=28, jitter_m=0.002, seed=41, duration_s=5),
    Trial(2.90, -27, 20, side="red", duration_s=4.5),
    Trial(3.24, 31, balls=28, side="red", jitter_m=0.002, seed=42, duration_s=5),
    Trial(3.58, -24, balls=28, jitter_m=0.002, seed=43, duration_s=5),
    Trial(3.85, 33, 35, duration_s=4.5),
    Trial(4.16, -39, balls=28, jitter_m=0.002, seed=44, duration_s=5),
    Trial(4.50, 40, side="red", jitter_m=0.002, seed=45, duration_s=4.5),
)


# Loaded starts with initial heading errors up to a near U-turn.
TURN_TRIALS = (
    Trial(2.35, 17, 64, 28, jitter_m=0.0015, seed=131, duration_s=6),
    Trial(2.65, -20, -105, 28, jitter_m=0.0015, seed=132, duration_s=6),
    Trial(3.15, 31, 133, 28, jitter_m=0.0015, seed=133, duration_s=6),
    Trial(3.6, -38, 78, 28, jitter_m=0.0015, seed=134, duration_s=6),
    Trial(4.05, 36, -65, 28, jitter_m=0.0015, seed=135, duration_s=6),
    Trial(4.45, 39, -27, 8, jitter_m=0, seed=136, duration_s=6),
    Trial(2.95, -14, 168, 28, jitter_m=0.0015, seed=137, duration_s=6),
    Trial(3.85, 36, 45, 28, jitter_m=0.0015, seed=138, duration_s=6),
)


# Additional jittered loads and orientations for independent checks.
MIXED_TRIALS = (
    Trial(2.16, 21, -44, 8, side="blue", jitter_m=0.002, seed=331, duration_s=6),
    Trial(2.72, -25, 69, 28, side="blue", jitter_m=0.002, seed=332, duration_s=6),
    Trial(3.02, 19, -56, 28, side="blue", jitter_m=0.002, seed=333, duration_s=6),
    Trial(3.36, -32, 97, 8, side="red", jitter_m=0.002, seed=334, duration_s=6),
    Trial(3.49, 25, 22, 28, side="blue", jitter_m=0.002, seed=335, duration_s=6),
    Trial(3.74, 35, -83, 8, side="blue", jitter_m=0.002, seed=336, duration_s=6),
    Trial(4.08, -32, 41, 28, side="blue", jitter_m=0.002, seed=337, duration_s=6),
    Trial(4.26, 36, 36, 8, side="red", jitter_m=0.002, seed=338, duration_s=6),
    Trial(4.4, 38, -52, 28, side="blue", jitter_m=0.002, seed=339, duration_s=6),
    Trial(4.52, -39, 45, 8, side="blue", jitter_m=0.002, seed=340, duration_s=6),
)


def stage_trial(rig, trial):
    c, robot, fuel = rig.controller, rig.robot, rig.fuel
    a = math.radians(trial.bearing_deg)
    sign = 1.0 if trial.side == "blue" else -1.0
    direction = np.array([math.sin(a), math.cos(a) * sign])
    x, y = HUB_TARGETS[trial.side][:2] - direction * trial.range_m
    yaw = math.atan2(-direction[1], -direction[0]) + math.radians(trial.yaw_offset_deg)
    # Unused balls stay on the neutral carpet. Clear any prior returns.
    positions = np.array(
        [[-2.9 + 0.19 * (i % 6), -0.6 + 0.19 * (i // 6), 0.077] for i in range(fuel.count)],
        np.float32,
    )
    fuel.set_linear_velocities(np.zeros_like(positions))
    fuel.set_angular_velocities(np.zeros_like(positions))
    fuel.set_world_poses(positions=positions)
    robot.set_world_pose(
        position=np.array([x, y, 0.015], np.float32),
        orientation=np.array([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)], np.float32),
    )
    robot.set_joint_positions(np.zeros(len(robot.dof_names), np.float32))
    robot.set_joint_velocities(np.zeros(len(robot.dof_names), np.float32))
    robot.set_linear_velocity(np.zeros(3, np.float32))
    robot.set_angular_velocity(np.zeros(3, np.float32))
    c.reset_match_state()
    c.snap_storage_state(True)
    c.drive_swerve(0.0, 0.0, 0.0)
    for _ in range(80):
        rig.sim.step(render=False)
    origin, q = c.chassis_pose()
    if trial.bridge:
        local = np.asarray(BRIDGE_LOCAL_M[trial.balls], np.float32)
    else:
        local = np.vstack([FEEDER_READY_LOCAL, _LIVE_EXTRA_LOCAL])[: trial.balls].copy()
    if trial.jitter_m:
        local += np.random.default_rng(trial.seed).uniform(
            -trial.jitter_m, trial.jitter_m, local.shape
        )
    positions[: trial.balls] = local @ quat_wxyz_to_matrix(q).T + origin
    fuel.set_world_poses(positions=positions)
    fuel.set_linear_velocities(np.zeros_like(positions))
    fuel.set_angular_velocities(np.zeros_like(positions))
    c.intake_on = trial.intake
    if trial.bridge:
        c.sync_magazine(fuel)
        c.set_storage_extended(False)


def measure(rig, trial):
    stage_trial(rig, trial)
    c = rig.controller
    router = HubRouter(rig.fuel, rig.fuel.count)
    router.sandbox = True
    exits = []
    started = None
    exit_errors = []
    off_target = []
    below_floor = {}
    first_feed_error = None
    # Settle the load for 300 ms, then hold the same fire request as in teleop.
    for tick in range(-round(0.3 * CONTROL_HZ), round(trial.duration_s * CONTROL_HZ)):
        t = tick / CONTROL_HZ
        router.step(t + 0.3)
        c.step_mechanisms(1 / CONTROL_HZ)
        c.step_intake(rig.fuel, set(router.pending))
        if tick < 0:
            c.drive_swerve(0.0, 0.0, 0.0)
            idle = c.update(rig.fuel, t, trial.side, allow_drive=False)
            if idle["feeding"] or idle["fired_indices"] or idle["flywheel_command_rps"] <= 0:
                raise RuntimeError(f"Invalid standby before {trial}")
        else:
            if tick == 0:
                carried = c.pen_reserved if trial.bridge else c.captured_indices
                if carried != set(range(trial.balls)):
                    raise RuntimeError(f"Invalid starting inventory for {trial}")
                if trial.bridge and c.mechanism_phase != "FEEDER_STAGING":
                    raise RuntimeError("Expected a blocked fold before firing")
            c.state_machine.press_hold()
            status = c.update(rig.fuel, t, trial.side, allow_drive=True)
            if trial.bridge and c.intake_running:
                raise RuntimeError("Field pickup activated during a blocked fold")
            error = status["solution"]["yaw_error_deg"]
            if status["feeding"]:
                if not status["aim_locked"]:
                    raise RuntimeError(f"Feeding without lock at {t} s in {trial}")
                if started is None:
                    started = t
                    first_feed_error = error
            for i in status["fired_indices"]:
                exits.append((int(i), t))
                exit_errors.append(error)
                if abs(error) > SCORE_RELEASE_TOLERANCE_DEG:
                    off_target.append(int(i))
            # Exclude balls temporarily parked by the HUB return queue.
            xyz = rig.fuel.get_world_poses()[0][: trial.balls]
            for i in np.flatnonzero(xyz[:, 2] < 0):
                if i not in router.pending and i not in below_floor:
                    below_floor[int(i)] = {"time_s": t, "position_m": xyz[i].tolist()}
                    print("BELOW_FLOOR", int(i), below_floor[int(i)], flush=True)
            if exits and not c.magazine and t - exits[-1][1] > 1.65:
                break
        for _ in range(SUBSTEPS):
            rig.sim.step(render=False)
    scored = [int(i) for team, i in router.score_events if team == trial.side and i < trial.balls]
    if len(set(scored)) != len(scored) or not set(scored).issubset(i for i, _ in exits):
        raise RuntimeError(f"Unattributed HUB crossing for {trial}")
    return {
        "trial": asdict(trial),
        "feed_s": started,
        "feed_yaw_error_deg": first_feed_error,
        "exit_yaw_errors_deg": exit_errors,
        "off_target_exits": off_target,
        "before_feed_exits": [i for i, t in exits if started is None or t <= started],
        "below_floor": sorted(below_floor),
        "first_below_floor": below_floor,
        "below_carpet": sorted(i for i, hit in below_floor.items()
                               if below_carpet(hit["position_m"])),
        "exits": exits,
        "scored": scored,
        "points": len(scored),
        "held": len(c.magazine),
        "last_exit_s": exits[-1][1] if exits else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    suites = {
        "main": TRIALS,
        "extra": EXTRA_TRIALS,
        "repeat": REPEAT_TRIALS,
        "check": CHECK_TRIALS,
        "turn": TURN_TRIALS,
        "mixed": MIXED_TRIALS,
        "bridge": BRIDGE_TRIALS,
    }
    parser.add_argument("--suite", choices=suites, default="main")
    args = parser.parse_args()
    trials = suites[args.suite]
    if args.out is None:
        suffix = "" if args.suite == "main" else f"_{args.suite}"
        args.out = Path(f"runs/shot_accuracy{suffix}.json")
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    os.environ.setdefault("FRC_FIELD", "official")
    sys.argv = sys.argv[:1]
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "multi_gpu": False})
    try:
        rig = ValidationRig(max(t.balls for t in trials))
        rows = []
        for trial in trials:
            row = measure(rig, trial)
            rows.append(row)
            print(
                f"{trial.side} {trial.range_m:.2f} m  {row['points']}/{trial.balls}   held {row['held']}",
                flush=True,
            )
        summary = {
            "suite": args.suite,
            "physics_contract": PHYSICS_CONTRACT,
            "official_field": bool(rig.stats["first_welded_field"]),
            "points": sum(r["points"] for r in rows),
            "balls": sum(t.balls for t in trials),
            "exits": sum(len(r["exits"]) for r in rows),
            "off_target_exits": sum(len(r["off_target_exits"]) for r in rows),
            "before_feed_exits": sum(len(r["before_feed_exits"]) for r in rows),
            "below_floor": sum(len(r["below_floor"]) for r in rows),
            "below_carpet": sum(len(r["below_carpet"]) for r in rows),
            "outside_field_below_floor": sum(
                len(r["below_floor"]) - len(r["below_carpet"]) for r in rows
            ),
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps({"summary": summary, "trials": rows}, indent=2, allow_nan=False),
            encoding="utf8",
        )
        print("SHOT_ACCURACY", json.dumps(summary), flush=True)
        if args.suite == "bridge" and any(
            sorted(i for i, _ in row["exits"]) != list(range(row["trial"]["balls"]))
            or row["before_feed_exits"] or row["below_carpet"]
            for row in rows
        ):
            raise RuntimeError("A bridge trial failed to unload cleanly")
        rig.sim.stop()
    finally:
        app.close()


if __name__ == "__main__":
    main()
