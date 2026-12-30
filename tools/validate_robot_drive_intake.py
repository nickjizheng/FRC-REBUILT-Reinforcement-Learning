#!/usr/bin/env python3
"""Check field-centric swerve, powered pickup and bump retention in PhysX."""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from frc_rebuilt.competition_robot import (
    DRIVER_CONTROL_DT_S, FRC_PRELOAD_COUNT, ROBOT_ROOT_PATH, CompetitionRobotController,
)
from frc_rebuilt.robot_model import quat_wxyz_to_matrix
from frc_rebuilt.rollers import PHYSICS_HZ
from frc_rebuilt.rules import FUEL_RADIUS_M

CONTROL_HZ = round(1 / DRIVER_CONTROL_DT_S)
SUBSTEPS = round(PHYSICS_HZ * DRIVER_CONTROL_DT_S)


def carpet_layout(xy):
    """Reject overlapping test fixtures before touching the physics scene."""
    xy = np.asarray(xy, np.float32).reshape(-1, 2)
    d = np.linalg.norm(xy[:, None] - xy[None, :], axis=2)
    np.fill_diagonal(d, np.inf)
    if not np.isfinite(xy).all() or np.any(d < 2 * FUEL_RADIUS_M + .005):
        raise ValueError("Invalid or overlapping FUEL rows")
    return np.column_stack((xy, np.full(len(xy), FUEL_RADIUS_M + .002, np.float32)))


def parked_row(count):
    # Flat neutral carpet well away from both field-centric drive tests.
    return [(-2.50, -2.0 + i * .20) for i in range(count)]


class ValidationRig:
    """Shared driver and sensor cadence for the drive, fill and trench checks."""

    def __init__(self, count):
        import omni.usd
        from pxr import Gf
        from isaacsim.core.api import SimulationContext
        from isaacsim.core.prims import RigidPrim, SingleArticulation
        from frc_rebuilt.isaac_scene import SceneBuilder

        if SUBSTEPS * CONTROL_HZ != PHYSICS_HZ:
            raise ValueError("Validation requires an integral number of physics steps per command")
        context = omni.usd.get_context()
        context.new_stage()
        stage = context.get_stage()
        self.stats = SceneBuilder(stage, max_fuel=count, articulated_robot=True).build()
        # The scene's usual trench spawn expects a compact robot. Start clear of
        # the roof during sim.reset(), before any joint targets can be applied.
        root = stage.GetPrimAtPath(ROBOT_ROOT_PATH)
        root.GetAttribute("xformOp:translate").Set(Gf.Vec3d(1.52, -5.55, .02))
        root.GetAttribute("xformOp:orient").Set(Gf.Quatf(1., 0., 0., 0.))
        self.sim = SimulationContext(
            physics_dt=1 / PHYSICS_HZ, rendering_dt=1 / 60, stage_units_in_meters=1.0
        )
        self.sim.reset()
        self.fuel = RigidPrim("/World/Fuel/Fuel_.*", reset_xform_properties=False)
        self.fuel.initialize()
        self.robot = SingleArticulation(ROBOT_ROOT_PATH)
        self.robot.initialize()
        self.controller = CompetitionRobotController()
        self.controller.initialize(self.robot)

    def reset(self, x, y, yaw, xy, *, preload=False):
        """Place all bodies once per trial. No FUEL pose writes during a run."""
        positions = carpet_layout(xy)
        if len(positions) != self.fuel.count:
            raise ValueError("Provide one floor position per FUEL body")
        if np.any(np.linalg.norm(positions[:, :2] - [x, y], axis=1) < .85):
            raise ValueError("Floor FUEL too close to the robot at reset")
        self.fuel.set_world_poses(positions=positions)
        self.fuel.set_linear_velocities(np.zeros_like(positions))
        self.fuel.set_angular_velocities(np.zeros_like(positions))
        self.robot.set_world_pose(
            position=np.array([x, y, .02], np.float32),
            orientation=np.array([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)], np.float32),
        )
        self.robot.set_joint_positions(np.zeros(len(self.robot.dof_names), np.float32))
        self.robot.set_joint_velocities(np.zeros(len(self.robot.dof_names), np.float32))
        self.robot.set_linear_velocity(np.zeros(3, np.float32))
        self.robot.set_angular_velocity(np.zeros(3, np.float32))
        self.controller.reset_match_state()
        self.controller.snap_storage_state(True)
        self.controller.intake_on = False
        if preload:
            # Use precisely the competition reset positions for the eight
            # starting balls. No extra bodies get placed in the hopper.
            self.controller.preload(self.fuel, FRC_PRELOAD_COUNT)
        for _ in range(CONTROL_HZ):
            self.tick()

    def tick(self, forward=0., strafe=0., *, turn=0., before_physics=None):
        c = self.controller
        c.step_mechanisms(DRIVER_CONTROL_DT_S)
        c.drive(forward, turn, strafe)
        c.step_intake(self.fuel, set(), dt_s=DRIVER_CONTROL_DT_S)
        # Match teleop standby on every non-shooting tick, including pickup.
        state = c.update(self.fuel, self.sim.current_time, allow_drive=False)
        if state["feeding"] or state["fired_indices"]:
            raise RuntimeError(f"Unrequested feed or launch while driving: {state}")
        if before_physics is not None:
            before_physics(self)
        for _ in range(SUBSTEPS):
            self.sim.step(render=False)
        c.sync_magazine(self.fuel)
        if c.shots_fired:
            raise RuntimeError("Unrequested muzzle crossing while driving")
        p, q = c.chassis_pose()
        if not (np.isfinite(p).all() and np.isfinite(q).all()):
            raise RuntimeError("Non-finite chassis pose")
        return p, q

    def local_balls(self):
        poses, _ = self.fuel.get_world_poses()
        p, q = self.controller.chassis_pose()
        local = (np.asarray(poses) - p) @ quat_wxyz_to_matrix(q)
        if not np.isfinite(local).all():
            raise RuntimeError("Non-finite FUEL pose")
        return local

    def finish(self, name, result):
        self.sim.stop()
        result.update(physics_hz=PHYSICS_HZ, control_hz=CONTROL_HZ,
                      physics_contract=self.stats["physics_contract"],
                      first_welded_field=bool(self.stats["first_welded_field"]))
        output = PROJECT / "runs" / f"robot_{name}_validation.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
        print(f"CompetitionRobot_{name.upper()} " + json.dumps(result), flush=True)
        if not result["passed"]:
            raise RuntimeError(f"Robot {name} acceptance failed. See {output}")


def main() -> None:
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    sys.argv = [sys.argv[0]]
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True})
    try:
        rig = ValidationRig(FRC_PRELOAD_COUNT)
        c = rig.controller
        parking = parked_row(FRC_PRELOAD_COUNT)

        def displacement(yaw, forward, strafe):
            rig.reset(0., 0., yaw, parking)
            start, _ = c.chassis_pose()
            for _ in range(CONTROL_HZ):
                end, _ = rig.tick(forward, strafe)
            return end - start

        w = displacement(math.pi / 2, 1., 0.)
        a = displacement(-math.pi / 3, 0., 1.)

        # Drive up to a stationary ball from outside the robot envelope.
        yaw = .4
        direction = np.array([math.cos(yaw), math.sin(yaw)])
        rig.reset(0., 0., yaw, [direction * .95, *parking[1:]])
        c.intake_on = True
        samples = []
        for _ in range(4 * CONTROL_HZ):
            p, _ = c.chassis_pose()
            command = direction * (.18 if p[:2] @ direction < .50 else 0.)
            rig.tick(*command)
            samples.append(rig.local_balls()[0].tolist())
            if 0 in c.captured_indices:
                break
        c.intake_on = False
        for _ in range(CONTROL_HZ):
            rig.tick()
        intake_pass = 0 in c.captured_indices

        # Start a separate preloaded trial below the blue BUMP.
        rig.reset(1.52, -5.55, 0., parking, preload=True)
        max_z, max_tilt = -math.inf, 0.
        crossed = False
        for _ in range(6 * CONTROL_HZ):
            p, q = rig.tick(strafe=1.)
            max_z = max(max_z, float(p[2]))
            max_tilt = max(max_tilt, math.acos(float(np.clip(
                1 - 2 * (q[1] ** 2 + q[2] ** 2), -1., 1.
            ))))
            if p[1] > -2.45:
                crossed = True
                break
        for _ in range(CONTROL_HZ):
            rig.tick()
        retained = len(set(range(FRC_PRELOAD_COUNT)) & c.captured_indices)
        stable = max_z < .65 and max_tilt < math.radians(45)
        result = {
            "w_field_displacement": w.tolist(), "a_field_displacement": a.tolist(),
            "w_pass": float(w[0]) > .35, "a_pass": float(a[1]) > .35,
            "intake_pass": intake_pass, "intake_local_samples_m": samples,
            "bump_crossed": crossed, "bump_max_robot_z_m": max_z,
            "bump_max_tilt_deg": math.degrees(max_tilt), "stability_pass": stable,
            "retained_preloads": retained, "retention_pass": retained == FRC_PRELOAD_COUNT,
        }
        result["passed"] = all(result[key] for key in (
            "w_pass", "a_pass", "intake_pass", "bump_crossed", "stability_pass", "retention_pass"
        ))
        rig.finish("drive_intake", result)
    finally:
        app.close()


if __name__ == "__main__":
    main()
