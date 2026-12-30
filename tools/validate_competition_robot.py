#!/usr/bin/env python3
"""Detailed PhysX validation for the imported Competition Robot CAD/controller."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=PROJECT / "runs/competition_robot_validation.json")
    args = parser.parse_args()
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    sys.argv = [sys.argv[0]]
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True})
    results: dict[str, object] = {}
    try:
        import omni.usd
        from isaacsim.core.api import SimulationContext
        from isaacsim.core.prims import RigidPrim, SingleArticulation

        from frc_rebuilt.isaac_scene import HubRouter, SceneBuilder
        from frc_rebuilt.competition_robot import ROBOT_ROOT_PATH, CompetitionRobotController

        from frc_rebuilt.rollers import PHYSICS_HZ, step_frame
        from frc_rebuilt.competition_robot import quat_wxyz_to_matrix

        context = omni.usd.get_context()
        context.new_stage()
        builder = SceneBuilder(context.get_stage(), max_fuel=16, articulated_robot=True)
        stats = builder.build()
        fuel = RigidPrim("/World/Fuel/Fuel_.*", reset_xform_properties=False)
        sim = SimulationContext(physics_dt=1 / PHYSICS_HZ, rendering_dt=1 / 60, stage_units_in_meters=1.0)
        sim.reset()
        fuel.initialize()
        robot = SingleArticulation(ROBOT_ROOT_PATH)
        robot.initialize()
        controller = CompetitionRobotController()
        controller.initialize(robot)
        for render in (True, False, True):
            before = sim.current_time
            step_frame(sim, render=render)
            if not math.isclose(sim.current_time - before, 1 / 60, abs_tol=1.e-6):
                raise RuntimeError("Incorrect rendered or unrendered physics clock")

        def position(x: float, y: float, yaw: float) -> None:
            robot.set_world_pose(
                position=np.array([x, y, .015], np.float32),
                orientation=np.array([math.cos(yaw / 2), 0., 0., math.sin(yaw / 2)], np.float32),
            )
            robot.set_linear_velocity(np.zeros(3, np.float32))
            robot.set_angular_velocity(np.zeros(3, np.float32))
            robot.set_joint_velocities(np.zeros(len(robot.dof_names), np.float32))
            controller.reset_match_state()
            controller.snap_storage_state(True)
            controller.drive_swerve(0., 0., 0.)
            for _ in range(80):
                sim.step(render=False)

        # Only reset operations specify ball poses. Sample the same muzzle,
        # occupancy and HUB events used by the controller during a match.
        position(0., -6.1, -math.pi / 2)
        controller.preload(fuel, 8)
        controller.intake_on = False
        router = HubRouter(fuel, 16)
        held, exits = [], []
        peaks = np.zeros(8)
        control_stride = PHYSICS_HZ // 30
        for k in range(4 * PHYSICS_HZ):
            if k % control_stride == 0:
                now = k / PHYSICS_HZ
                controller.step_intake(fuel, set(router.pending))
                router.step(now)
                if k == 9 * control_stride:
                    held = list(map(int, controller.magazine))
                if now >= .3:
                    controller.state_machine.press_hold()
                    status = controller.update(fuel, now, "blue", allow_drive=False)
                    exits.extend(map(int, status["fired_indices"]))
                controller.drive_swerve(0., 0., 0.)
                peaks = np.maximum(peaks, np.asarray(fuel.get_world_poses()[0])[:8, 2])
            sim.step(render=False)
        scores = [int(i) for side, i in router.score_events if side == "blue"]

        position(1.7, -6.3, 0.)
        p, q = controller.chassis_pose()
        incoming = np.array([[.6, y, .076] for y in (0., .185, -.185)], np.float32)
        ids = np.arange(8, 11, dtype=np.int32)
        fuel.set_world_poses(positions=incoming @ quat_wxyz_to_matrix(q).T + p, indices=ids)
        fuel.set_linear_velocities(np.tile([-1., 0., 0.], (3, 1)).astype(np.float32), indices=ids)
        controller.intake_on = True
        for k in range(2 * PHYSICS_HZ):
            if k % control_stride == 0:
                controller.step_intake(fuel, set(router.pending))
                router.step(4 + k / PHYSICS_HZ)
                controller.drive_swerve(.5 if k / PHYSICS_HZ < .61 else 0., 0., 0.)
            sim.step(render=False)
        controller.sync_magazine(fuel, set(router.pending))
        stored = sorted(set(map(int, controller.magazine)).intersection(ids.tolist()))
        passed = (
            sorted(held) == sorted(exits) == list(range(8))
            and set(scores).issubset(exits) and 0 < len(scores) == len(set(scores))
            and stored == ids.tolist() and np.isfinite(fuel.get_world_poses()[0]).all()
        )
        results = dict(
            passed=bool(passed), scene=stats, physics_hz=PHYSICS_HZ,
            held_after_300ms=held, muzzle_exits=exits, peak_z_m=peaks.round(4).tolist(),
            blue_throat_crossings=scores, intake_retained_after_2s=stored,
            hub=router.stats(),
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf-8")
        print("COMPETITION_ROBOT_VALIDATION " + json.dumps(results), flush=True)
        sim.stop()
    finally:
        app.close()
    if not results.get("passed"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
