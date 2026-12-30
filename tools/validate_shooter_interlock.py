"""Exercise the standby shooter with a loaded BUMP crossing and a bench pressure test.

No shot request is issued in either test. The pickup starts with all
60 non-preload balls on the field. The bench test externally loads four
preloads from below to stress the physical stop. Its input force is a test
load. It does not estimate the forces seen in any particular match.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

if __package__:
    from .validate_robot_drive_intake import CONTROL_HZ, SUBSTEPS, ValidationRig
else:
    from validate_robot_drive_intake import CONTROL_HZ, SUBSTEPS, ValidationRig

from frc_rebuilt.competition_robot import FRC_PRELOAD_COUNT, PHYSICS_CONTRACT, ROBOT_ROOT_PATH
from frc_rebuilt.rollers import MUZZLE

PRESS_N = 150.
COUNT = FRC_PRELOAD_COUNT + 60


def pressure(rig, chassis):
    """Apply the load only to the four lower preloads, below the drum."""
    z = rig.local_balls()[:4, 2]
    vz = rig.fuel.get_linear_velocities()[:4, 2]
    ids = np.flatnonzero((z < .355) & (vz < 2.)).astype(np.int32)
    if ids.size:
        force = np.zeros((len(ids), 3), np.float32)
        force[:, 2] = PRESS_N
        # The press reacts against the chassis directly below the loaded
        # balls. Without this reaction the bench itself could tip the robot.
        center = rig.fuel.get_world_poses(indices=ids)[0].mean(axis=0, keepdims=True)
        chassis.apply_forces_and_torques_at_pos(
            forces=-force.sum(axis=0, keepdims=True), positions=center
        )
        rig.fuel.apply_forces(force, indices=ids)


def crossings(before, after):
    """Check the physical plane independently of controller arming and IDs."""
    plane = MUZZLE[2] + .055
    for i in np.flatnonzero((before[:, 2] <= plane) & (after[:, 2] > plane)):
        delta = after[i] - before[i]
        hit = before[i] + delta * ((plane - before[i, 2]) / delta[2])
        if -.445 <= hit[0] <= -.17 and abs(hit[1]) <= .315:
            yield int(i)


def measure(rig, *, bench):
    x = 1.69
    xy = [(-3.4 + .18 * j, .3) for j in range(FRC_PRELOAD_COUNT)]
    xy += [(x + dx, 1.2 - .19 * j) for j in range(15) for dx in (-.255, -.085, .085, .255)]
    if bench:
        from isaacsim.core.prims import RigidPrim

        rig.reset(-1.57, -5.55, 0., xy, preload=True)
        chassis = RigidPrim(f"{ROBOT_ROOT_PATH}/chassis", reset_xform_properties=False)
        chassis.initialize()
    else:
        rig.reset(x, 2.15, -math.pi / 2, xy, preload=True)
    c = rig.controller
    c.intake_on = True
    previous = rig.local_balls()
    raw = []
    peak_load = 0
    peak_tilt = peak_throat_z = 0.
    min_rpm = math.inf
    legs = 0
    p, _ = c.chassis_pose()
    for tick in range(64 if bench else 760):
        drive = 0.
        if not bench:
            if (legs % 2 == 0 and p[1] < -5.2) or (legs % 2 == 1 and p[1] > -1.9):
                legs += 1
                if legs == 3:
                    break
            drive = (-1., .8, -.8)[legs]
            if not legs and p[1] > -1.7:
                drive = -.18
        c.step_mechanisms(1 / CONTROL_HZ)
        c.drive(0., 0., drive)
        c.step_intake(rig.fuel, set(), dt_s=1 / CONTROL_HZ)
        state = c.update(rig.fuel, rig.sim.current_time, allow_drive=False)
        if state["feeding"]:
            raise RuntimeError("Uncommanded feeder activation")
        for _ in range(SUBSTEPS):
            if bench and tick < 48:
                pressure(rig, chassis)
            rig.sim.step(render=False)
        c.sync_magazine(rig.fuel)
        p, q = c.chassis_pose()
        tilt = math.acos(np.clip(1 - 2 * (q[1] ** 2 + q[2] ** 2), -1., 1.))
        peak_tilt = max(peak_tilt, math.degrees(tilt))
        peak_load = max(peak_load, len(c.magazine))
        min_rpm = min(min_rpm, c.measured_flywheel_rps() * 60)
        local = rig.local_balls()
        if c.feeder_queue:
            peak_throat_z = max(peak_throat_z, float(local[c.feeder_queue, 2].max()))
        for i in crossings(previous, local):
            raw.append({"id": i, "t_s": (tick + 1) / CONTROL_HZ,
                        "from_m": previous[i].tolist(), "to_m": local[i].tolist()})
        if raw or c.shots_fired:
            break
        previous = local
    exercised = (peak_throat_z > .24 and peak_tilt < 5.) if bench else (
        peak_load >= 56 and peak_tilt >= 8. and legs == 3
    )
    return {
        "case": "bench" if bench else "pickup",
        "external_load_n_per_ball": PRESS_N if bench else 0.,
        "peak_held": peak_load,
        "peak_tilt_deg": peak_tilt,
        "bump_crossings": legs,
        "peak_throat_z_m": peak_throat_z,
        "min_drum_rpm": min_rpm,
        "controller_exits": c.shots_fired,
        "physical_exits": raw,
        "passed": bool(exercised and min_rpm > 600 and not raw and not c.shots_fired),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/shooter_interlock.json"))
    parser.add_argument("--bench-only", action="store_true")
    args = parser.parse_args()
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    os.environ.setdefault("FRC_FIELD", "official")
    sys.argv = sys.argv[:1]
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "multi_gpu": False})
    try:
        rig = ValidationRig(COUNT)
        trials = []
        for bench in ([True] if args.bench_only else [True, False]):
            trial = measure(rig, bench=bench)
            trials.append(trial)
            print("SHOOTER_INTERLOCK", json.dumps(trial), flush=True)
        rig.sim.stop()
        result = {"physics_contract": PHYSICS_CONTRACT, "trials": trials}
        args.out.parent.mkdir(exist_ok=True, parents=True)
        args.out.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
        if not all(t["passed"] for t in trials):
            raise RuntimeError(f"Standby interlock test failed. See {args.out}")
    except Exception:
        # Pass the failure to Kit before fast shutdown takes over the process.
        import omni.kit.app
        omni.kit.app.get_app().post_quit(1)
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
