"""Floor pickup, brake, auto-aim and fire in the actual validation rig.

From the repository root, use the Isaac interpreter with --out FILE.
Stage four lanes of six balls on the carpet, never inside the robot.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools")]
sys.dont_write_bytecode = True

# Starting x, y, field-centric direction along x. The rear shooter has to
# turn to face the HUB after collecting each load. All rows are on flat carpet.
STARTS = [(-0.60, -5.46, 1), (0.05, -6.00, 1), (-0.67, -6.54, -1), (-0.87, 6.05, -1)]
ROWS = 6
LANES = (-0.255, -0.085, 0.085, 0.255)


def run(rig, x, y, direction):
    from validate_robot_drive_intake import CONTROL_HZ as hz
    from validate_robot_drive_intake import SUBSTEPS

    from frc_rebuilt.isaac_scene import HubRouter

    side = "blue" if y < 0 else "red"
    xy = [(x + direction * (0.95 + 0.19 * row), y + lane) for row in range(ROWS) for lane in LANES]
    rig.reset(x, y, 0.0 if direction == 1 else math.pi, xy)
    c = rig.controller
    c.intake_on = True
    below, picked = {}, set()
    peak = 0

    def observe(t, pending=()):
        nonlocal peak
        picked.update(c.captured_indices)
        peak = max(peak, len(c.magazine))
        pos = np.asarray(rig.fuel.get_world_poses()[0])
        if not np.isfinite(pos).all():
            raise RuntimeError("Non-finite FUEL pose")
        for i in map(int, np.flatnonzero(pos[:, 2] < 0.0)):
            if i not in pending and i not in below:
                below[i] = {
                    "elapsed_s": t,
                    "xyz": pos[i].tolist(),
                    "inside_carpet": bool(abs(pos[i, 0]) <= 4.572 and abs(pos[i, 1]) <= 11.2776),
                }

    traversed = False
    for tick in range(9 * hz):
        p, _ = rig.tick(forward=0.20 * direction)
        observe((tick + 1) / hz)
        if direction * (p[0] - xy[-1][0]) >= -0.25:
            traversed = True
            break
    pickup_s = (tick + 1) / hz
    for tick in range(hz):
        rig.tick()
        observe(pickup_s + (tick + 1) / hz)
    trigger_ids = sorted(map(int, c.captured_indices))
    trigger_pose = c.chassis_pose()[0].tolist()
    trigger_yaw = math.degrees(c.chassis_yaw())
    initial = c.solve_auto_aim(side)
    pickup_ids = sorted(map(int, picked))
    peak_at_trigger = peak
    router = HubRouter(rig.fuel, rig.fuel.count)
    router.sandbox = True
    shots, goals = [], []
    feed_s = None
    c.state_machine.auto_align = True
    # Hold for at most 5 s and leave 2 s to observe the last flight.
    for tick in range(7 * hz + 1):
        t = tick / hz
        router.step(t)
        for alliance, i in router.score_events:
            goals.append({"id": int(i), "side": alliance, "t": t})
        router.score_events.clear()
        c.step_mechanisms(1 / hz)
        c.step_intake(rig.fuel, set(router.pending), dt_s=1 / hz)
        observe(pickup_s + 1 + t, router.pending)
        if t < 5:
            c.state_machine.press_hold()
        else:
            c.state_machine.release_hold()
        state = c.update(rig.fuel, t, side, allow_drive=True)
        if state["feeding"] and feed_s is None:
            feed_s = t
        for i in state["fired_indices"]:
            aim = state["solution"]
            shots.append(
                {
                    "id": int(i),
                    "t": t,
                    "yaw_deg": math.degrees(c.chassis_yaw()),
                    "yaw_error_deg": float(aim["yaw_error_deg"]),
                    "distance_m": float(aim["distance_m"]),
                }
            )
        if shots and not c.magazine and t - shots[-1]["t"] > 2:
            break
        if tick < 7 * hz:
            for _ in range(SUBSTEPS):
                rig.sim.step(render=False)
    scored = [g["id"] for g in goals if g["side"] == side]
    fired = {e["id"] for e in shots}
    if len(set(scored)) != len(scored) or not set(scored) <= fired:
        raise RuntimeError(f"Unexpected score events at {x}, {y}")
    return {
        "side": side,
        "start": [x, y, direction],
        "offered": len(xy),
        "traversed": traversed,
        "pickup_s": pickup_s,
        "unique_pickups": len(pickup_ids),
        "peak_pickup": peak_at_trigger,
        "inventory_trigger": len(trigger_ids),
        "trigger_ids": trigger_ids,
        "trigger_xyz": trigger_pose,
        "trigger_yaw_deg": trigger_yaw,
        "trigger_yaw_error_deg": float(initial["yaw_error_deg"]),
        "trigger_range_m": float(initial["distance_m"]),
        "feed_s": feed_s,
        "end_s": t,
        "shots": len(shots),
        "shot_events": shots,
        "scores": len(scored),
        "goals": goals,
        "held": len(c.magazine),
        "below_floor": len(below),
        "below_floor_first": below,
        "end_yaw_error_deg": float(state["solution"]["yaw_error_deg"]),
        "blocked": str(state["solution"]["blocked_reason"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/pickup_shots.json")
    args = parser.parse_args()
    args.out = args.out.resolve()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    os.environ["FRC_FIELD"] = "official"
    sys.argv = sys.argv[:1]
    from isaacsim import SimulationApp
    from validate_robot_drive_intake import ValidationRig

    app = SimulationApp({"headless": True, "multi_gpu": False})
    try:
        rig = ValidationRig(ROWS * len(LANES))
        trials = []
        for start in STARTS:
            result = run(rig, *start)
            trials.append(result)
            keys = ("offered", "inventory_trigger", "shots", "scores", "held", "below_floor")
            summary = {key: sum(row[key] for row in trials) for key in keys}
            summary.update(
                physics_contract=rig.stats["physics_contract"],
                field=bool(rig.stats["first_welded_field"]),
            )
            args.out.write_text(
                json.dumps({"summary": summary, "trials": trials}, indent=2, allow_nan=False),
                encoding="utf-8",
            )
            print(
                "PICKUP",
                start,
                {k: result[k] for k in (*keys, "trigger_range_m", "trigger_yaw_error_deg")},
                flush=True,
            )
        print("PICKUP_SUMMARY", summary, flush=True)
        rig.sim.stop()
    finally:
        app.close()


if __name__ == "__main__":
    main()
