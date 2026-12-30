"""Exercise the spinning drum and the independently gated feeder with a live load."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

if __package__:
    from .validate_shooter import (
        CONTROL_HZ,
        SUBSTEPS,
        Trial,
        ValidationRig,
        stage_trial,
    )
else:
    from validate_shooter import CONTROL_HZ, SUBSTEPS, Trial, ValidationRig, stage_trial


def measure(rig):
    c = rig.controller
    stage_trial(rig, Trial(3.0, 24, balls=28))
    samples = []
    before = CONTROL_HZ * 4
    stop = before + 10
    restart = stop + 3 * CONTROL_HZ
    end = restart + 10
    for tick in range(end + CONTROL_HZ):
        t = tick / CONTROL_HZ
        request = before <= tick < stop or restart <= tick < end
        c.step_mechanisms(1 / CONTROL_HZ)
        c.step_intake(rig.fuel, set())
        if request:
            c.state_machine.press_hold()
        else:
            c.state_machine.release_hold()
        state = c.update(rig.fuel, t, "blue", allow_drive=True)
        speed = c.measured_flywheel_rps()
        target = state["flywheel_command_rps"]
        ids = state["fired_indices"]
        if target <= 0 or (tick > CONTROL_HZ and not speed > 0):
            raise RuntimeError(f"Flywheel stopped at {t}")
        if state["feeding"] and (not request or not state["aim_locked"]):
            raise RuntimeError(f"Unauthorized feed at {t}")
        if ids and tick < before:
            raise RuntimeError(f"Uncommanded shots during standby {ids}")
        samples.append(
            {
                "s": round(t, 4),
                "request": request,
                "feed": state["feeding"],
                "drum_rps": round(speed, 4),
                "command_rps": round(target, 4),
                "load": len(c.magazine),
                "exits": ids,
            }
        )
        for _ in range(SUBSTEPS):
            rig.sim.step(render=False)

    def first_feed(lo, hi):
        return next(i for i in range(lo, hi) if samples[i]["feed"])

    before_load = samples[before]["load"]
    if before_load != 28:
        raise RuntimeError(f"Lost FUEL in standby. {before_load} remain")
    events = [
        round((i - off) / CONTROL_HZ, 4)
        for off, limit in [(stop, restart), (end, len(samples))]
        for i in range(off + 1, limit)
        for _ in samples[i]["exits"]
    ]
    summary = {
        "physics": rig.stats["physics_contract"],
        "idle_s": before / CONTROL_HZ,
        "idle_load": before_load,
        "idle_exits": 0,
        "at_trigger_rpm": [
            round(samples[t]["drum_rps"] * 60) for t in (before, restart)
        ],
        "at_trigger_target_rpm": [
            round(samples[t]["command_rps"] * 60) for t in (before, restart)
        ],
        "feed_latency_s": [
            round((first_feed(a, b) - a) / CONTROL_HZ, 4)
            for a, b in ((before, stop), (restart, end))
        ],
        "post_release_exits_s": events,
        "total_exits": sum(len(s["exits"]) for s in samples),
    }
    return {"summary": summary, "samples": samples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/flywheel.json"))
    args = parser.parse_args()
    sys.argv = sys.argv[:1]
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    os.environ.setdefault("FRC_FIELD", "official")
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "multi_gpu": False})
    try:
        rig = ValidationRig(28)
        result = measure(rig)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(result, indent=2, allow_nan=False), encoding="utf8"
        )
        print("FLYWHEEL_OK", json.dumps(result["summary"]), flush=True)
        rig.sim.stop()
    finally:
        app.close()


if __name__ == "__main__":
    main()
