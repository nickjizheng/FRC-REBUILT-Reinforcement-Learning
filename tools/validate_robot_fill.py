#!/usr/bin/env python3
"""Measure pickup and retention from a stationary carpet grid in PhysX."""
from __future__ import annotations

import os
import sys

if __package__:
    from .validate_robot_drive_intake import CONTROL_HZ, ValidationRig
else:
    from validate_robot_drive_intake import CONTROL_HZ, ValidationRig


def fill_layout():
    # The number offered defines the trial, never a hopper limit. Start well
    # clear of the front roller with four stagger-free lanes on neutral carpet.
    return [(-.85 + .19 * row, y) for row in range(10) for y in (-.255, -.085, .085, .255)]


def main() -> None:
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    sys.argv = [sys.argv[0]]
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "multi_gpu": False})
    try:
        xy = fill_layout()
        rig = ValidationRig(len(xy))
        rig.reset(-1.80, 0., 0., xy)
        c = rig.controller
        c.intake_on = True
        seen = set()
        peak = 0
        traversed = False
        for _ in range(12 * CONTROL_HZ):
            p, _ = rig.tick(forward=.20)
            seen.update(c.captured_indices)
            peak = max(peak, len(c.captured_indices))
            if p[0] >= xy[-1][0] - .25:
                traversed = True
                break
        for _ in range(CONTROL_HZ):
            rig.tick()
            seen.update(c.captured_indices)
            peak = max(peak, len(c.captured_indices))

        # Brake the rollers and reverse lateral drive to stress the storage.
        # Occupancy is a sensor snapshot. Keep a separate history so a ball
        # that leaves the robot cannot silently disappear from the audit.
        c.intake_on = False
        loaded = set(c.captured_indices)
        escapes = {}
        for tick in range(4 * CONTROL_HZ):
            rig.tick(strafe=.35 if (tick // CONTROL_HZ) % 2 == 0 else -.35)
            local = rig.local_balls()
            for i in loaded - c.captured_indices:
                escapes.setdefault(str(i), {
                    "time_s": tick / CONTROL_HZ, "local_xyz_m": local[i].tolist()
                })
        retained = loaded & c.captured_indices
        rig.finish("fill", {
            "offered": len(xy), "traversed_rows": traversed,
            "unique_collected": len(seen), "peak_occupancy": peak,
            "loaded_before_motion": len(loaded), "retained": len(retained),
            "missed_indices": sorted(set(range(len(xy))) - seen),
            "lost_during_fill": sorted(seen - loaded), "first_escape": escapes,
            "passed": bool(traversed and loaded and not escapes and retained == loaded),
        })
    finally:
        app.close()


if __name__ == "__main__":
    main()
