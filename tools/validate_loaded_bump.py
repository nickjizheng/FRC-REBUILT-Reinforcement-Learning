#!/usr/bin/env python3
"""Exercise the blue BUMP under a heavy load and changing approach angles."""
from __future__ import annotations

import math
import os
import sys
import time

if __package__:
    from .validate_robot_drive_intake import CONTROL_HZ, ValidationRig
else:
    from validate_robot_drive_intake import CONTROL_HZ, ValidationRig


def main() -> None:
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    sys.argv = [sys.argv[0]]
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "multi_gpu": False})
    try:
        # Feed the robot from the floor. Keep intake running throughout.
        xy = [(-1.52 + dx, .85 - .19 * row)
              for row in range(12) for dx in (-.255, -.085, .085, .255)]
        rig = ValidationRig(len(xy))
        rig.reset(-1.52, 1.85, -math.pi / 2, xy)
        controller = rig.controller
        controller.intake_on = True
        for _ in range(220):
            pos, _ = rig.tick(strafe=-.19)
            if pos[1] < -1.52:
                break
        for _ in range(CONTROL_HZ):
            rig.tick()
        loaded = len(controller.magazine)
        legs = []
        slowest = 0.
        for leg in range(8):
            sign = 1. if leg % 2 else -1.
            goal = -1.95 if sign == 1 else -5.18
            start = time.monotonic()
            max_z = 0.
            for k in range(150):
                t = time.monotonic()
                pos, _ = controller.chassis_pose()
                turn = .34 if leg % 2 and k < 21 else 0.
                forward = max(-.20, min(.20, (-1.52 - float(pos[0])) * .7))
                rig.tick(forward, sign * (.65 if leg < 2 else 1.), turn=turn)
                max_z = max(max_z, float(pos[2]))
                slowest = max(slowest, time.monotonic() - t)
                if sign * (pos[1] - goal) > 0:
                    break
            for _ in range(12):
                rig.tick()
            legs.append({
                "leg": leg, "xy": pos[:2].tolist(), "yaw": math.degrees(controller.chassis_yaw()),
                "retained": len(controller.magazine), "max_z_m": max_z,
                "time_s": time.monotonic() - start, "crossed": bool(sign * (pos[1] - goal) > 0),
            })
            print("BUMP crossing", legs[-1], flush=True)
        rig.finish("loaded_bump", {
            "start_load": loaded, "legs": legs, "max_control_time_s": slowest,
            "passed": loaded >= 30 and all(
                z["crossed"] and z["retained"] >= 30 and .06 < z["max_z_m"] < .65
                for z in legs
            ),
        })
    finally:
        app.close()


if __name__ == "__main__":
    main()
