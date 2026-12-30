#!/usr/bin/env python3
"""Compact, traverse the blue trench and reopen with physical preloads."""
from __future__ import annotations

import math
import os
import sys

import numpy as np

if __package__:
    from .validate_robot_drive_intake import CONTROL_HZ, ValidationRig, parked_row
else:
    from validate_robot_drive_intake import CONTROL_HZ, ValidationRig, parked_row

from frc_rebuilt.competition_robot import (
    CAD_HORIZONTAL_RETRACT_M, CAD_INTAKE_PIVOT, CAD_SHOOTER_LOWER_M,
    CAD_VERTICAL_LOWER_M, CAMERA_RIG, FRC_PRELOAD_COUNT, INTAKE_STOW_ANGLE_DEG,
    STORAGE_LOWERED_POSITION,
)
from frc_rebuilt.official_field import HUB_CENTER_Y_M
from frc_rebuilt.rollers import DRUM_Z, ROLLERS
from frc_rebuilt.rules import TRENCH_CLEAR_HEIGHT_M


def roller_top(joints):
    """Upper edge of the moving intake and hood, from measured joint angles."""
    a, h = joints["intake_fold"], joints["hood_pitch"]
    px, _, pz = CAD_INTAKE_PIVOT
    heights = []
    for r in ROLLERS:
        z = r.z
        if r.group in ("intake", "transfer"):
            z = pz - (r.x - px) * math.sin(a) + (r.z - pz) * math.cos(a)
        elif r.group == "launch" and r.name != "launch_rear":
            z = DRUM_Z - r.x * math.sin(h) + r.z * math.cos(h)
        heights.append(float(z + r.radius))
    return max(heights)


def compact_envelope_top(joints):
    """Tallest physical part in the chassis frame, including folded rollers."""
    camera_top = max(float(spec["compact_top_m"]) for spec in CAMERA_RIG.values())
    return max(.540, .737 + joints["vertical_lower"], roller_top(joints), camera_top)


def main() -> None:
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    sys.argv = [sys.argv[0]]
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True})
    try:
        rig = ValidationRig(FRC_PRELOAD_COUNT)
        c = rig.controller
        # Park outside the complete structure before deployment. The next
        # chassis translation comes solely from the wheels, including exit.
        rig.reset(-3.36, -4.95, 0., parked_row(FRC_PRELOAD_COUNT), preload=True)
        c.set_storage_extended(False)
        for _ in range(6 * CONTROL_HZ):
            rig.tick()
            if c.mechanism_phase == "COMPACT":
                break
        for _ in range(CONTROL_HZ):
            rig.tick()

        def measured():
            return dict(zip(rig.robot.dof_names, map(float, rig.robot.get_joint_positions()), strict=True))

        targets = {
            "intake_fold": math.radians(INTAKE_STOW_ANGLE_DEG),
            "horizontal_retract": -CAD_HORIZONTAL_RETRACT_M,
            "vertical_lower": -CAD_VERTICAL_LOWER_M,
            "shooter_lower": -CAD_SHOOTER_LOWER_M,
        }
        state = measured()
        joints = {name: state[name] for name in (*targets, "hood_pitch")}
        compact = bool(
            c.mechanism_phase == "COMPACT"
            and abs(c.storage_position - STORAGE_LOWERED_POSITION) < 1e-5
            and not c.intake_deployed
            and all(abs(joints[k] - target) < .025 for k, target in targets.items())
        )
        result = {
            "compact": compact, "compact_phase": c.mechanism_phase,
            "compact_position": c.storage_position, "storage_top_m": c.storage_top,
            "compact_top_m": compact_envelope_top(joints),
            "compact_joint_positions": joints,
            "compact_preload_local_xyz": rig.local_balls().round(4).tolist(),
            "trench_clear_height_m": TRENCH_CLEAR_HEIGHT_M,
        }

        # The blue arm spans Y = center +/- 3 in. Track the full period
        # during which the robot's side could be beneath it. A field-wide
        # mesh AABB cannot measure clearance to this individual arm.
        entered = crossed = False
        max_z = max_tilt = 0.
        max_top = None
        end, _ = c.chassis_pose()
        if compact:
            for _ in range(15 * CONTROL_HZ):
                end, q = rig.tick(strafe=.65)
                tilt = math.acos(float(np.clip(1 - 2 * (q[1] ** 2 + q[2] ** 2), -1., 1.)))
                max_tilt = max(max_tilt, tilt)
                max_z = max(max_z, float(end[2]))
                delta = float(end[1]) + HUB_CENTER_Y_M
                if abs(delta) <= .55:
                    live = measured()
                    # Conservative estimate including the fixed front panel,
                    # moving upper panel, roller crowns, housing and tilt.
                    local_top = compact_envelope_top(live)
                    top = float(end[2]) + local_top + .70 * math.sin(tilt)
                    max_top = max(top, max_top or 0.)
                    if abs(delta) <= .0762 and -3.90 < float(end[0]) < -3.20:
                        entered = True
                if delta > 1.20:
                    crossed = True
                    break

        # Do not unfold under the roof if the drive stalled.
        if crossed:
            for _ in range(CONTROL_HZ):
                rig.tick()
            c.set_storage_extended(True)
            c.intake_on = False
            for _ in range(3 * CONTROL_HZ):
                rig.tick()

        retained = len(set(range(FRC_PRELOAD_COUNT)) & c.captured_indices)
        clearance = TRENCH_CLEAR_HEIGHT_M - max_top if max_top is not None else None
        result.update(
            entered_trench=entered, dynamic_drive_completed=crossed,
            reopened=c.mechanism_phase == "DEPLOYED", end_position=end.tolist(),
            max_robot_origin_z_m=max_z, max_tilt_deg=math.degrees(max_tilt),
            estimated_minimum_clearance_m=clearance, retained_preloads=retained,
        )
        result["passed"] = bool(
            compact and entered and crossed and result["reopened"]
            and clearance is not None and clearance > 0
            and max_tilt < math.radians(5) and max_z < .02
            and retained == FRC_PRELOAD_COUNT
        )
        rig.finish("trench", result)
    finally:
        app.close()


if __name__ == "__main__":
    main()
