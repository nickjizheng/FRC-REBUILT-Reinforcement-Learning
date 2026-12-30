"""Protect the extended front board and unload a pinched pickup in TELEOP."""
from __future__ import annotations

import math
import os

import numpy as np

from frc_rebuilt.competition_robot import (
    BLUE_TRENCH_CLEAR_X_MIN_M, DRIVER_DECEL_LIMIT_MPS2, STORAGE_EXTENDED_POSITION,
)


def board_strike(p):
    """Sweep the whole front rail against the far upright, including both ends.

    Use the same fixed post footprint as auto_plan.field_gap. The front board
    and side posts span x=.492–.519, |y|<=.362 in the deployed chassis. Pad by
    about 20 mm for contact offsets and sample the moving box every 50 ms.
    """
    x, y = float(p[0])*8, float(p[1])*8
    if not (1.35 < y < 3.048 and 1.0 < abs(x) < 3.9 and p[2] > .20):
        return False
    vx, vy, omega = float(p[4])*4, float(p[5])*4, float(p[6])*6
    speed = math.hypot(vx, vy)
    if vy < .30 or vx*p[3]+vy*p[2] < .90 or abs(omega) > 1.:
        return False
    heading = math.atan2(p[2], p[3])
    # Convert the braking distance plus ~1.5 control ticks of latency into
    # time at the measured speed. Include an extra sample on fast approaches.
    horizon = min(.55, .16 + speed/(2*DRIVER_DECEL_LIMIT_MPS2))
    cx = math.copysign(2.585, x)
    width = BLUE_TRENCH_CLEAR_X_MIN_M-2.585
    for j in range(1, math.ceil(horizon/.05)+1):
        dt = j*.05
        a = heading + omega*dt
        c, s = math.cos(a), math.sin(a)
        dx = cx - (x + vx*dt + .506*c)
        dy = 3.6449 - (y + vy*dt + .506*s)
        # Separating axes of the post and the rotated board.
        if (abs(dx) <= width + .034*abs(c) + .382*abs(s)
                and abs(dy) <= .5969 + .034*abs(s) + .382*abs(c)
                and abs(dx*c + dy*s) <= .034 + width*abs(c) + .5969*abs(s)
                and abs(dy*c - dx*s) <= .382 + width*abs(s) + .5969*abs(c)):
            return True
    return False


class _FoldRelief:
    """Use encoder feedback when the commanded stroke finishes but the arm stays up."""

    def __init__(self):
        self.last = self.pulse = -100
        self.load = self.dry = self.tries = self.pulses = self.reopened = 0

    def step(self, c, driver, p, joints, slide, tick):
        from .match_contacts import folding_required

        angle = math.degrees(float(joints[c._mechanism_indices["intake_fold"]]))
        count = len(c.magazine)
        if angle > -8.:
            if self.tries:
                self.reopened += 1
                driver.events.append(dict(t=tick, kind="fold_reopened", attempts=self.tries))
            self.tries = 0
        # The normal feeder, scoring and roof interlocks still own the arm.
        # Wait for a continuous dry interval after any change of load or phase.
        if (not math.isfinite(angle) or angle > -28. or slide < -.025 or not c.intake_on
                or folding_required(*(p[:2]*8), *(p[4:6]*4))):
            self.last = -100
            return
        if self.last != tick-1 or self.load != count:
            self.dry = 0
        self.last, self.load = tick, count
        self.dry += 1
        if self.dry < 16 or not c.intake_running or c._clear_pickup or c.slide_relief:
            return
        # Use the existing low-speed roller reverse only. Never force the fold
        # through the high FUEL that is keeping the clearance interlock closed.
        if tick-self.pulse >= 12 and self.tries < 3:
            self.pulse = tick
            self.tries += 1
            self.pulses += 1
            driver.events.append(dict(t=tick, kind="fold_relief", degree=round(angle,1),
                                      load=count, attempt=self.tries))
        if 0 <= tick-self.pulse < 2:
            c.slide_relief = True


class SlideGuard:
    """10 Hz measured-position interlock. Never edits poses, cargo or phase."""

    def __init__(self, n):
        self.last = [-100]*n
        self.brake_at = [-100]*n
        self.brake_until = [-100]*n
        self.closed = [0]*n
        self.attempts = [0]*n
        self.pulse_at = [-100]*n
        self.brakes = self.pulses = self.reopened = self.compressed = 0
        self.fold = [_FoldRelief() for _ in range(n)] if os.getenv("FRC_FOLD_RELIEF") == "1" else None

    def report(self):
        result = dict(brakes=self.brakes, pulses=self.pulses, reopened=self.reopened,
                      retracted_robot_s=self.compressed/10)
        if self.fold:
            result.update(fold_pulses=sum(f.pulses for f in self.fold),
                          fold_reopened=sum(f.reopened for f in self.fold))
        return result

    def apply(self, slots, drivers, pose, commands, tick, overridden):
        mask = np.zeros(len(slots), bool)
        for i, (slot, d, p, cmd) in enumerate(zip(slots, drivers, pose, commands, strict=True)):
            c = slot.controller
            c.slide_relief = False
            uninterrupted = self.last[i] == tick-1
            if (d.phase != "collect" or overridden[i] or slot.dumping or c._feed
                    or cmd[3] <= .25 or cmd[4] <= .25 or max(cmd[5:]) > .25
                    or c.state_machine.wants_fire or c.state_machine.emergency_stop
                    or not c.intake_deployed or c.storage_target != STORAGE_EXTENDED_POSITION):
                self.closed[i] = 0
                self.brake_until[i] = -100
                continue
            if not uninterrupted:
                self.closed[i] = 0
                self.brake_until[i] = -100
            self.last[i] = tick
            # Use the physical encoder. Commanded extension can stay at 100%
            # for a whole match even when the carriage is on its back stop.
            joints = c.articulation.get_joint_positions()
            slide = float(joints[c._mechanism_indices["horizontal_retract"]])
            if slide >= -.025 and self.attempts[i]:
                self.reopened += 1
                d.events.append(dict(t=tick, kind="slide_reopened", attempts=self.attempts[i]))
                self.attempts[i] = 0
            self.closed[i] = self.closed[i]+1 if slide <= -.10 else 0
            self.compressed += int(self.closed[i] > 0)
            # Let brief compliance settle. At most three 200 ms pulses,
            # separated by 800 ms of normal pickup, until the slide reopens.
            age = self.closed[i]-8
            if (age >= 0 and age % 10 == 0 and self.attempts[i] < 3
                    and c.intake_transit and c.intake_running):
                self.attempts[i] += 1
                self.pulse_at[i] = tick
                self.pulses += 1
                d.events.append(dict(t=tick, kind="slide_relief", x_m=slide, attempt=self.attempts[i]))
            if (age >= 0 and 0 <= tick-self.pulse_at[i] < 2
                    and c.intake_transit and c.intake_running):
                c.slide_relief = True

            if self.fold and "intake_fold" in c._mechanism_indices:
                self.fold[i].step(c, d, p, joints, slide, tick)

            # Only brake if the pending command is also driving the board
            # forward. The old rotating-corner guard owns sharper turns.
            if (cmd[1] < .18 or p[5] < 0 or cmd[0]*p[3]+cmd[1]*p[2] < .35
                    or abs(cmd[2]) > .25):
                self.brake_until[i] = -100
                continue
            if tick-self.brake_at[i] >= 10 and board_strike(p):
                self.brake_at[i] = tick
                self.brake_until[i] = tick+3
                self.brakes += 1
                d.events.append(dict(t=tick, kind="slide_brake", xy=(float(p[0])*8, float(p[1])*8)))
            if tick < self.brake_until[i]:
                # Suppress the drive sample before PPO, keep the extension
                # request and ordinary mechanical and shot interlocks.
                cmd[:3] = 0.
                mask[i] = True
        return mask
