"""Optional extra translation on clear TELEOP paths, after PPO has selected its action."""
from __future__ import annotations

import math
import os

from frc_rebuilt.competition_robot import (
    DRIVER_ACCEL_LIMIT_MPS2, DRIVER_DECEL_LIMIT_MPS2, DRIVER_SPEED_RATE,
    KEYBOARD_TRANSLATION_SCALE,
)
from frc_rebuilt.swerve import MAX_WHEEL_SPEED_MPS
from .team_recovery import _tilt_deg


_BASE = MAX_WHEEL_SPEED_MPS * DRIVER_SPEED_RATE
_DT = .1  # seconds to the next team decision


def _in_lane(phase, x, y):
    if phase == "collect":
        return abs(x) <= 3.20 and abs(y) <= 2.05
    if abs(x) > 3.20 or not -6.38 < y < 2.05:
        return False
    # Only the clear part of either BUMP lane crosses between HUB and post.
    # Keep the existing gain in the narrower trench and in the shooting bay.
    if phase == "return" and y < -5.10:
        return False
    return not -5.0 < y < -2.30 or 1.14 <= abs(x) <= 1.90


def _braking_room(phase, x, y, velocity, unit, requested, old):
    # Check both chassis odometry and the existing slew-limited drive state.
    # A collision can make these differ substantially.
    vx, vy = velocity
    ux, uy = unit
    along = vx*ux + vy*uy
    if (along < -.08 or abs(vx*uy-vy*ux) > .85
            or math.hypot(vx, vy) > old + .05):
        return False
    # One more 100 ms decision at the requested gain, then full braking.
    dx, dy = requested*ux-vx, requested*uy-vy
    gain = min(1., DRIVER_ACCEL_LIMIT_MPS2*_DT / max(.001, math.hypot(dx, dy)))
    nx, ny = vx+gain*dx, vy+gain*dy
    coast = _DT + math.hypot(nx, ny)/(2.*DRIVER_DECEL_LIMIT_MPS2)
    return _in_lane(phase, x+nx*coast, y+ny*coast)


def _clear(i, traffic, commands, phase, target, nominal):
    x, y = traffic.xy[i]
    vx, vy = traffic.velocity[i]
    # Continue measured motion during wheel slew. Then check the full request
    # against both moving and accelerating peers, including simultaneous boosts.
    for dt in (.25, .45, .70):
        u = x + .15*vx + (dt-.15)*target[0]
        v = y + .15*vy + (dt-.15)*target[1]
        if not _in_lane(phase, u, v):
            return False
        for j, (a,b) in enumerate(traffic.xy):
            if j == i:
                continue
            ax, ay = traffic.velocity[j]
            if math.hypot(u-a-dt*ax, v-b-dt*ay) < 1.65:
                return False
            cx, cy = commands[j,:2]
            scale = nominal/max(1., math.hypot(cx, cy))
            # Upper bound on displacement from a change of heading or speed.
            dx, dy = scale*cx-ax, scale*cy-ay
            t = min(dt, math.hypot(dx,dy)/DRIVER_ACCEL_LIMIT_MPS2)
            shift = (dt-.5*t)*t*DRIVER_ACCEL_LIMIT_MPS2/max(.001,math.hypot(dx,dy))
            if math.hypot(u-a-dt*ax-shift*dx, v-b-dt*ay-shift*dy) < 1.65:
                return False
    return True


class ClearSpeed:
    """Adjust only the gain written by team_tempo.Metrics.step on this tick."""

    def __init__(self, level):
        if type(level) is not int or level not in (1, 2):
            raise ValueError("ClearSpeed level must be 1 or 2")
        if (os.getenv("FRC_POLICY_FULL_SPEED") == "1" or
                any(os.getenv("FRC_POLICY_SPEED_"+key) for key in ("FILE","SCALE","RAMP"))):
            raise ValueError("ClearSpeed needs the per-robot keyboard translation scale")
        self.level = level
        self.nominal = 3.54 if level == 1 else 3.85
        self.ticks = {"collect": 0, "exit": 0, "return": 0}
        self.capped = self.veto = self.braking = 0
        self.total_extra = self.max_request = 0.

    def apply(self, slots, drivers, obs, cmd, tick, traffic, blocked):
        for i, (slot,d) in enumerate(zip(slots, drivers, strict=True)):
            c, a, phase = slot.controller, cmd[i], d.phase
            if (blocked[i] or phase not in self.ticks or d.retry or d.clearance_start is not None
                    or d.escape_until > tick or slot.dumping or c._feed or max(a[5:]) > .25):
                continue
            old = float(c.keyboard_translation_scale)
            mag = math.hypot(*a[:2])
            if mag <= .46 or not KEYBOARD_TRANSLATION_SCALE < old <= 1.:
                continue
            # The action decoder clips the axes independently. Enforce an
            # isotropic target even on full diagonal input, preserving yaw.
            old_speed = mag * _BASE * old
            if old_speed > self.nominal:
                c.keyboard_translation_scale = self.nominal / (mag*_BASE)
                self.capped += 1
                continue
            p = obs["proprio"][i]
            x,y = traffic.xy[i]
            ux,uy = float(a[0])/mag, float(a[1])/mag
            if (abs(a[2]) > .34 or abs(p[6])*6 > 1.10 or traffic.nearest[i] < 2.25
                    or traffic.closest[i] < 1.85 or not _in_lane(phase,x,y)):
                continue
            if phase == "collect":
                if (a[3] <= .25 or a[4] <= .25 or d.shift.target or d.shift.blocked
                        or ux*p[3]+uy*p[2] < .65):
                    continue
            elif (a[3] > .25 or (phase == "exit" and (uy < .65 or len(c.magazine)>2))
                  or (phase == "return" and (uy > -.65 or y <= -4.30))):
                continue
            if _tilt_deg(c) > 6.:
                continue
            # Retain the fade from Traffic.translation, including its hard veto.
            fade = (old-KEYBOARD_TRANSLATION_SCALE)/(1.-KEYBOARD_TRANSLATION_SCALE)
            requested = min(self.nominal, old_speed + mag*fade*(self.nominal-_BASE))
            if requested <= old_speed + .01:
                continue
            measured = traffic.velocity[i]
            slew = getattr(c, "_driver_field_velocity", measured)
            if not all(_braking_room(phase,x,y,v,(ux,uy),requested,old_speed) for v in (measured,slew)):
                self.braking += 1
                continue
            if not _clear(i,traffic,cmd,phase,(requested*ux,requested*uy),self.nominal):
                self.veto += 1
                continue
            c.keyboard_translation_scale = requested / (mag*_BASE)
            self.ticks[phase] += 1
            self.total_extra += requested - old_speed
            self.max_request = max(self.max_request, requested)

    def report(self):
        n = sum(self.ticks.values())
        return dict(level=self.level, nominal_mps=self.nominal, boost_robot_s=n/10,
                    mean_extra_request_mps=round(self.total_extra/max(1,n),3),
                    max_request_mps=round(self.max_request,3), cap_robot_s=self.capped/10,
                    braking_veto_robot_s=self.braking/10, projection_veto_robot_s=self.veto/10,
                    **{phase+"_robot_s": count/10 for phase,count in self.ticks.items()})
