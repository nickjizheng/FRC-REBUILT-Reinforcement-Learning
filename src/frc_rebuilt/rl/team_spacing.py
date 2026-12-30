"""Brief velocity corrections for imminent team conflicts, after recovery."""
from dataclasses import dataclass
import math

import numpy as np


@dataclass
class _Encounter:
    start: int
    last: int
    yielding: int
    sign: int = 0


def _closest(delta, relative, horizon):
    t = min(horizon, max(0., -float(delta @ relative) / max(.001, float(relative @ relative))))
    return math.hypot(*(delta + relative*t))


def _open(start, end):
    """A short segment entirely on flat carpet, clear of walls and tower."""
    x, y = start
    u, v = end
    if max(abs(x), abs(u)) > 3.26:
        return False
    if max(abs(y), abs(v)) < 2.05:
        return True
    if not (-7.32 < min(y, v) and max(y, v) < -5.22):
        return False
    return min(y, v) > -6.34 or max(x, u) < -.95 or min(x, u) > 1.53


def _clear(i, j, heading, xy, vel, forecast):
    # Include a little coasting before the wheels respond. The entire
    # lateral stroke must clear the third robot, including its approach.
    move = 1.3*heading + .15*vel[i]
    if not _open(xy[i], xy[i]+move):
        return False
    for k in range(len(xy)):
        if k not in (i, j) and _closest(xy[k]-xy[i], .65*forecast[k]-move, 1.) < 1.28:
            return False
    return True


class Spacing:
    """Per-match, 10 Hz. Only modified translations lose steering credit."""

    def __init__(self, n, *, clear_home=False):
        self.home = None
        if clear_home:
            from .team_home_clearance import HomeClearance
            self.home = HomeClearance(n)
        self.pairs = [(i, j) for i in range(n) for j in range(i+1, n)]
        self.live = {}
        self.retry = {}
        self.events = self.timeouts = self.ticks = self.lateral = 0

    def apply(self, slots, drivers, traffic, cmd, tick, overridden):
        xy, vel = traffic.xy, traffic.velocity
        extra = np.zeros(len(slots), bool)
        # Physical response lags the joystick. Use both to see a pending
        # merge at rest and avoid treating a braking car as full speed.
        drive = cmd[:, :2].copy()
        forecast = .55*vel + (.45*2.25)*drive
        mobile = [not overridden[i] and not s.dumping and not s.controller._feed
                  and drivers[i].phase in ("exit", "collect", "return", "home")
                  and max(cmd[i, 5:]) <= .25 for i, s in enumerate(slots)]
        conflicts = []
        for i, j in self.pairs:
            if tick < self.retry.get((i, j), 0) or not (mobile[i] or mobile[j]):
                continue
            gap = xy[j]-xy[i]
            distance = math.hypot(*gap)
            if not .01 < distance < 3.6:
                continue
            normal = gap/distance
            relative = forecast[j]-forecast[i]
            closing = -float(normal @ relative)
            if closing < .18 or _closest(gap, relative, .85) >= 1.16:
                continue
            # A diverging request is already clearing the contact.
            if float(normal @ (drive[i]-drive[j])) < -.05:
                continue
            conflicts.append(((distance-1.15)/closing, i, j, distance, normal))

        for _, i, j, distance, normal in sorted(conflicts):
            pair = i, j
            into = {i: float(drive[i] @ normal), j: -float(drive[j] @ normal)}
            eligible = [k for k in pair if mobile[k] and not extra[k] and into[k] > .08]
            if not eligible:
                continue
            returning = all(drivers[k].phase == "return" for k in pair)
            state = self.live.get(pair)
            if state is None or not 0 < tick-state.last <= 3:
                # Give priority to the returner already furthest toward home.
                if returning:
                    yielding = max(eligible, key=lambda k: xy[k, 1])
                else:
                    yielding = max(eligible, key=lambda k: (drivers[k].phase != "return", into[k]))
                state = self.live[pair] = _Encounter(tick, tick, yielding)
                self.events += 1
            # A brake cannot free two stationary chassis in the same lane.
            # Give recovery control back quickly instead of maintaining a lock.
            pinned = (distance < 1.25 and tick-state.start >= 4
                      and all(math.hypot(*vel[k]) < .15 for k in pair)
                      and not any(_open(xy[k], xy[k]) for k in eligible))
            if pinned or tick-state.start >= 12:
                self.timeouts += 1
                self.retry[pair] = tick+(10 if pinned else 4)
                del self.live[pair]
                continue
            state.last = tick
            if state.yielding not in eligible:
                state.yielding = eligible[0]

            opposed = (not returning and min(into.values()) > .10 and
                       drive[i] @ drive[j] < -.55*math.hypot(*drive[i])*math.hypot(*drive[j]))
            # A merge requires a speed reduction by the follower only.
            # In a head-on encounter both robots may move to their own right.
            for k in (eligible if opposed else [state.yielding]):
                peer = j if k == i else i
                out = normal if k == i else -normal
                blocked = math.hypot(*forecast[peer]) < .24 and math.hypot(*drive[peer]) < .18
                # Match the leading robot's observed speed, leaving a buffer
                # for its braking. Scale both axes together inside structures.
                speed = max(0., float(vel[peer] @ out)) + .55*max(0., distance-1.25)
                gain = min(.75, speed/(2.25*into[k]))
                corrected = drive[k]*gain
                if opposed or blocked:
                    right = np.array([out[1], -out[0]])
                    # Respect an existing passing side before defaulting to
                    # each robot's right. Do not flip sides frame to frame.
                    lateral = float((forecast[k]-forecast[peer]) @ right)
                    signs = (-1, 1) if lateral < -.10 else (1, -1)
                    for sign in ((state.sign,) if state.sign else signs):
                        heading = .55*sign*right
                        if _clear(k, peer, heading, xy, vel, forecast):
                            corrected = heading
                            state.sign = sign
                            self.lateral += 1
                            break
                cmd[k, :2] = corrected
                extra[k] = True
                self.ticks += 1
        if self.home is not None:
            extra |= self.home.apply(slots,drivers,traffic,cmd,tick,overridden|extra)
        return extra

    def report(self):
        stats = dict(spacing_robot_s=self.ticks/10, spacing_events=self.events,
                     spacing_lateral_s=self.lateral/10, spacing_timeouts=self.timeouts)
        if self.home is not None:
            stats.update(self.home.report())
        return stats
