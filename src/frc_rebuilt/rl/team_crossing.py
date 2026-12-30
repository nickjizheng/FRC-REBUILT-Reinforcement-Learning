"""Short, local right-of-way corrections at the neutral mouths of the BUMPs.

No navigation goals, pose resets, FUEL coordinates, load decisions, or changes
to the feeder. The only inputs are the team's measured motion and drive intent.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from .team_recovery import LANE


@dataclass
class Yield:
    peer: int
    phase: str
    side: int
    start: int
    reason: str


def _side(i, j, xy, vel):
    """Choose a free side on the neutral carpet. Check the third chassis too."""
    x, y = xy[i]
    px, py = xy[j]
    # The outbound vehicle can steer once on flat carpet. Conservatively
    # project only the next 0.4 s of that lateral motion.
    middle = px + np.clip(vel[j,0]*.4, -.36, .36)
    best = None
    for sign in (-1, 1):
        goal = middle + 1.50*sign
        if abs(goal) > 3.28:
            continue
        distance = max(0., sign*(goal-x))
        lo, hi = sorted((x, x+sign*distance))
        # No sidestep through a third robot or directly into its near future.
        blocked = False
        for k, (kx,ky) in enumerate(xy):
            if k in (i,j):
                continue
            for horizon in (0., .5):
                ax,ay = kx+horizon*vel[k,0], ky+horizon*vel[k,1]
                if math.hypot(ax-np.clip(ax,lo,hi),ay-y) < 1.20:
                    blocked = True
        if blocked:
            continue
        cost = distance + .25*abs(vel[i,0]-sign)
        if best is None or cost < best[0]:
            best = (cost, sign)
    return 0 if best is None else best[1]


class Crossing:
    """A committed crossing wins. Never brake a same-direction convoy."""

    def __init__(self, n):
        self.active = [None]*n
        self.next = [0]*n
        self.ticks = self.starts = self.timeouts = 0

    def _conflict(self, i, j, drivers, traffic, cmd):
        x,y = traffic.xy[i]
        px,py = traffic.xy[j]
        vy = traffic.velocity[i,1]
        dy = traffic.velocity[j,1]
        current = traffic.current[i,j]
        # Exactly one participant is a returner. Both must be approaching
        # the same mouth. Do not direct any lateral move on a BUMP itself.
        if current > 4.7 or abs(x-px) > 2.05 or abs(y-py) < .16:
            return None
        if drivers[i].phase == "return":
            if (drivers[j].phase not in ("exit","collect") or not -2.05 < y < 1.85
                    or not -4.5 < py < -.55 or py >= y or abs(abs(px)-LANE) > .62
                    or dy < .27 or min(vy,cmd[i,1]) >= -.12):
                return None
            return "committed_exit"
        if drivers[i].phase == "collect":
            # A collector drifting backwards can close the entrance *before*
            # the loaded teammate arrives. Clear the mouth on the flat side.
            if (drivers[j].phase != "return" or not -2.35 < y < -1.05 or py <= y
                    or abs(abs(x)-LANE) > 1.04 or dy > -.35 or vy > .35
                    or abs(px) > 2.70):
                return None
            return "blocked_approach"
        return None

    def apply(self, slots, drivers, traffic, cmd, tick, overridden):
        changed = np.zeros(len(slots), bool)
        xy,vel = traffic.xy, traffic.velocity
        for i, d in enumerate(drivers):
            state = self.active[i]
            c = slots[i].controller
            x,y = xy[i]
            if (overridden[i] or slots[i].dumping or c._feed or max(cmd[i,5:]) > .25
                    or d.phase not in ("return","collect") or not -2.46 < y < 2.10
                    or tick < self.next[i]):
                self.active[i] = None
                continue
            if state is not None:
                j = state.peer
                px,py = xy[j]
                expired = tick-state.start >= 15
                role_ok = (drivers[j].phase in ("exit","collect") if d.phase == "return"
                           else drivers[j].phase == "return")
                passed = py >= y+.18 if d.phase == "return" else py <= y-.18
                separated = abs(x-px) > 1.53 and traffic.predicted[i,j] > 1.32
                if expired or passed or separated or not role_ok or d.phase != state.phase:
                    self.timeouts += int(expired)
                    self.active[i] = None
                    self.next[i] = tick+(12 if expired else 3)
                    continue
            else:
                for j in np.argsort(traffic.predicted[i]):
                    if traffic.predicted[i,j] >= 1.33:
                        break
                    j = int(j)
                    if self.active[j] is not None and self.active[j].peer == i:
                        continue
                    reason = self._conflict(i,j,drivers,traffic,cmd)
                    if reason is None:
                        continue
                    side = _side(i,j,xy,vel)
                    if not side:
                        continue
                    state = self.active[i] = Yield(j,d.phase,side,tick,reason)
                    self.starts += 1
                    d.events.append(dict(t=tick,kind="yield_crossing",peer=j,side=side,
                                         reason=reason,gap=round(float(traffic.current[i,j]),3)))
                    break
            if state is None:
                continue
            j = state.peer
            sign = state.side
            gap = sign*(x-xy[j,0]-np.clip(.4*vel[j,0],-.36,.36))
            # Keep turning, intake and flywheel decisions. Limit lateral speed
            # near a wall. Back out toward flat carpet if almost on the lip.
            lateral = np.clip(1.2*(1.52-gap)-.32*sign*vel[i,0], 0., .85)
            if sign*x > 2.82:
                lateral = min(lateral,max(0.,1.5*(3.22-sign*x)-.38*sign*vel[i,0]))
            cmd[i,0] = sign*lateral if y > -2.12 else 0.
            cmd[i,1] = (.64 if y <= -2.12 else
                        (.32 if state.reason == "blocked_approach" else
                         max(-.28,min(.23,-.24*vel[i,1]))))
            changed[i] = True
            self.ticks += 1
        return changed

    def report(self):
        return dict(yield_robot_s=self.ticks/10, yield_events=self.starts,
                    yield_timeouts=self.timeouts)
