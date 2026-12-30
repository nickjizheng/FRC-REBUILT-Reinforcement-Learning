"""Stall-triggered recovery options for the camera collector and bump navigator."""
from __future__ import annotations

import math

import numpy as np

from .stall_monitor import StallMonitor

# Fused map +X points up, +Y left. Ignore own hopper and distant features.
_AXIS = (79.5 - np.arange(160)) * .05
_F, _L = _AXIS[:, None], _AXIS[None, :]
_NEAR = (np.hypot(_F, _L) <= 2.25) & ((abs(_F) > .58) | (abs(_L) > .46))
_SECTORS = [_NEAR & front & left for front in (_F > 0, _F < 0) for left in (_L > 0, _L < 0)]


def vector(s, drive, surround, trip, tick, count, previous):
    """Camera support in four quadrants plus pose, load and nominal command."""
    red, green, blue, z, visible = surround
    yellow = (red > .28) & (green > .24) & (red > blue + .14) & (green > blue + .12)
    fuel = (visible > 0) & yellow & (z >= .03) & (z <= .19)
    high = (visible > 0) & ~yellow & (z >= .24)
    support = [min(1., np.count_nonzero(mask & region) / 100.)
               for mask in (fuel, high) for region in _SECTORS]
    lane = (trip.lane - s[0]*8) / 4 if trip is not None else 0.
    time_left = (trip.start + 13 if trip is not None else 20) - tick/10
    return np.asarray([float(trip is not None), *s[:7], s[8]/8, *drive[:3],
                       lane, time_left/20, min(count/4, 1.), previous/4,
                       *support], dtype=np.float32)


def maneuver(choice, age, returning, state, base):
    """Keep driving, or choose a short or wide retry on either side.

    Only drive axes are affected. The old controller stays in charge of the
    intake and storage. Yaw is measured from +X, translations are field based.
    """
    if choice == 0 or age >= (10 if choice > 2 else 7):
        return base
    sign = 1 if choice in (1, 3) else -1
    wide = choice > 2
    cmd = base.copy()
    backing = age < (5 if wide else 4)
    if returning:
        # Clear the lip, then centre on the lane and approach it afresh.
        # Avoid backing further into midfield if already knocked off the ramp.
        cmd[0] = np.clip(.6*base[0] + sign*(.28 if wide else .14), -.48, .48)
        cmd[1] = (.46 if backing else .10) if state[1]*8 < -1.65 else .06
        cmd[2] = np.clip(base[2], -.36, .36)
    else:
        forward = -.44 if backing else .10
        lateral = sign * ((.20 if backing else .49) if wide else (.12 if backing else .30))
        sin, cos = state[2:4]
        cmd[:3] = (forward*cos - lateral*sin, forward*sin + lateral*cos,
                   -sign*(.07 if backing else .32))
    x, y = state[:2]*8
    # Do not drive out through a side wall or back under the low roof.
    if abs(x) >= 3.48 and cmd[0]*x > 0:
        cmd[0] = 0.
    if not returning and y < -1.95:
        cmd[1] = max(cmd[1], 0.)
    return cmd


class Recovery:
    """One field, one episode. Collect and return have separate GAE boundaries."""

    def __init__(self, decide):
        self.decide = decide
        self.monitor = StallMonitor()
        self.events = []
        self.rows = {"collect": [], "return": []}
        self.phase = self.pending = None
        self.cooldown = self.count = self.previous = 0
        self.interrupted = False

    def _close(self, tick, load, distance):
        if self.pending is None:
            return
        sample, event = self.pending
        dt = tick - event["tick"]
        if dt <= 0:
            raise ValueError("Invalid option duration")
        # A drop cancels equivalent pickup credit. Driving in circles earns nothing.
        if self.phase == "collect":
            gain = (load - event["held"]) / 8.
        else:
            gain = .25 * (event["distance"] - distance)
        reward = .995**dt * gain - .008 * dt
        event.update(ticks=dt, gain=float(gain), reward=float(reward))
        if sample is not None:
            self.rows[self.phase].append((sample, float(reward), dt))
        self.pending = None

    def step(self, phase, state, base, surround, tick, trip, load):
        xy = state[:2]*8
        distance = (math.hypot(trip.lane-xy[0], max(0., xy[1]+5.1))
                    if trip is not None else 0.)
        if phase != self.phase:
            self._close(tick, load, distance)
            self.phase = phase
            self.monitor.clear()
            self.count = self.cooldown = self.previous = 0
        if phase not in self.rows:
            return base
        returning = phase == "return"
        measured = int(round(float(state[8])*8))
        if self.pending and not returning and measured > self.pending[1]["onboard"]:
            self.interrupted = True
        if returning and xy[1] <= -4.28:
            self.interrupted = True
            self.monitor.clear()
            return base
        if tick >= self.cooldown:
            cause = self.monitor.push(phase, xy, measured,
                                      base[:2], trip.lane if returning else None)
            deadline = round(10*trip.start) + 130 if returning else 200
            if cause and deadline - tick >= 10:
                self._close(tick, load, distance)
                if self.decide is None:
                    action, sample = 0, None
                else:
                    action, sample = self.decide(vector(state, base, surround, trip, tick,
                                                        self.count, self.previous))
                event = dict(phase=phase, tick=int(tick), cause=cause, choice=int(action),
                             held=int(load), onboard=measured, distance=distance,
                             x=float(xy[0]), y=float(xy[1]))
                self.pending = sample, event
                self.events.append(event)
                self.count += 1
                self.previous = action
                self.cooldown = tick + 12
                self.monitor.clear()
                self.interrupted = False
        if self.pending is None or self.interrupted:
            return base
        event = self.pending[1]
        cmd = maneuver(event["choice"], tick-event["tick"], returning, state, base)
        if returning and cmd is not base:
            trip.committed = False
        return cmd

    def finish(self, result):
        """Only a real arrival or confirmed score earns the terminal bonuses."""
        if self.pending:
            raise RuntimeError("Recovery episode was not closed")
        for phase, rows in self.rows.items():
            if not rows:
                continue
            sample, reward, dt = rows[-1]
            if phase == "return":
                bonus = (1. if result["return_success"] else -1.) + result["scored_new"]/10
            else:
                bonus = (.4 if result.get("handoff", False) else -.65) + result["scored_new"]/50
            reward += .995**dt * bonus
            rows[-1] = sample, reward, dt
            next(e for e in reversed(self.events) if e["phase"] == phase)["reward"] = reward
