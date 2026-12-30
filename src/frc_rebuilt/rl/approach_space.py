"""Reserve the neutral-side braking gap for one loaded home BUMP retry."""
from __future__ import annotations

import math

import numpy as np

from frc_rebuilt.competition_robot import DRIVER_DECEL_LIMIT_MPS2
from .team_ramp_queue import _no_gain
from .team_recovery import LANE, _tilt_deg
from .team_spacing import _closest, _open
from .team_timing import HZ


def _stage(i, driver, pose, xy, tick, retry):
    x, y = xy
    load = round(float(pose[8])*8)
    if (driver.phase != "return" or load <= 2 or abs(abs(x)-LANE) > .46
            or not -3.65 < y < -.95):
        return None
    attempt = retry.active[i] if retry is not None else None
    if attempt is not None:
        if (attempt.stage in ("retreat", "align", "cross") and attempt.trip == driver.starts
                and attempt.load == load and retry.last == tick-1
                and tick-attempt.start < 36):
            return attempt.stage
        return None
    # Brake before the retry begins. Waiting for its first command can
    # leave less than one control tick before the peer projection fails.
    if retry is not None and (i, driver.starts, False) in retry.used:
        return None
    if (-3.17 < y < -2.30 and abs(abs(x)-LANE) < .38 and abs(pose[3]) > .32
            and math.hypot(*pose[4:6])*4 < .32 and tick-driver.starts >= 15
            and _no_gain(driver, xy, tick) and all(r[4] == load for r in driver.path[-15:])):
        return "pinned"
    return None


def _inbound(delta, velocity, drive, stage, collecting, held):
    # ReturnUnstick tests a 1 s projection, including 1.025 m of possible
    # retreat. Look a few control ticks ahead of that test for drive lag.
    if drive[1] >= -.08 or delta @ drive >= 0 or math.hypot(*delta) < 1.75:
        return False
    # A collector may cut in from near the wall during a retry. Leave
    # ordinary pickup motion alone until a real approach is under way.
    if collecting:
        if stage == "pinned" or (not held and velocity[1] > -.30):
            return False
        if abs(delta[0]) > 1.30 and (delta[0]*drive[0] >= 0 or delta[0]*velocity[0] > .20):
            return False
    # The follower's measured speed drops when we brake it. Avoid pulsing
    # the throttle while its policy still requests this same approach.
    if held:
        return True
    forecast = .45*velocity + .55*2.5*drive
    reversing = stage in ("pinned", "retreat")
    if reversing:
        forecast[1] -= .41*2.5
    return _closest(delta, forecast, 1.25 if reversing else .90) < 1.75


def _can_stop(i, lead, xy, vel):
    # One tick of coasting plus a linear ramp to zero. Never order a
    # sidestep by the posts or brake across a third teammate's path.
    coast = vel[i]*(1/HZ + math.hypot(*vel[i])/(2*DRIVER_DECEL_LIMIT_MPS2))
    if not _open(xy[i], xy[i]+coast):
        return False
    for k in range(len(xy)):
        if k in (i, lead):
            continue
        delta = xy[k]-xy[i]
        if (_closest(delta, vel[k], .65) < 1.45
                or _closest(delta, .65*vel[k]-coast, 1.) < 1.45):
            return False
    return True


def _available(slot, command):
    state = getattr(slot.controller, "state_machine", None)
    return (not slot.dumping and not slot.controller._feed and max(command[5:]) <= .25
            and not getattr(state, "emergency_stop", False) and not getattr(state, "wants_fire", False))


class ApproachSpace:
    """Call before ReturnUnstick and RampQueue. Only followers lose drive credit."""

    def __init__(self, n):
        self.active = [None]*n
        self.used = set()
        self.last = None
        self.starts = self.ticks = self.timeouts = self.collectors = 0

    def report(self):
        return dict(starts=self.starts, collectors=self.collectors,
                    robot_s=self.ticks/HZ, timeouts=self.timeouts)

    def apply(self, slots, drivers, pose, cmd, tick, blocked, return_retry):
        mask = np.zeros(len(drivers), bool)
        consecutive = self.last == tick-1
        self.last = tick
        xy, vel = pose[:, :2]*8., pose[:, 4:6]*4.
        free = [not blocked[i] and _available(s, cmd[i]) for i, s in enumerate(slots)]
        leaders = {}
        for j, driver in enumerate(drivers):
            if free[j]:
                stage = _stage(j, driver, pose[j], xy[j], tick, return_retry)
                if stage and _tilt_deg(slots[j].controller) <= 16.:
                    leaders[j] = stage
        for i, d in enumerate(drivers):
            active = self.active[i]
            collecting = d.phase == "collect"
            candidate = None
            if (free[i] and i not in leaders and (collecting or d.phase == "return")
                    and abs(xy[i, 1]) < 2.05):
                for j, stage in leaders.items():
                    if i == j or xy[i, 0]*xy[j, 0] <= 0 or xy[i, 1] <= xy[j, 1]+.25:
                        continue
                    key = i, j, drivers[j].starts
                    if active is None and key in self.used:
                        continue
                    if active and (not consecutive or active[0] != key or d.starts != active[2]):
                        continue
                    if not _inbound(xy[i]-xy[j], vel[i], cmd[i, :2], stage, collecting, bool(active)):
                        continue
                    if _can_stop(i, j, xy, vel) and _tilt_deg(slots[i].controller) <= 5.:
                        candidate = key, stage
                        break
            if active is not None:
                key, start, _ = active
                limit = 12 if leaders.get(key[1]) == "pinned" else 36
                timeout = tick-start >= limit
                if timeout or candidate is None:
                    self.timeouts += int(timeout)
                    self.active[i] = None
                    d.events.append(dict(t=tick, kind="approach_space_end", peer=key[1],
                                         ticks=tick-start, timeout=timeout))
                    continue
            elif candidate is not None:
                key, stage = candidate
                self.active[i] = key, tick, d.starts
                self.used.add(key)
                self.starts += 1
                self.collectors += int(collecting)
                d.events.append(dict(t=tick, kind="approach_space", peer=key[1], stage=stage,
                                     gap=round(math.dist(xy[i], xy[key[1]]), 3)))
            else:
                continue
            cmd[i, :3] = 0.
            mask[i] = True
            self.ticks += 1
        return mask
