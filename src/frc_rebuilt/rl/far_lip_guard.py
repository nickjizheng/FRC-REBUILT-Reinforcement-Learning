"""Optional braking for a loaded collector approaching the opposite TRENCH roof."""

from collections import deque
import json

import numpy as np

from frc_rebuilt.competition_robot import DRIVER_DECEL_LIMIT_MPS2
from .team_trench import CENTER, NEUTRAL, _isolated


# A loaded robot can wedge with its center level with the roof edge, even when
# backing up under full power. Anticipate one 10 Hz drive cycle and braking.
_BRAKE_Y = -NEUTRAL - .33
_MIN_LOAD = 32
_MAX_TICKS = 6


def rapid_trial(out, index):
    """Explicit one-block trial, independent of the server's normal lip guard."""
    first = index - (index - 3) % 8
    marker = out / f"rapid_lip_{first:04}.json"
    if index < 3 or not marker.is_file():
        return False
    if json.loads(marker.read_bytes()) != dict(version=1, first_index=first):
        raise ValueError("Invalid TRENCH trial")
    return True


class FarLipGuard:
    """Run once per team decision before trench recovery and the PPO sample."""

    def __init__(self, n, *, rapid=False, min_load=_MIN_LOAD):
        if min_load not in (16, _MIN_LOAD) or (rapid and min_load != _MIN_LOAD):
            raise ValueError("Invalid or overlapping far trench trial")
        self.min_load = min_load
        self._start = [None] * n
        self._armed = [True] * n
        self._previous = None
        self._loads = [deque(maxlen=4) for _ in range(n)] if rapid else None
        self.early = 0
        self.starts = self.ticks = self.holds = self.timeouts = 0

    def report(self):
        report = dict(starts=self.starts, robot_s=self.ticks / 10,
                      brake_only_robot_s=self.holds / 10, timeouts=self.timeouts)
        if self._loads is not None or self.min_load < _MIN_LOAD:
            report["early"] = self.early
        return report

    def apply(self, slots, drivers, pose, cmd, tick, overridden):
        extra = np.zeros(len(self._armed), bool)
        contiguous = self._previous == tick - 1
        self._previous = tick
        for i, (slot, driver, p, a) in enumerate(zip(slots, drivers, pose, cmd, strict=True)):
            x, y = float(p[0]) * 8, float(p[1]) * 8
            offset = abs(abs(x) - CENTER)
            vy = float(p[5]) * 4
            if y <= 2.10 or (y < 2.35 and vy <= 0.) or offset > .65:
                self._armed[i] = True
            load = int(round(float(p[8]) * 8))
            start = self._start[i]
            loaded = load >= self.min_load
            if self._loads is not None:
                # Credit #184 went from 22 to 32 FUEL in 0.5 s. Waiting for 32
                # left 18 cm to the roof, below the predicted 27 cm stop.
                recent = self._loads[i]
                if not contiguous or driver.phase != "collect" or overridden[i] or a[3] <= .25:
                    recent.clear()
                if not overridden[i] and driver.phase == "collect" and a[3] > .25:
                    recent.append(load)
                rising = len(recent) == 4 and load - recent[0] >= 4 and vy >= .8
                loaded |= load >= 24 and (rising or start is not None)
            allowed = (not overridden[i] and driver.phase == "collect" and loaded
                       and offset <= .43 and 2.10 < y < -NEUTRAL
                       and a[3] > .25 and max(a[5:]) <= .25
                       and not slot.dumping and not slot.controller._feed
                       and not slot.controller.compact_feeder_ready)

            if start is not None:
                timeout = tick - start >= _MAX_TICKS
                if (not contiguous or not allowed or timeout or self._armed[i] or a[1] <= -.15):
                    self._start[i] = None
                    self.timeouts += int(contiguous and timeout and allowed and y > 2.35)
                    continue
            else:
                if (not allowed or not self._armed[i] or vy <= .08 or a[1] <= -.05
                        or y + .10 * vy + vy * vy / (2 * DRIVER_DECEL_LIMIT_MPS2) < _BRAKE_Y):
                    continue
                self._start[i] = tick
                self._armed[i] = False
                self.starts += 1
                self.early += int(load < _MIN_LOAD)
                driver.events.append(dict(t=tick, kind="far_lip_brake", xy=(x, y),
                                          load=load, vy=vy))

            # Keep the intake, folding and shot decisions untouched. Stop yaw
            # before the board can hook the roof. Only back off on a clear lane.
            clear = _isolated(pose, i, x, y, -1)
            a[:3] = (0., -.35 if clear else 0., 0.)
            extra[i] = True
            self.ticks += 1
            self.holds += int(not clear)
        return extra
