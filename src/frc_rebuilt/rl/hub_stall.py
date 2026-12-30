"""Short, opt-in release for a collector stalled against the opposite HUB."""
from collections import deque
import json
import math

import numpy as np

from .team_trench import _isolated, _far_stall


def enabled(out, index):
    """Only trials with a matching stage and explicit eight-game marker run."""
    first = index - (index - 3) % 8
    marker = out / f"hub_stall_{first:04}.json"
    if index < 3 or not marker.is_file():
        return False
    plan = json.loads(marker.read_bytes())
    if plan != dict(version=1, first_index=first, stage=1):
        raise ValueError("Invalid HUB recovery trial")
    from .team_push import profile_for
    return (profile_for(out, index) or {}).get("stage") == plan["stage"]


class HubStall:
    """Observe odometry and load at 10 Hz. Back away once per approach."""

    def __init__(self, n, *, edge=False):
        # At the outer corner a nearly empty robot can push into the HUB
        # support for a full shift. Require five seconds without a pickup
        # or a turn for this trial. Foldable loads are left to the driver.
        self.min_load = 3 if edge else 12
        self.max_load = 12 if edge else math.inf
        self.width = 1.25 if edge else .95
        self.history = [deque(maxlen=51 if edge else 31) for _ in range(n)]
        self.pulse = [None] * n
        self.armed = [True] * n
        self.previous = None
        self.starts = self.ticks = 0

    def report(self):
        return dict(starts=self.starts, robot_s=self.ticks / 10)

    def apply(self, slots, drivers, pose, cmd, tick, blocked):
        mask = np.zeros(len(self.history), bool)
        consecutive = self.previous == tick - 1
        self.previous = tick
        for i, history in enumerate(self.history):
            p, driver, a, slot = pose[i], drivers[i], cmd[i], slots[i]
            x, y = float(p[0])*8, float(p[1])*8
            load = round(float(p[8])*8)
            if y < 2.05 or abs(x) > self.width + .2:
                self.armed[i] = True
            if not consecutive:
                self.pulse[i] = None
                history.clear()
            if (blocked[i] or driver.phase != "collect" or slot.dumping
                    or slot.controller._feed
                    or a[3] <= .25 or max(a[5:]) > .25 or not self.min_load <= load <= self.max_load
                    or abs(x) >= self.width or not 2.10 < y < 2.85):
                history.clear()
                self.pulse[i] = None
                continue
            if self.pulse[i] is None:
                if not self.armed[i] or y < 2.30:
                    history.clear()
                    continue
                history.append((x, y, math.hypot(*a[:2]), float(p[2]), float(p[3]), load, True))
                if (len(history) < history.maxlen or a[1] <= -.25
                        or not _far_stall(history, p)
                        or any(math.hypot(x-u, y-v) > .12 for u, v, *_ in history)
                        or not _isolated(pose, i, x, y, -1)):
                    continue
                history.clear()
                self.pulse[i] = tick, load
                self.armed[i] = False
                self.starts += 1
                driver.events.append(dict(t=tick, kind="recovery", reason="far_hub_stall",
                                          xy=(x, y), load=load))
            else:
                start, initial = self.pulse[i]
                if tick-start >= 6 or load != initial or not _isolated(pose, i, x, y, -1):
                    self.pulse[i] = None
                    continue
            # Leave intake, hopper, feed and strategy decisions intact.
            a[:3] = (0., -.50, 0.)
            self.ticks += 1
            mask[i] = True
        return mask
