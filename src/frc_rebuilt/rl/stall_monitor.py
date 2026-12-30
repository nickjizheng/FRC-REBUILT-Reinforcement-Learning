"""Detect unsuccessful driving from a single robot's 10 Hz telemetry."""
from __future__ import annotations

from collections import deque
import math

import numpy as np


class StallMonitor:
    """One per robot. Clear when recovery starts and skip the recovery ticks."""

    def __init__(self, *, monitor_full_pickups=False):
        self.monitor_full_pickups = monitor_full_pickups
        # Thirteen poses delimit twelve 100 ms command intervals.
        self._window = deque(maxlen=13)
        self.clear()

    def clear(self) -> None:
        self._window.clear()
        self._phase = None
        self._lane = None

    def push(self, phase: str, xy, load: int, drive, lane: float | None = None) -> str | None:
        """Consume pose in metres, physical magazine count and next XY command."""
        x, y = map(float, xy)
        u, v = map(float, drive)
        if phase not in ("collect", "return"):
            raise ValueError("Expected collect or return")
        if not all(map(math.isfinite, (x, y, u, v, load))) or load < 0 or (
                lane is not None and not math.isfinite(lane)):
            raise ValueError("Invalid drive telemetry")
        pickup = phase == "collect"
        if self._phase != phase or self._lane != lane:
            self.clear()
            self._phase, self._lane = phase, lane
        if ((pickup and not self.monitor_full_pickups and load >= 50)
                or (not pickup and y <= -4.28) or math.hypot(u, v) < .1):
            self._window.clear()
            return None
        if pickup and self._window and load > self._window[-1][4]:
            self._window.clear()
        self._window.append((x, y, u, v, load))
        if len(self._window) < self._window.maxlen:
            return None

        history = np.asarray(self._window)
        # The newest command has not moved the chassis yet.
        commands = history[:-1, 2:4]
        mean_command = commands.mean(axis=0)
        effort = np.linalg.norm(mean_command)
        if (effort < .25 or effort < .75 * np.linalg.norm(commands, axis=1).mean()
                or mean_command @ (u, v) <= 0.):
            return None
        if (not pickup and mean_command[1] < -.4 and v < -.4
                and history[:, 1].min() <= -2.65 and y - history[:, 1].min() >= .38):
            return "bump_retreat"

        # Even a slow climb can be productive. Require less movement to
        # intervene on a loaded chassis than when chasing loose fuel.
        displacement = history[:, :2] - history[0, :2]
        forward = displacement @ (mean_command / effort)
        progress, radius = (.16, .30) if pickup else (.10, .18)
        if np.max(forward) >= progress or np.linalg.norm(displacement, axis=1).max() >= radius:
            return None
        return "pickup_stall" if pickup else "return_stall"
