"""Optional local JSONL trace of the GUI controller and physical FUEL sensors.

Sample after router.step and controller.update. Times are simulation seconds.
HUB credit comes from score_events, never from a predicted arc or active light.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from frc_rebuilt.rules import FUEL_RADIUS_M


class ShotTelemetry:
    """Append changed state and individual sensor events without reading Isaac."""

    def __init__(self, path: str | Path | None):
        self.path = Path(path) if path is not None else None
        self.reset()
        self._boundary = "session"

    def reset(self) -> None:
        self._boundary = "reset"
        self._last_s: float | None = None
        self._last_state = None
        self._sample_s = -1.0
        self._magazine: set[int] | None = None
        self._pending: set[int] = set()
        self._cursor = 0
        self._flights: dict[int, tuple[float, str]] = {}

    def update(self, now_s: float, controller: Any, status: dict, router: Any) -> None:
        if self.path is None:
            return
        try:
            if self._last_s is not None and now_s < self._last_s:
                self.reset()
            rows = self._observe(float(now_s), controller, status, router)
            if rows:
                data = "".join(
                    json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n" for row in rows
                )
                with self.path.open("a", encoding="utf-8") as stream:
                    stream.write(data)
        except (OSError, TypeError, ValueError, KeyError, AttributeError, IndexError) as error:
            # Optional diagnostics must never interrupt driving or spam errors at 30 Hz.
            logging.getLogger(__name__).warning("Disabling shot telemetry %s: %s", self.path, error)
            self.path = None

    def _observe(self, now: float, robot: Any, status: dict, router: Any) -> list[dict]:
        rows = []

        def emit(event, **fields):
            rows.append({"t": round(now, 4), "event": event, **fields})

        def local_xyz(index):
            # First sampled position after exit, not an interpolated launch point.
            local = robot._previous_local
            return None if local is None else [round(float(v), 4) for v in local[index]]

        inventory = set(map(int, robot.magazine))
        fired = list(map(int, status["fired_indices"]))
        pending = set(map(int, router.pending))
        if self._last_s is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            emit(self._boundary, inventory=sorted(inventory), pending=sorted(pending))
            # The GUI clock restart preserves existing HUB returns.
            self._pending = pending
        self._last_s = now

        aim = status["solution"]
        state = {
            "trigger": status["request_mode"],
            "state": status["state"],
            "mode": aim.get("mode", "score"),
            "target": aim["alliance"],
            "blocked": status["blocked_reason"],
            "locked": bool(status["aim_locked"]),
            "should_feed": bool(status["should_feed"]),
            "feeding": bool(status["feeding"]),
            "spinning": status["flywheel_command_rps"] > 0,
            "clearing": bool(status["clearing_bridge"]),
            "clearing_pickup": bool(status["clearing_pickup"]),
            "gate_target_m": round(status["gate_target_m"], 4),
            "bed_target_deg": round(status["bed_target_deg"], 3),
            "sustained": bool(status["sustained_feed"]),
            "intake": bool(robot.intake_on),
            "intake_running": bool(robot.intake_running),
            "storage": robot.mechanism_phase,
        }
        counts = {
            "load": len(inventory),
            "staged": len(robot.feeder_queue),
            "transit": len(robot.intake_transit),
            "extension": round(float(robot.container_extension), 3),
        }
        if self._magazine is not None:
            entered = inventory - self._magazine
            lost = self._magazine - inventory - set(fired)
            if entered or lost:
                # Occupancy can flicker near the boundary. These are candidates for
                # investigation, not a declaration that a physical spill occurred.
                emit(
                    "inventory",
                    entered=sorted(entered),
                    left_without_muzzle=sorted(lost),
                    left_local_m={i: local_xyz(i) for i in sorted(lost)},
                    **counts,
                )
        self._magazine = inventory

        if any(state[key] and not (self._last_state or {}).get(key)
               for key in ("clearing", "clearing_pickup")):
            # Sample the obstructed pile once per reversal. Keep the full
            # configuration so a bottom or edge jam can be located by ID.
            emit(
                "bridge",
                local_m={i: local_xyz(i) for i in sorted(inventory)},
                transit_m={int(i): local_xyz(i) for i in robot.intake_transit},
            )
        active = state["trigger"] != "IDLE" or state["spinning"] or state["storage"] == "FEEDER_STAGING"
        if fired or state != self._last_state or (active and now - self._sample_s >= 0.5):
            self._last_state, self._sample_s = state, now
            fields = (
                "distance_m",
                "yaw_error_deg",
                "tilt_deg",
                "pitch_deg",
                "speed_mps",
                "guide_mps",
                "desired_yaw_rad",
                "flight_time_s",
            )
            sample = {key: round(float(aim[key]), 4) for key in fields if key in aim}
            sample["flywheel_command_rps"] = round(status["flywheel_command_rps"], 4)
            measured = robot.measured_flywheel_rps()
            if measured is not None:
                sample["flywheel_measured_rps"] = round(measured, 4)
            emit("control", **state, **counts, **sample)
        for index, mode in zip(fired, status["fired_modes"], strict=True):
            self._flights[index] = (now, mode)
            emit("muzzle", id=index, mode=mode, local_m=local_xyz(index))

        # Observe the append-only GUI event list without consuming it. The
        # difference in pending IDs also captures uncredited inactive HUB entries.
        events = router.score_events
        if len(events) < self._cursor:
            self._cursor = 0
        credits = {int(index): hub for hub, index in events[self._cursor :]}
        self._cursor = len(events)
        for index in sorted((pending - self._pending) | credits.keys()):
            hub = credits[index] if index in credits else router.pending[index][1]
            flight = self._flights.pop(index, None)
            emit(
                "hub",
                id=index,
                hub=hub,
                credited=index in credits,
                mode=flight[1] if flight else None,
                elapsed_s=round(now - flight[0], 4) if flight else None,
            )
        self._pending = pending

        # Cached positions are already on the CPU. End attribution on landing
        # or recapture so a recycled ID cannot turn an old miss into a score.
        positions = router._previous_positions
        for index, (start, mode) in list(self._flights.items()):
            if index in inventory:
                outcome = "recaptured"
            elif positions is not None and positions[index][2] <= FUEL_RADIUS_M + 0.10:
                outcome = "landed"
            else:
                continue
            emit(
                outcome,
                id=index,
                mode=mode,
                elapsed_s=round(now - start, 4),
                world_m=None
                if positions is None
                else [round(float(v), 4) for v in positions[index]],
            )
            del self._flights[index]
        return rows
