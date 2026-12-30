"""Match a solo route's phase requests to live FUEL and physical crossings."""
from __future__ import annotations

from dataclasses import dataclass
import math

from frc_rebuilt.rl import stage_d
from frc_rebuilt.rl.cycle_v2 import CyclePhase
from scripts.rl.overnight import PARKING_Y, SETTLE_TICKS, launch_allowed


@dataclass
class _Gate:
    last_tick: int = -1
    settled: int = 0
    pending: bool = False


def _stopped(controller):
    # Same physical thresholds as overnight.stopped_at_home, before the
    # position, linear velocity and yaw rate are normalized for the policy.
    position, _ = controller.chassis_pose()
    velocity, yaw_rate = controller.chassis_velocity()
    return (position[1] <= PARKING_Y and math.hypot(*velocity[:2]) < .18
            and abs(yaw_rate) < .2)


def sync(slot, phase, prev, command, tick):
    """Apply a recorded phase and shoot request before the live env.step.

    The route supplies the drive, intake and storage commands. Only the fire
    bit can be delayed. A logged click waits for the actual return, stable
    chassis and valid aim within that shooting window. It is consumed once.
    The normal dump controller retains authority over feed, yaw and aborts.
    """
    if phase not in ("exit", "collect", "return", "shoot"):
        raise ValueError(f"Unsupported route phase {phase!r}")
    pressed = command[5] > 0
    command[5] = -1.
    gate = getattr(slot, "_route_gate", None)
    if prev is None or gate is None or gate.last_tick != tick-1:
        gate = slot._route_gate = _Gate()
    gate.last_tick = tick
    c, cycle = slot.controller, slot.cycle_v2
    if phase in ("exit", "collect"):
        gate.pending = False
        gate.settled = 0
        # The logged departure may arrive before a live dump completes.
        # Wait for the controller to release it. An aborted load can travel
        # back out intact. Never report an empty dump or change its ledger.
        if cycle.phase is CyclePhase.SCORE and not slot.dumping:
            cycle._set_phase(CyclePhase.LEAVE)
        return

    # The driver normally supplies only COLLECT -> RETURN. CycleV2State
    # observes LEAVE -> COLLECT and RETURN -> SCORE from measured positions.
    # Recheck during the approach in case the pickup trailed the recording.
    if (cycle.phase is CyclePhase.COLLECT
            and not slot.dumping and cycle.qualified_ids.intersection(c.magazine)):
        cycle._set_phase(CyclePhase.RETURN)

    gate.settled = gate.settled+1 if _stopped(c) else 0
    if (phase != "shoot" or not c.magazine
            or not stage_d.blue_score_window_open(slot.clock_s, slot.stage_d_first_inactive)):
        gate.pending = False
        return
    gate.pending = gate.pending or pressed
    if gate.pending and gate.settled >= SETTLE_TICKS and launch_allowed(slot):
        command[5] = 1.
        gate.pending = False
