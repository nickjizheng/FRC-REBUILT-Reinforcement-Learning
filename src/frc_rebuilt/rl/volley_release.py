"""Deadline for one score volley in 10 Hz match time, independent of host load."""
from frc_rebuilt.rl.cycle_v2 import CyclePhase


class ReleaseClock:
    def __init__(self):
        self.reset()

    def reset(self):
        self.started = self.tail = self.last_launch = None
        self.shots = None

    def update(self, tick, load, shots, active):
        if not load:
            return "empty"
        # Do not charge a wait for the next live HUB to an unstarted volley.
        if self.started is None and active:
            self.started = tick
        if self.shots is not None and shots > self.shots:
            self.last_launch = tick
        self.shots = shots
        if load > 2:
            self.tail = None
        elif self.tail is None:
            self.tail = tick
        if self.tail is not None and tick - self.tail >= 4:
            return "tail"
        if self.started is not None and tick - self.started >= 60:
            return "deadline"
        if self.last_launch is not None and tick - self.last_launch >= 15:
            return "stalled"
        return None


def release_score(slot):
    """Brake feed without touching stored balls or the live shot/score ledger."""
    if slot.dumping:
        if slot.dump_mode != "score":
            raise ValueError("Cannot end a ferry pass as a score volley")
        slot.custody.launches.finish_dump()
        slot.dumping = False
    c = slot.controller
    c.state_machine.set_continuous(False)
    c.state_machine.finish_single()
    cycle = slot.cycle_v2
    if cycle.phase is CyclePhase.SCORE:
        # An interrupted dump is not a completed attempt. Keep a completed
        # ledger alive for shots still above the field.
        if cycle._score_dump_active:
            cycle._score_dump_active = False
            cycle._score_dump_ledger = None
        cycle._set_phase(CyclePhase.LEAVE)
