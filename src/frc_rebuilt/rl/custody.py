"""Custody-weighted reward — pure Python, with no Isaac or torch dependency.

Anti-recycling signal: a FUEL ball's FIRST legal score earns full weight; every re-score
of the SAME ball earns ``rho_score`` × weight. Likewise a ball collected after it has
already been scored (the score → chute → re-collect loop) earns ``rho_collect`` × weight,
while a genuinely fresh (never-scored) collect earns full weight. Both are keyed on a
per-slot ``ever_scored`` set, so the discount targets exactly the camping/recycling
exploit that made raw score gameable, and never touches a first productive field cycle.

The env keeps one ``CustodyState`` per slot, feeds it the blue score events emitted by
``HubRouter`` (per-ball index) and the current magazine index set, and adds the returned
rewards. Kept import-free of Isaac so the logic is unit-testable anywhere.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from frc_rebuilt.rules import FIELD_LENGTH_M, FIELD_WIDTH_M, FUEL_RADIUS_M


def on_court_floor(position, board_y: float) -> bool:
    """Near-floor sample in our court, allowing for bounce between 30 Hz polls."""
    x, y, z = position
    return (
        abs(x) <= FIELD_WIDTH_M / 2
        and -FIELD_LENGTH_M / 2 <= y <= board_y
        and 0 <= z <= FUEL_RADIUS_M + 0.10
    )


@dataclass
class LaunchLedger:
    """Follow actual muzzle crossings until a sensor, landing or recapture."""

    airborne: set[int] = field(default_factory=set)
    ferry: set[int] = field(default_factory=set)
    dump_mode: str | None = None
    dump_remaining: set[int] = field(default_factory=set)
    dump_load: int = 0
    owncourt_paid: set[int] = field(default_factory=set)

    def begin_dump(self, mode: str, ids) -> None:
        self.dump_mode = mode
        self.dump_remaining = set(ids)
        self.dump_load = len(self.dump_remaining)

    def observe(
        self, status, *, magazine, pending, positions, events,
        allow_ferry: bool, board_y: float,
    ) -> tuple[list[int], set[int], int]:
        """Resolve one controller tick, preserving launches across policy steps.

        Return blue scores attributed to this robot, ferry landings and the
        initial load on the first observed release of a score dump.
        """
        started_load = 0
        for i, mode in zip(status["fired_indices"], status["fired_modes"], strict=True):
            self.airborne.add(i)
            self.ferry.discard(i)
            if mode == "ferry" and allow_ferry:
                self.ferry.add(i)
            if mode == self.dump_mode and i in self.dump_remaining:
                if mode == "score" and len(self.dump_remaining) == self.dump_load:
                    started_load = self.dump_load
                self.dump_remaining.remove(i)

        scores = []
        for alliance, i in events:
            if alliance == "blue" and i in self.airborne:
                scores.append(i)
            self.airborne.discard(i)

        # Inactive HUB entries still park and recycle the ball. They must
        # end the flight even though the sensor did not issue a score.
        self.airborne.difference_update(magazine, pending)
        landed = set()
        for i in tuple(self.airborne):
            if positions[i, 2] <= FUEL_RADIUS_M + 0.10:
                self.airborne.remove(i)
                if i in self.ferry and on_court_floor(positions[i], board_y):
                    landed.add(i)
        self.ferry.intersection_update(self.airborne)
        return scores, landed, started_load

    def finish_dump(self) -> bool:
        """An empty hopper alone cannot distinguish shooting from a spill."""
        verified = self.dump_load > 0 and not self.dump_remaining
        self.dump_mode = None
        self.dump_remaining.clear()
        self.dump_load = 0
        return verified

    def owncourt_pickups(self, entering, ferried, entitled) -> int:
        fresh = set(entering).intersection(ferried, entitled) - self.owncourt_paid
        self.owncourt_paid.update(fresh)
        return len(fresh)


@dataclass
class CustodyState:
    launches: LaunchLedger = field(default_factory=LaunchLedger)
    ever_scored: set = field(default_factory=set)   # blue ball indices scored at least once
    collected_since_score: set = field(default_factory=set)
    prev_magazine: frozenset = frozenset()          # magazine index set at the previous step
    score_events_seen: int = 0                       # cursor into router.score_events
    # cumulative per-episode diagnostics (custody-bite telemetry, design note 10k gate)
    fresh_score: int = 0
    recycled_score: int = 0
    fresh_collect: int = 0
    recycled_collect: int = 0

    def reset(self, initial_magazine) -> None:
        """Reset for a new episode. ``initial_magazine`` (e.g. a preload) is seeded into
        ``prev_magazine`` so preloaded balls are NOT credited as fresh collections."""
        self.ever_scored = set()
        self.launches = LaunchLedger()
        self.prev_magazine = frozenset(int(i) for i in initial_magazine)
        self.collected_since_score = set(self.prev_magazine)
        self.score_events_seen = 0
        self.fresh_score = self.recycled_score = 0
        self.fresh_collect = self.recycled_collect = 0


def score_custody(new_blue_indices, state: CustodyState, w_score: float, rho_score: float) -> float:
    """Credit newly-scored blue ball indices (in order) and return the total score reward.
    First score of an index → ``w_score``; a repeat → ``w_score * rho_score``."""
    r = 0.0
    for idx in new_blue_indices:
        idx = int(idx)
        state.collected_since_score.discard(idx)
        if idx in state.ever_scored:
            r += w_score * rho_score
            state.recycled_score += 1
        else:
            r += w_score
            state.ever_scored.add(idx)
            state.fresh_score += 1
    return r


def collect_custody(magazine_now, state: CustodyState, w_collect: float, rho_collect: float) -> float:
    """Credit balls newly appearing in the magazine (set-diff vs the previous step) and
    return the total collect reward. A ball already in ``ever_scored`` (recycled from the
    chute) → ``w_collect * rho_collect``; a fresh field ball → ``w_collect``. Firing removes
    indices from the magazine, so it never appears in the diff."""
    mag = frozenset(int(i) for i in magazine_now)
    # A physical spill and re-entry can happen repeatedly. Issue collection
    # credit once per body until a legitimate score resets its eligibility.
    newly = mag - state.prev_magazine - state.collected_since_score
    state.collected_since_score.update(newly)
    state.prev_magazine = mag
    r = 0.0
    for idx in newly:
        if idx in state.ever_scored:
            r += w_collect * rho_collect
            state.recycled_collect += 1
        else:
            r += w_collect
            state.fresh_collect += 1
    return r
