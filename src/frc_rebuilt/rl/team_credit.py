"""Training-only attribution of blue passes on one shared physical field.

Use a new tracker at reset. No identity, landing or conversion data enters
the actor. Pass counters cover each never-recycled FUEL body at most once.
"""
from __future__ import annotations

import numpy as np

from frc_rebuilt.competition_robot import FERRY_HUB_BLOCK_Y_M
from frc_rebuilt.rules import FIELD_LENGTH_M, FIELD_WIDTH_M


def _owners(groups):
    """Resolve simultaneous claims independently of the order of the slots."""
    owners = {}
    for i, ids in enumerate(groups):
        for ball in set(ids):
            owners[ball] = i if ball not in owners else None
    return owners


def _at_home(controller):
    pos, _ = controller.chassis_pose()
    return (abs(float(pos[0])) <= FIELD_WIDTH_M / 2
            and -FIELD_LENGTH_M / 2 <= float(pos[1]) <= -FERRY_HUB_BLOCK_Y_M[1])


class TeamCredit:
    """An ID must pass through sender, home floor, teammate, then legal HUB."""

    def __init__(self, size):
        if size not in (2, 3):
            raise ValueError("Expected a shared alliance of two or three robots")
        self._stats = [dict(passes=0, landings=0, cross_pickups=0, conversions=0,
                            assists=0, cross_passes=0) for _ in range(size)]
        self._previous = [set() for _ in range(size)]
        self._flying = {}
        self._landed = {}
        self._carried = {}
        self._closed = set()

    def _close(self, ball):
        self._closed.add(ball)
        self._flying.pop(ball, None)
        self._landed.pop(ball, None)
        self._carried.pop(ball, None)

    def observe(self, slots):
        """Call exactly once after each 10 Hz step in stable robot order.

        Additional rewards per participant are .1 for the first cross pickup
        and .5 on the subsequent legal goal. Normal scoring is external.
        """
        if len(slots) != len(self._stats):
            raise ValueError("Alliance changed during episode")
        bonus = np.zeros(len(slots), np.float32)
        releases = _owners(s.match_ferry_fired_this_step for s in slots)
        landings = _owners(s.match_ferry_landed_this_step for s in slots)
        scores = _owners(s.match_scored_this_step for s in slots)
        magazines = [set(s.controller.magazine) for s in slots]
        held = _owners(magazines)

        # A new pass interrupts any old attribution. Conflicting claims
        # cannot pick a winner by slot order. Chute and inactive HUB entries
        # also end eligibility, even without a recorded legal goal.
        for ball, sender in releases.items():
            if sender is None or ball in self._landed or ball in self._carried:
                self._close(ball)
        for ball, scorer in scores.items():
            pair = self._carried.get(ball)
            if pair and scorer == pair[1] and ball not in held:
                sender, receiver = pair
                self._stats[sender]["assists"] += 1
                self._stats[receiver]["conversions"] += 1
                bonus[sender] += .5
                bonus[receiver] += .5
            self._close(ball)
        for slot in slots:
            for ids in (getattr(getattr(slot, "custody", None), "ever_scored", ()),
                        getattr(getattr(slot, "router", None), "pending", ())):
                for ball in ids:
                    if ball not in self._closed:
                        self._close(ball)

        for ball, sender in releases.items():
            if ball in self._closed:
                continue
            if ball in self._flying:
                if self._flying[ball] != sender:
                    self._close(ball)
                continue
            self._flying[ball] = sender
            self._stats[sender]["passes"] += 1
        for ball, sender in landings.items():
            if ball not in self._flying:
                continue
            if self._flying.pop(ball) != sender:
                self._close(ball)
                continue
            self._landed[ball] = sender
            self._stats[sender]["landings"] += 1

        home = {}
        for ball, receiver in held.items():
            if receiver is None:
                self._close(ball)
                continue
            if ball in self._previous[receiver]:
                continue
            # A miss, self pickup, non-home pickup or later recapture ends
            # this chain. Keep the receiver across muzzle-to-HUB flight.
            if ball in self._carried or ball in self._flying:
                self._close(ball)
                continue
            if ball not in self._landed:
                continue
            sender = self._landed.pop(ball)
            if receiver not in home:
                home[receiver] = _at_home(slots[receiver].controller)
            if sender == receiver or not home[receiver]:
                self._close(ball)
                continue
            self._carried[ball] = (sender, receiver)
            self._stats[sender]["cross_passes"] += 1
            self._stats[receiver]["cross_pickups"] += 1
            bonus[sender] += .1
            bonus[receiver] += .1
        self._previous = magazines
        return bonus

    def report(self):
        """Cross passes and assists belong to the sender, pickups and goals to the receiver."""
        totals = {k: sum(row[k] for row in self._stats)
                  for k in ("passes", "landings", "cross_pickups", "conversions")}
        return dict(**totals, per_robot=[row.copy() for row in self._stats])
