"""Training-only attribution of every ferry attempt on one shared field.

Create a new ledger at reset. Only existing post-step events are read. No
identities or outcomes belong in policy observations or the official score.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from frc_rebuilt.rl.team_credit import _at_home, _owners


_COUNTERS = ("passes", "recycled_passes", "landings", "cross_pickups", "conversions",
             "paid_pickups", "paid_conversions")


@dataclass
class _Transfer:
    sender: int
    volley: dict
    phase: str = "flight"
    receiver: int | None = None


class TransferLedger:
    """Track each FUEL from its most recent release until contact, loss or score.

    A home pickup pays .1 per participant once per physical ID per episode.
    Each subsequent .5 requires a new pass, teammate pickup and verified goal.
    Repeat exchanges alone therefore cannot provide an ongoing reward.
    """

    def __init__(self, size):
        if size not in (2, 3):
            raise ValueError("Expected two or three robots on one field")
        self._stats = [dict.fromkeys((*_COUNTERS, "cross_passes", "assists",
                                     "rejected_releases"), 0) for _ in range(size)]
        self._active: dict[int, _Transfer] = {}
        self._previous = [set() for _ in range(size)]
        self._paid = set()
        self._recycled = set()
        self._step = 0
        self._latest = [None] * size
        self._volleys = []

    def _release(self, ball, sender):
        # A volley groups releases by sender with gaps of at most one second.
        # Keep the original group for outcomes occurring many volleys later.
        volley = self._latest[sender]
        if volley is None or self._step - volley["end_step"] > 10:
            volley = dict.fromkeys(_COUNTERS, 0)
            volley.update(sender=sender, start_step=self._step)
            self._latest[sender] = volley
            self._volleys.append(volley)
        volley["end_step"] = self._step
        self._active[ball] = _Transfer(sender, volley)
        self._stats[sender]["passes"] += 1
        volley["passes"] += 1
        if ball in self._recycled:
            self._stats[sender]["recycled_passes"] += 1
            volley["recycled_passes"] += 1

    def _credit(self, transfer, bonus, *, goal):
        sender, receiver = transfer.sender, transfer.receiver
        event = "conversions" if goal else "cross_pickups"
        self._stats[sender]["assists" if goal else "cross_passes"] += 1
        self._stats[receiver][event] += 1
        transfer.volley[event] += 1
        if bonus is not None:
            paid = "paid_conversions" if goal else "paid_pickups"
            self._stats[receiver][paid] += 1
            transfer.volley[paid] += 1
            bonus[sender] += .5 if goal else .1
            bonus[receiver] += .5 if goal else .1

    def observe(self, slots):
        """Read a complete 10 Hz step in stable robot order and return float32 bonuses."""
        if len(slots) != len(self._stats):
            raise ValueError("Alliance changed during episode")
        self._step += 1
        bonus = np.zeros(len(slots), np.float32)
        releases = _owners(s.match_ferry_fired_this_step for s in slots)
        landings = _owners(s.match_ferry_landed_this_step for s in slots)
        scores = _owners(s.match_scored_this_step for s in slots)
        magazines = [set(s.controller.magazine) for s in slots]
        held = _owners(magazines)
        pending = set()
        launches = []
        for slot in slots:
            pending.update(slot.router.pending)
            self._recycled.update(slot.custody.ever_scored)
            launches.append(slot.custody.launches)

        # Sensor hits normally also appear in pending. Consume the legal score
        # first. No old chain survives an inactive entry, new launch or goal.
        for ball, scorer in scores.items():
            transfer = self._active.pop(ball, None)
            if (transfer is not None and scorer is not None and transfer.receiver == scorer
                    and ball not in held and ball not in releases):
                self._credit(transfer, bonus, goal=True)
        for ball in pending:
            self._active.pop(ball, None)
        for sender, slot in enumerate(slots):
            for ball in set(slot.match_ferry_fired_this_step):
                self._active.pop(ball, None)
                if releases[ball] is None or ball in scores or ball in pending:
                    self._stats[sender]["rejected_releases"] += 1
                    continue
                self._release(ball, sender)
        self._recycled.update(pending)
        self._recycled.update(scores)

        home = {}
        for ball, transfer in list(self._active.items()):
            sender = transfer.sender
            if transfer.phase == "flight":
                if ball not in landings:
                    # Air catches and first contact outside the home area end
                    # attribution even if the ball rolls back to our side.
                    if ball in held or ball not in launches[sender].ferry:
                        del self._active[ball]
                    continue
                if landings[ball] != sender:
                    del self._active[ball]
                    continue
                transfer.phase = "floor"
                self._stats[sender]["landings"] += 1
                transfer.volley["landings"] += 1

            if transfer.phase == "floor":
                if ball not in held:
                    continue
                receiver = held[ball]
                if receiver is None or receiver == sender or ball in self._previous[receiver]:
                    del self._active[ball]
                    continue
                if receiver not in home:
                    home[receiver] = _at_home(slots[receiver].controller)
                if not home[receiver]:
                    del self._active[ball]
                    continue
                transfer.receiver = receiver
                transfer.phase = "held"
                self._credit(transfer, None if ball in self._paid else bonus, goal=False)
                self._paid.add(ball)
                continue

            # Preserve only uninterrupted custody or this receiver's live
            # muzzle-to-HUB flight. A spill, missed shot or regrab breaks it.
            receiver = transfer.receiver
            if ball in held:
                if transfer.phase != "held" or held[ball] != receiver:
                    del self._active[ball]
            elif ball in launches[receiver].airborne and ball not in launches[receiver].ferry:
                transfer.phase = "shot"
            else:
                del self._active[ball]
        self._previous = magazines
        return bonus

    def report(self):
        """JSON snapshot. Volley boundaries are one-based episode steps.

        Pickups and conversions are counted on the receiver, cross passes and
        assists on the sender. Paid counts are per event, not per participant.
        """
        totals = {k: sum(row[k] for row in self._stats)
                  for k in (*_COUNTERS, "rejected_releases")}
        return dict(**totals, per_robot=[row.copy() for row in self._stats],
                    volleys=[v.copy() for v in self._volleys])
