"""Bounded full-match experiments. All clocks are in 100 ms policy ticks."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path


BASE = "baseline"
LEARNED = "neural_return_v1"
FLEX = "neural_return_v2"
OPEN = "neural_return_v3"
RECOVER = "neural_return_v4"
COLLECTION = "neural_return_v5"
RECOVERY_MODES = (RECOVER, COLLECTION)
OPENING_MODES = (OPEN, *RECOVERY_MODES)
FLEXIBLE_MODES = (FLEX, *OPENING_MODES)
NEURAL_MODES = (LEARNED, *FLEXIBLE_MODES)
MODES = (BASE, *NEURAL_MODES)


@dataclass(frozen=True)
class Experiment:
    challenger: str = BASE
    physics_threads: int = 0
    end_epoch: int = 0

    @classmethod
    def read(cls, directory: Path):
        path = directory / "cycle_plan.json"
        cfg = cls(**json.loads(path.read_text(encoding="utf-8"))) if path.is_file() else cls()
        if (cfg.challenger not in MODES or type(cfg.physics_threads) is not int
                or cfg.physics_threads not in (0, 1, 2, 4, 8)
                or type(cfg.end_epoch) is not int or cfg.end_epoch < 0):
            raise ValueError("Invalid cycle_plan.json")
        return cfg


def paired_win(control, candidate, *, guarded=False):
    if (candidate["mean_verified"] <= control["mean_verified"]
            or candidate["scored_trips"] < control["scored_trips"]):
        return False
    if not guarded:
        return True
    # Four attempts per policy on the two-field laptop. This screens for
    # regressions only. Preserve the incumbent and original evaluation data.
    hit_rate = lambda result: result["verified"] / max(1, result["shots"])
    return hit_rate(candidate) >= max(.95, hit_rate(control) - .02)
