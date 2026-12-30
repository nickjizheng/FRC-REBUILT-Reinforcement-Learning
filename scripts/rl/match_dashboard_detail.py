"""Load a single committed overnight match for the dashboard replay."""
from __future__ import annotations

import json
import math
from pathlib import Path
import re

from scripts.rl.match_pace import check_shift_summary, episode_pace


def _field(episode, path):
    if len(path) != 1600:
        raise ValueError("Expected a full 159.9 s trajectory")
    pace = episode_pace(episode, path)
    points = []
    for i, row in enumerate(path):
        tick, phase, x, y, load, _, score = row[:7]
        if not all(math.isfinite(v) for v in (x, y, load)):
            raise ValueError("Invalid pose or load")
        # Half-second samples plus exact phase and scoring boundaries.
        if (i % 5 == 0 or i == len(path)-1 or
                phase != path[i-1][1] or score != path[i-1][6]):
            points.append([tick, x, y, load, score, phase])
    extra = dict(shifts=pace["shifts"]) if "shifts" in pace else {}
    return dict(layout=pace["layout"], score=pace["verified"], shots=pace["shots"],
                cycles=pace["cycles"], at20=pace["score_20s"], at80=pace["score_80s"],
                late=pace["goals_after_80s"], returns=episode["returns"], points=points,
                loads=[trip["handoff_held"] for trip in pace["trips"]
                       if trip["handoff_held"] is not None], **extra)


def detail(run: Path, batch: str) -> dict | None:
    """Return both layouts, or None if absent, unfinished or inconsistent."""
    if not isinstance(batch, str) or not re.fullmatch(r"[0-9]{4}", batch):
        return None
    labels = {batch+"_"+kind: kind for kind in ("train", "control", "candidate")}
    try:
        with (run/"metrics.jsonl").open(encoding="utf8") as stream:
            rows = [r for r in map(json.loads, stream) if r["label"] in labels]
        if len(rows) != 1:
            return None
        row = rows[0]
        if (row["stage"] != "match" or row["trials"] != 2
                or row["kind"] != labels[row["label"]]):
            return None
        doc = json.loads((run/(row["label"]+".json")).read_text(encoding="utf8"))
        if doc["summary"] != row:
            return None
        episodes = doc["episodes"]
        if [(e["slot"], e["layout"]) for e in episodes] != [(0, "official"), (1, "random")]:
            return None
        check_shift_summary(row, episodes)
        fields = [_field(e, p) for e, p in zip(episodes, doc["paths"], strict=True)]
        for key in ("verified", "shots", "cycles", "returns"):
            if sum(e[key] for e in episodes) != row[key]:
                return None
        return dict(id=batch, fields=fields)
    except (OSError, ValueError, KeyError, IndexError, TypeError, OverflowError):
        return None
