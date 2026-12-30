"""Reproduce the optional last-trip prior with training-state-1230.zip.

Run python scripts/rl/fit_team_timing.py PATH_TO_ZIP. This reads only
JSON and prints diagnostics. No live actor, paths or weights are modified.
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from frc_rebuilt.rl.shift_timing import window
from frc_rebuilt.rl.stage_d import MATCH_DURATION_S, SCORE_ARRIVAL_MARGIN_S


def exit_examples(robot, parity):
    """Label each final-opening exit from the next shooting phase until exit.

    Unlike a change in HUB goals, an increase in the muzzle counter after
    returning excludes the previous volley's shots still in flight.
    """
    path = robot["path"]
    events = [e for e in robot["events"] if "phase" in e]
    for j, event in enumerate(events):
        if event["phase"] != "exit":
            continue
        tick = event["t"]
        left = MATCH_DURATION_S - SCORE_ARRIVAL_MARGIN_S - tick/10
        wait, span = window(tick, parity, after_pause=True)
        if wait or span < left-.1:
            continue
        following = events[j+1:]
        end = next((e["t"] for e in following if e["phase"] == "exit"), len(path)-1)
        shoot = next((e["t"] for e in following if e["phase"] == "shoot"), end)
        yield max(left, 0.), shoot < end and path[end][5] > path[shoot][5]


def examples(archive):
    """Split whole games before fitting, keeping all frozen matches separate."""
    with ZipFile(archive) as source:
        hashes = json.loads(source.read("sha256.json"))

        def read(name):
            raw = source.read(name)
            if sha256(raw).hexdigest() != hashes[name]:
                raise ValueError(f"Changed archive member {name}")
            return json.loads(raw)

        # The manifest covers numbered files. Cross-check the separate index
        # against its per-match checkpoint hashes and physical results.
        workers = json.loads(source.read("verified.json"))["workers"]
        for worker, run in workers.items():
            for row in run["rows"]:
                key = f"{worker}/{row['index']:04d}"
                result = read(key+"_result.json")
                robots = read(key+"_paths.json")
                if (hashes[key+"_team.pt"] != row["checkpoint"]
                        or result["layout"] != "official" or result["elapsed_s"] != 159.9
                        or result["sensor"] != sum(row["verified"])
                        or result["verified"] != row["verified"]
                        or result["explore"] != (not row["eval"]) or len(robots) != 3
                        or any(len(r["path"]) != 1599 for r in robots)):
                    raise ValueError(f"Unverified match {key}")
                mode = "frozen" if row["eval"] else (
                    "ppo_validation" if row["index"] >= 235 else "ppo_fit")
                yield mode, [x for robot in robots for x in exit_examples(robot, result["parity"])]


def _design(rows):
    seconds, fired = np.asarray(rows, dtype=float).T
    return np.column_stack([np.ones_like(seconds), np.log1p(seconds)]), fired


def fit(rows):
    """Logistic regression on log(1 + remaining safe feed seconds)."""
    x, y = _design(rows)
    weights = np.zeros(2)
    for _ in range(30):
        p = 1 / (1 + np.exp(-(x @ weights)))
        information = (x.T * (p*(1-p))) @ x
        step = np.linalg.solve(information, x.T @ (y-p))
        weights += step
        if np.max(np.abs(step)) < 1e-9:
            return weights
    raise ValueError("Timing fit failed to converge")


def report(archive):
    matches, rows = Counter(), defaultdict(list)
    for mode, game in examples(archive):
        matches[mode] += 1
        rows[mode].extend(game)
    weights = fit(rows["ppo_fit"])
    baseline = np.mean([shot for _, shot in rows["ppo_fit"]])
    scores = {}
    for mode, data in rows.items():
        x, y = _design(data)
        p = 1 / (1 + np.exp(-(x @ weights)))
        scores[mode] = dict(matches=matches[mode], exits=len(y), firing=int(y.sum()),
                            brier=float(np.mean((p-y)**2)),
                            constant_brier=float(np.mean((baseline-y)**2)))
    return dict(launch_logit=weights.tolist(), scores=scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    print(json.dumps(report(parser.parse_args().archive), indent=2))
