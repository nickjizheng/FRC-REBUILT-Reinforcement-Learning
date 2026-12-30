"""Read a spatial training directory without importing Isaac or loading weights.

Run python scripts/rl/monitor_spatial.py <run>. Health describes file freshness,
not process liveness or the validity of model tensors. ETA uses the last ten
completed updates, including both simulation and optimization time.
"""
from __future__ import annotations

import argparse
from collections import Counter, deque
import json
import math
from pathlib import Path
import statistics
import time


def _bad_number(token):
    raise ValueError(f"Nonfinite metric {token}")


def _collection_stats(rows):
    held = sorted(e["new_held"] for e in rows)
    count = len(held)
    reached = sum(n >= 15 for n in held)
    # A spill after a successful pickup is different from never finding fuel.
    missed = sum(e.get("first_pickup_s") is None and not e.get("peak_new_held")
                 and e["new_held"] == 0 for e in rows)
    p10 = None
    if count:
        # Linear interpolation, including for small evaluation batches.
        index, tenths = divmod(count - 1, 10)
        p10 = held[index]
        if tenths:
            p10 += (held[index + 1] - held[index]) * tenths / 10
    worst = held[:math.ceil(count / 10)]
    return dict(
        trials=count, zero_pickups=missed, reached_15=reached,
        rate_15=round(reached / count, 4) if count else None,
        mean_new_held=round(statistics.fmean(held), 3) if count else None,
        median_new_held=statistics.median(held) if count else None,
        p10_new_held=p10,
        worst_10pct_mean_new_held=round(statistics.fmean(worst), 3) if count else None,
    )


def collection_summary(events):
    """Summarize healthy collection terminals, including empty and timed-out trials.

    The 15-ball rate counts balls still held at the end. For the lower tail
    we average the smallest ceil(N/10) counts, so ten trials give the minimum.
    """
    rows = [e for e in events if e.get("new_held") is not None
            and e.get("terminal_reason") != "unhealthy"]
    groups = {}
    for event in rows:
        layout = event.get("fuel_layout")
        if isinstance(layout, str):
            groups.setdefault(layout, []).append(event)
    return dict(**_collection_stats(rows),
                by_layout={k: _collection_stats(v) for k, v in groups.items()})


def _window(rows, *, sustained=False):
    healthy = [e for e in rows if e.get("terminal_reason") != "unhealthy"]
    reasons = Counter(e.get("terminal_reason", "unknown") for e in healthy)

    def success(event):
        if sustained:
            return (event.get("new_held") or 0) >= 15
        return event.get("terminal_reason") == "skill_success"

    layouts = {}
    for e in healthy:
        if isinstance(e.get("fuel_layout"), str):
            counts = layouts.setdefault(e["fuel_layout"], {"trials": 0, "successes": 0})
            counts["trials"] += 1
            counts["successes"] += int(success(e))

    def mean(key):
        values = [e[key] for e in healthy if e.get(key) is not None]
        return round(statistics.fmean(values), 3) if values else None

    return dict(
        healthy=len(healthy), unhealthy=len(rows) - len(healthy),
        successes=sum(map(success, healthy)), reasons=dict(reasons),
        cleared=sum(e.get("cleared_trench") is True for e in healthy),
        picked_up=sum(e.get("first_pickup_s") is not None for e in healthy),
        mean_clear_s=mean("clear_s"), mean_first_pickup_s=mean("first_pickup_s"),
        mean_new_held=mean("new_held"), mean_peak_new_held=mean("peak_new_held"),
        mean_side_wall_s=mean("side_wall_s"), by_layout=layouts,
        mean_score=mean("scored"), collection=collection_summary(healthy),
    )


def _stat(path):
    try:
        return path.stat()
    except FileNotFoundError:
        return None


def summarize(run: Path, *, now=None):
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8-sig"))
    if cfg.get("mode", "train") != "train":
        raise ValueError("Expected a training run")
    batch = int(cfg["steps"]) * int(cfg["num_envs"])
    updates = int(cfg["updates"])
    cadence = int(cfg.get("save_every", 5))
    if min(batch, updates, cadence) <= 0:
        raise ValueError("Training dimensions must be positive")

    metrics = run / "metrics.jsonl"
    start = offset = trained = update = latest = episodes = bad = 0
    partial = False
    window = deque(maxlen=100)
    durations = deque(maxlen=10)
    robots = []
    if metrics.exists():
        with metrics.open("rb") as f:
            for line in f:
                if not line.endswith(b"\n"):
                    partial = True  # writer may be midway through a UTF-8 character
                    break
                try:
                    row = json.loads(line, parse_constant=_bad_number)
                    if not isinstance(row, dict):
                        raise ValueError("Expected an object")
                    step = int(row.get("step", 0))
                    if "updates" in row:  # counters restored at process start
                        start, offset = int(row["steps"]), int(row["updates"])
                        trained, update = start, offset
                    elif "update" in row:
                        duration = float(row.get("rollout_s", 0)) + float(row.get("learn_s", 0))
                        if not duration and row.get("steps_per_s", 0) > 0:
                            duration = batch / row["steps_per_s"]
                        trained, update = int(row["steps"]), int(row["update"])
                        robots = row.get("robots", [])
                        if duration > 0 and math.isfinite(duration):
                            durations.append(duration)
                    elif isinstance(row.get("episode"), dict):
                        event = row["episode"]
                        for key in ("clear_s", "first_pickup_s", "new_held", "peak_new_held",
                                    "side_wall_s", "scored"):
                            if event.get(key) is not None and not math.isfinite(event[key]):
                                raise ValueError(key)
                        if not isinstance(event.get("terminal_reason", "unknown"), str):
                            raise ValueError("Expected a terminal reason")
                        window.append(event)
                        episodes += 1
                    latest = max(latest, trained, step)
                except (KeyError, ValueError, TypeError, OverflowError):
                    bad += 1

    now = time.time() if now is None else now
    log, saved = _stat(metrics), _stat(run / "latest.pt")
    log_age = max(0, int(now - log.st_mtime)) if log else None
    save_age = max(0, int(now - saved.st_mtime)) if saved else None
    target = start + batch * updates
    done = trained >= target
    duration = statistics.fmean(durations) if durations else 0.
    speed = batch / duration if duration else None
    checkpoint = "present"
    if not saved:
        checkpoint = "missing" if done or update - offset >= cadence else "not_due"
    elif not saved.st_size:
        checkpoint = "empty"
    elif done and log and saved.st_mtime < log.st_mtime:
        checkpoint = "behind_final_update"
    elif not done and save_age > max(900, 3 * cadence * duration):
        checkpoint = "stale"

    history = list(window)
    sustained = cfg.get("stage") == "sustained_collect"
    recent = _window(history[-10:], sustained=sustained)
    if not done and log_age is not None and log_age > max(900, 4 * duration):
        health = "stale"
    elif bad or recent["unhealthy"] or checkpoint not in ("present", "not_due"):
        health = "attention"
    elif done:
        health = "at_target"
    else:
        health = "recent" if log and log.st_size else "waiting"
    return dict(
        stage=cfg.get("stage"), health=health, metrics_age_s=log_age,
        checkpoint=checkpoint, checkpoint_age_s=save_age, partial_tail=partial, bad_rows=bad,
        latest_step=latest, trained_steps=trained, target_steps=target,
        update=update, target_update=offset + updates,
        steps_per_s=round(speed, 4) if speed else None,
        eta_s=0 if done else round((target - trained) / speed) if speed else None,
        robots=robots, episodes=episodes, recent_10=recent,
        prior_10=_window(history[-20:-10], sustained=sustained),
        recent_100_collection=collection_summary(history),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args(argv)
    try:
        print(json.dumps(summarize(args.run), indent=2, allow_nan=False))
    except (OSError, KeyError, ValueError, TypeError) as exc:
        parser.error(f"Cannot summarize {args.run}: {exc}")


if __name__ == "__main__":
    main()
