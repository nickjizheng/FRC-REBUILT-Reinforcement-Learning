"""Read-only audit of complete decision tapes. No simulator or optimizer imports.

Example from the repository root::

    python scripts/rl/audit_match_credit.py --results RUN/results --old OLD_RUN \
        --out RUN/credit.json --rows RUN/decisions.jsonl

One JSON per completed batch includes seed, source, action_mode, split and
episodes. Each episode has slot, layout, path, verified and ordered decisions.
Each decision records tick, kind, value and dt plus the Tape interval reward
in native points, already discounted within the interval. Public features
and same-frame shadow values enable additional diagnostics. Motion labels,
head identity and later scores never enter the held-out regression.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from itertools import groupby
import json
import math
from pathlib import Path

import numpy as np


# Intentionally independent of the training implementation. test_match_credit
# checks the convention and its arithmetic against the actual torch code.
GAMMA = .9985
LAMBDA = .985
LONG = ("leave", "intent")
KINDS = {"collect", "opening", "outbound", "return", "escape", "leave", "intent",
         "fire", "turn_early", "pickup_retry", "return_retry"}


def _compute(events, mode="original", *, bootstrap=None):
    """Reconstruct elapsed-time GAE and decompose the one-step TD error."""
    if not events or mode not in {"original", "next_exit", "shared"}:
        raise ValueError("Expected decisions and an original, shared or next_exit estimator")
    ticks = [e["tick"] for e in events]
    dt = [e["dt"] for e in events]
    if (any(type(t) is not int or t < 0 for t in ticks + dt)
            or any(t + d != u for t, d, u in zip(ticks, dt, ticks[1:]))
            or any(e["kind"] not in KINDS for e in events)):
        raise ValueError("Missing or invalid decision interval or head")
    values = np.array([e["shared_value" if mode == "shared" else "value"] for e in events],
                      dtype=np.float32)
    rewards = np.array([e["reward"] for e in events], dtype=np.float32) / np.float32(100.)
    if (not np.isfinite(values).all() or not np.isfinite(rewards).all()
            or bootstrap is not None and not math.isfinite(bootstrap)):
        raise ValueError("Nonfinite decision tape")
    if mode == "shared" and any(t == u and v != w for t, u, v, w in
                                 zip(ticks, ticks[1:], values, values[1:])):
        raise ValueError("Shared critic requires one pre-action value per tick")

    # A truncated practice episode explicitly provides its next V. A
    # simulator failure must never be passed here as a truncated practice.
    after = np.float32(0 if bootstrap is None else bootstrap)
    next_values = np.append(values[1:], after)
    discount = np.array([GAMMA**d for d in dt], np.float32)
    decay = np.array([GAMMA**d * LAMBDA**d for d in dt], np.float32)
    if bootstrap is None:
        discount[-1] = decay[-1] = 0.
    td = rewards + discount * next_values - values
    # TD = reward + next-value change + discount drift. Keep terminal
    # transitions distinct, as their entire baseline is subtracted.
    jump = discount * (next_values - values)
    drift = (discount - 1.) * values
    tail = np.zeros_like(values)
    reward_gae = np.empty_like(values)
    mc = np.empty_like(values)
    exit_est = np.empty_like(values)
    trace = reward_trace = np.float32(0)
    later = next_exit = after
    for i in reversed(range(len(events))):
        tail[i] = decay[i] * trace
        trace = td[i] + tail[i]  # Continue GAE across even the MC-trained heads.
        reward_gae[i] = reward_trace = rewards[i] + decay[i] * reward_trace
        mc[i] = later = rewards[i] + discount[i] * later
        if events[i]["kind"] == "outbound":
            next_exit = values[i]
        else:
            next_exit = rewards[i] + discount[i] * next_exit
        exit_est[i] = next_exit

    raw = td + tail
    target = raw + values
    long = np.array([e["kind"] in LONG for e in events])
    target[long] = (exit_est if mode == "next_exit" else mc)[long]
    raw[long] = target[long] - values[long]
    return dict(value=values, next_value=next_values, discount=discount, reward=rewards,
                jump=jump, drift=drift, td=td, tail=tail, mc=mc, raw=raw, target=target,
                reward_gae=reward_gae, value_gae=(td+tail)-reward_gae,
                mc_advantage=mc-values, bootstrap_error=target-mc,
                mc_adjustment=raw-(td+tail), exit_raw=exit_est-values)


def value_targets(events: list[dict], mode: str, *, bootstrap=None) -> tuple[np.ndarray, np.ndarray]:
    """One slot. Return unnormalized advantages and critic targets."""
    stats = _compute(events, mode, bootstrap=bootstrap)
    return stats["raw"], stats["target"]


def _normalize(raw):
    std = raw.std()
    return ((raw-raw.mean()) / std if std > 1.e-6
            else raw / max(np.abs(raw).mean(), 1.))


def _movement(path, t):
    """Displacement is a response measurement, not causal proof or reward."""
    here = path[t]
    window = path[t:t+16]
    distance = max(math.hypot(row[2]-here[2], row[3]-here[3]) for row in window)
    label = "short" if len(window) < 16 else "moved" if distance >= .30 else "stationary"
    return dict(outcome=label, max_distance_15=distance, observed_ticks=len(window)-1,
                net_gain_15=max(row[4] for row in window)-here[4],
                later_goals=path[-1][6]-here[6])


def _one_field(episode, mode):
    events = episode["decisions"]
    path = episode.get("path")
    if path is not None and (
            not path or not events or any(row[0] != i for i, row in enumerate(path))
            or events[-1]["tick"] + events[-1]["dt"] != len(path)-1
            or path[-1][6] != episode["verified"]
            or any(row[6] > row[5] or row[6] < 0 for row in path)):
        raise ValueError("Path, decision horizon or physical score mismatch")
    stats = _compute(events, mode)
    # Re-evaluate a whole unchanged tape with all escape baselines replaced
    # by same-frame predictions of the return critic. This also changes the
    # credit received before each escape. No policy is executed in this test.
    shadow = None
    def on_return(e):
        phase = path[e["tick"]][1] if path else e.get("phase")
        return e["kind"] == "escape" and phase == "return"
    escapes = [e for e in events if on_return(e)]
    if mode == "original" and escapes and all(e.get("other_value") is not None for e in escapes):
        alternate = [dict(e, value=e["other_value"]) if on_return(e) else e for e in events]
        shadow = _compute(alternate)["raw"]
    records = []
    for i, e in enumerate(events):
        kind = e["kind"]
        t = e["tick"]
        phase = path[t][1] if path else e.get("phase")
        next_kind = events[i+1]["kind"] if i+1 < len(events) else "terminal"
        row = dict(slot=episode["slot"], layout=episode.get("layout"), tick=t, phase=phase,
                   dt=e["dt"], kind=kind, transition=f"{kind}->{next_kind}",
                   **{k: float(v[i]) for k, v in stats.items()})
        if kind not in LONG:
            del row["exit_raw"]
        if kind == "leave":
            row["depart"] = e.get("action") == 1
        if shadow is not None:
            row["canonical_raw"] = float(shadow[i])
        if kind == "escape":
            if path:
                row.update(_movement(path, t))
                if phase == "return":
                    row["arrived"] = next((p[1] == "shoot" for p in path[t+1:]
                                           if p[1] != "return"), False)
            if shadow is not None and phase == "return":
                row["canonical_value"] = float(e["other_value"])
                row["canonical_mae"] = abs(e["other_value"] - row["mc"])
                row["single_swap_raw"] = row["raw"] + e["value"] - e["other_value"]
            if "canonical_value" in row and e.get("other_value_same_vector") is not None:
                # Difference in *values*, positive when the return head
                # predicts more. Values use the same instant and weights.
                row["head_gap"] = e["other_value_same_vector"] - e["value"]
                row["vector_gap"] = e["other_value"] - e["other_value_same_vector"]
        records.append(row)
    return records


def _records(episodes, mode="original"):
    if not episodes or len({f["slot"] for f in episodes}) != len(episodes):
        raise ValueError("Expected one complete trajectory per slot")
    records = [r for field in episodes for r in _one_field(field, mode)]
    # Exactly one normalization per complete batch across both fields.
    for source, dest in (("raw", "normalized"), ("canonical_raw", "canonical_normalized")):
        if source == "canonical_raw" and not any(source in r for r in records):
            continue
        x = np.array([r.get(source, r["raw"]) for r in records], np.float32)
        for row, z in zip(records, _normalize(x)):
            row[dest] = float(z)
    return records

def _summary(rows):
    # Means are over decisions. Per-episode and per-seed rows are retained
    # so hundreds of actions in one long jam are not independent victories.
    if not rows:
        return {"count": 0}
    def values(name):
        return np.array([r[name] for r in rows if name in r], dtype=float)

    means = {}
    for key in ("value", "next_value", "discount", "reward", "jump", "drift",
                "td", "tail", "reward_gae", "value_gae", "mc_adjustment", "raw", "normalized", "mc",
                "mc_advantage", "bootstrap_error",
                "exit_raw", "canonical_raw", "canonical_normalized",
                "single_swap_raw", "canonical_value", "canonical_mae", "head_gap",
                "vector_gap", "max_distance_15", "net_gain_15", "later_goals", "arrived"):
        a = values(key)
        if len(a):
            means[key] = float(a.mean())
            if len(a) != len(rows):
                means[key+"_count"] = len(a)
    for key in ("raw", "normalized", "canonical_raw", "canonical_normalized", "single_swap_raw"):
        a = values(key)
        if len(a):
            means[key+"_positive"] = int((a > 0).sum())
    error = values("value") - values("mc")
    return dict(count=len(rows), ticks=sum(r["dt"] for r in rows),
                positive_vs_nonpositive_mc=int(((values("raw") > 0) & (error >= 0)).sum()),
                bias=float(error.mean()), mae=float(np.abs(error).mean()),
                rmse=float(np.sqrt(np.mean(error**2))), **means)


def _by(rows, name):
    groups = defaultdict(list)
    for row in rows:
        if row.get(name) is not None:
            groups[str(row[name])].append(row)
    return {k: _summary(v) for k, v in sorted(groups.items())}


def _suite(rows):
    return dict(total=_summary(rows), heads=_by(rows, "kind"),
                transitions=_by(rows, "transition"),
                switches=_summary([r for r in rows if r["transition"].endswith("->escape")]),
                escape_outcomes=_by(rows, "outcome"),
                escapes_by_phase=_by([r for r in rows if r["kind"] == "escape"], "phase"),
                return_escapes=_by([r for r in rows if r["phase"] == "return"], "outcome"),
                departures=_summary([r for r in rows if r.get("depart")]))


def audit_credit(episodes: list[dict]) -> dict:
    """One batch with an independently bootstrapped trajectory per field."""
    rows = _records(episodes)
    return dict(**_suite(rows), fields=[
        dict(slot=f["slot"], **_suite([r for r in rows if r["slot"] == f["slot"]]))
        for f in episodes])


def _features(events):
    # Only the scrubbed 30-D observation is eligible. In particular, never
    # use diagnostics, path, current action, teacher commands or the decision
    # vector that can already contain an earlier sample from the same tick.
    a = np.asarray([e["public"] for e in events], dtype=np.float64)
    if a.shape != (len(events), 30) or not np.isfinite(a).all() or np.any(a[:, 27:29] != 0):
        raise ValueError("Expected scrubbed public observation")
    for i in range(1, len(events)):
        if events[i]["tick"] == events[i-1]["tick"] and not np.array_equal(a[i], a[i-1]):
            raise ValueError("Inconsistent public observations for simultaneous decisions")
    return a


def _paired_errors(original, shared):
    """Compare on the same actions without pooling ticks from different seeds."""
    slices = {k: [] for k in ("return_escapes", "before_escape", "other_escapes",
                               "ordinary_return", "ordinary_other")}
    for a, b in zip(original, shared, strict=True):
        if a["kind"] == "escape":
            key = "return_escapes" if a["phase"] == "return" else "other_escapes"
        elif a["transition"].endswith("->escape"):
            key = "before_escape"
        else:
            key = "ordinary_return" if a["kind"] == "return" else "ordinary_other"
        slices[key].append((a["value"] - a["mc"], b["value"] - b["mc"]))

    result = {}
    for key, pairs in slices.items():
        metrics = result[key] = {"count": len(pairs)}
        if pairs:
            old, alt = np.asarray(pairs).T
            metrics.update(original_bias=float(old.mean()), shared_bias=float(alt.mean()),
                           original_mae=float(np.abs(old).mean()), shared_mae=float(np.abs(alt).mean()),
                           mae_change=float((np.abs(alt)-np.abs(old)).mean()))
    return result


def _shared_probe(train, dev, dev_rows):
    """Simple shared baseline fitted only on train seeds, no identity or head inputs."""
    if not train:
        return {"status": "missing_train"}
    if not dev:
        return {"status": "missing_dev"}
    if any("public" not in e for batch in train + dev
           for ep in batch["episodes"] for e in ep["decisions"]):
        return {"status": "missing_public"}

    x, y, weight = [], [], []
    for batch in train:
        for ep in batch["episodes"]:
            events = ep["decisions"]
            # Each physical decision tick enters once. Weight each training
            # field equally, regardless of whether commands were held.
            first = np.r_[True, np.diff([e["tick"] for e in events]) != 0]
            x.append(_features(events)[first])
            y.append(_compute(events)["mc"][first])
            weight.append(np.full(first.sum(), 1./first.sum()))
    x, y, w = map(np.concatenate, (x, y, weight))
    w /= w.sum()
    mean = w @ x
    scale = np.sqrt(w @ ((x - mean)**2))
    scale[scale < 1.e-6] = 1.
    z = (x - mean) / scale
    intercept = float(w @ y)
    # Fixed regularization before seeing any dev outcome.
    ridge = .01
    beta = np.linalg.solve((z.T * w) @ z + ridge*np.eye(z.shape[1]),
                           (z.T * w) @ (y - intercept))
    predictions, seeds, paired_errors = [], [], []
    for batch in dev:
        fields = []
        for ep in batch["episodes"]:
            events = ep["decisions"]
            v = intercept + ((_features(events) - mean) / scale) @ beta
            fields.append(dict(ep, decisions=[dict(e, shared_value=float(t))
                                             for e, t in zip(events, v)]))
        rows = _records(fields, "shared")
        predictions.extend(rows)
        paired_errors.append(dict(seed=batch["seed"],
                                  **_paired_errors(dev_rows[batch["seed"]], rows)))
        seeds.append(dict(seed=batch["seed"], heads=_by(rows, "kind"),
                          escape_outcomes=_by(rows, "outcome")))
    return dict(status="held_out", train_seeds=len(train), dev_seeds=len(dev),
                train_ticks=len(y), ridge=ridge, by_seed=seeds, paired_errors=paired_errors,
                **_suite(predictions))


def _check_reference(batch, rows):
    """Fail closed if independent NumPy arithmetic differs from producer torch."""
    for field, expected in zip(batch["episodes"], batch["motion_credit"], strict=True):
        motion = [r for r in rows if r["slot"] == field["slot"]
                  and r["kind"] in ("return", "escape")]
        actual = _by(motion, "kind")
        if actual.keys() != expected.keys():
            raise ValueError("Missing motion_credit head")
        for k, v in actual.items():
            ref = expected[k]
            if (ref["samples"] != v["count"] or ref["ticks"] != v["ticks"]
                    or not math.isclose(ref["raw_mean"], v["raw"], abs_tol=1e-5, rel_tol=1e-5)
                    or not math.isclose(ref["ppo_mean"], v["normalized"], abs_tol=1e-5, rel_tol=1e-5)
                    or round(ref["positive_fraction"]*v["count"]) != v["normalized_positive"]):
                raise ValueError(f"Mismatch in reproduced motion_credit {k} seed {batch['seed']}")


def compare_batches(batches, rows_file=None):
    """Never combine exploratory and deterministic tapes or different checkpoints."""
    groups, split_by_seed, seen, digests = defaultdict(list), {}, set(), {}
    validated = 0
    for b in batches:
        key = (b["source"], b["action_mode"])
        seed, split = b["seed"], b["split"]
        if (split not in ("train", "dev") or key[1] not in ("sample", "mean")
                or split_by_seed.setdefault(seed, (split, key[1])) != (split, key[1])):
            raise ValueError("Conflicting or unknown whole-seed partition")
        if (digests.setdefault(key[0], b.get("sha256")) != b.get("sha256")
                or b.get("training") or len(b["episodes"]) != 2
                or any(e.get("reason", "horizon") != "horizon" for e in b["episodes"])):
            raise ValueError("Only complete frozen diagnostic pairs with matching checkpoint hashes")
        if (*key, seed) in seen:
            raise ValueError("duplicate successful seed for checkpoint and mode")
        seen.add((*key, seed))
        groups[key].append(b)
    result = []
    for (source, mode), group in sorted(groups.items()):
        data = sorted(group, key=lambda b: b["seed"])
        subsets = defaultdict(list)
        splits, dev_rows = {}, {}
        for split, block in groupby(sorted(data, key=lambda b: b["split"]), key=lambda b: b["split"]):
            rows, per_field = [], []
            for b in block:
                subsets[split].append(b)
                batch_rows = _records(b["episodes"])
                if split == "dev":
                    dev_rows[b["seed"]] = batch_rows
                if "motion_credit" in b:
                    _check_reference(b, batch_rows)
                    validated += 1
                if rows_file is not None:
                    for r in batch_rows:
                        out = dict(source=source, action_mode=mode, seed=b["seed"], split=split, **r)
                        rows_file.write(json.dumps(out, allow_nan=False)+"\n")
                rows.extend(batch_rows)
                for f in b["episodes"]:
                    slot = f["slot"]
                    items = [r for r in batch_rows if r["slot"] == slot]
                    per_field.append(dict(seed=b["seed"], slot=slot, layout=f["layout"],
                                          goals=f["verified"], heads=_by(items, "kind"),
                                          escape_outcomes=_by(items, "outcome")))
            splits[split] = dict(fields=per_field, **_suite(rows))
        result.append(dict(source=source, sha256=digests[source], action_mode=mode, splits=splits,
                           shared_probe=_shared_probe(subsets["train"], subsets["dev"], dev_rows)))
    return {"validated_batches": validated, "groups": result}


def failed_return_credit(ep, path, stats):
    """Identify the mean value contribution in an uninterrupted failed return.

    Only for old runs with time cost as the sole remaining term. Recover the
    holding times from recorded commands and reconcile all sample and tick
    counts. Linearity then identifies the total contribution from estimated
    values, without fabricating old images or estimating any missing V(s).
    """
    start = next(e["t"] for e in ep["events"] if e.get("phase") == "return")
    end = len(path)-1
    costs = ep["components"]
    if (ep["reason"] != "horizon" or ep["shots"] or ep["verified"]
            or set(costs) - {"time", "goals", "miss", "lost", "home", "pickup"}
            or any(costs[k] != 0 for k in ("goals", "miss", "lost", "home"))
            or not math.isclose(costs["time"], -.01*end)
            or any(row[1] != "return" for row in path[start:])):
        raise ValueError("Expected uninterrupted failed return with time cost only")
    escapes = {e["t"]: e for e in ep["events"] if e.get("kind") == "escape"}
    intervals = []
    t = start
    while t < end:
        dt, kind = 1, "return"
        if t in escapes:
            kind = "escape"
            command = path[t][7:10]
            if not np.allclose(command, escapes[t]["action"], rtol=0., atol=.000051):
                raise ValueError("Wrong escape action at recorded tick")
            while dt < 15 and t+dt < end and path[t+dt][7:10] == command:
                dt += 1
        # Each reward between decisions has already accrued its internal
        # gamma in Tape.credit. Lambda acts once per elapsed interval.
        reward = -.01 * (1.-GAMMA**dt)/(1.-GAMMA)
        intervals.append(dict(kind=kind, tick=t, dt=dt, value=0., reward=reward))
        t += dt
    estimates = _compute(intervals)
    result = {}
    for kind in ("return", "escape"):
        ref = stats[kind]
        idx = [i for i, e in enumerate(intervals) if e["kind"] == kind]
        if (not idx or ref["samples"] != len(idx)
                or ref["ticks"] != sum(intervals[i]["dt"] for i in idx)):
            raise ValueError("Cannot match archived intervals for " + kind)
        paid = float(estimates["reward_gae"][idx].mean())
        result[kind] = dict(count=len(idx), ticks=ref["ticks"], raw=ref["raw_mean"],
                            mc=float(estimates["mc"][idx].mean()),
                            reward_gae=paid, value_gae=ref["raw_mean"]-paid)
    return result


def historical(run):
    """Archived tapes have only aggregate sign counts. No individual sign inference."""
    results = []
    for name, slot in (("0086_train", 0), ("0087_train", 1)):
        source = run / (name + ".json")
        doc = json.loads(source.read_text(encoding="utf8"))
        credit = doc["summary"]["ppo"]["motion_credit"][slot]
        stats = credit["escape"]
        ep = doc["episodes"][slot]
        items = [_movement(doc["paths"][slot], e["t"]) for e in ep["events"]
                 if e.get("kind") == "escape"]
        if len(items) != stats["samples"]:
            raise ValueError("Unmatched historical motion samples")
        results.append(dict(source=name, slot=slot, layout=ep["layout"], goals=ep["verified"],
                            failed_return=failed_return_credit(ep, doc["paths"][slot], credit),
                            count=len(items), positive=round(stats["positive_fraction"]*len(items)),
                            mean_normalized=stats["ppo_mean"], mean_raw=stats["raw_mean"],
                            reached_30cm=sum(r["max_distance_15"] >= .30 for r in items),
                            short=sum(r["outcome"] == "short" for r in items)))
    return results


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, help="Directory of completed diagnostic tapes")
    p.add_argument("--old", type=Path, help="Optional original run with 0086 and 0087 JSON")
    p.add_argument("--out", type=Path, help="JSON report outside results (default stdout)")
    p.add_argument("--rows", type=Path, help="Optional detailed decision JSONL")
    args = p.parse_args(argv)
    if not (args.results or args.old):
        p.error("Specify --results or --old")
    paths = sorted(args.results.glob("*.json")) if args.results else []
    if args.old:
        data = historical(args.old)
    if args.rows and args.out and args.rows.resolve() == args.out.resolve():
        p.error("Rows and summary need separate output paths")
    for f in (args.rows, args.out):
        if f and ((args.old and f.resolve().is_relative_to(args.old.resolve()))
                  or (args.results and f.resolve().is_relative_to(args.results.resolve())
                      and f.suffix.lower() == ".json")):
            p.error("Cannot write to historical evidence or add JSON to the result set")
    batches = [json.loads(f.read_text(encoding="utf8")) for f in paths]
    if args.rows:
        with args.rows.open("w", encoding="utf8") as stream:
            report = compare_batches(batches, stream)
    else:
        report = compare_batches(batches)
    if args.old:
        report["historical"] = data
    report["notes"] = [
        "Raw and normalized advantages are replayed from frozen actions. No policy "
        "optimizer ran and there is no post-update clipping statistic.",
        "Values, discounted returns (mc), rewards and raw advantages use training units "
        "(interval points / 100). Bias = predicted value minus mc. Means weight decisions.",
        "For each action, raw = reward + jump + drift + tail + mc_adjustment "
        "= reward_gae + value_gae + mc_adjustment. "
        "The last term is used only for intent/leave. exit_raw uses a next-exit bootstrap.",
        "raw = mc_advantage + bootstrap_error. positive_vs_nonpositive_mc counts positive "
        "raw advantages when the observed full return did not exceed the predicted value.",
        "canonical_raw replaces return-phase escape values with same-frame return predictions. "
        "single_swap_raw changes only the current escape prediction. head_gap isolates "
        "the return head on the original vector, vector_gap the input change.",
        "The shared probe is a train-only public-state ridge baseline evaluated on dev, "
        "with the same GAE and normalization rules. It is not a policy comparison.",
        "Motion in 15 ticks can include later actions. Short windows are censored. "
        "Multiple escapes in one jam are correlated. Scores count future goals, not causation.",
    ]
    text = json.dumps(report, indent=2, allow_nan=False)
    if args.out:
        args.out.write_text(text+"\n", encoding="utf8")
    else:
        print(text)


if __name__ == "__main__":
    main()
