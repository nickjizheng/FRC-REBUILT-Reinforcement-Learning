"""Read committed match results without loading the trainer, Torch or Isaac."""
from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re


@lru_cache(maxsize=128)
def _artifact(path, mtime_ns, size):
    # Replay files include full trajectories. Retain only the summary.
    if path.suffix == ".pt":
        return sha256(path.read_bytes()).hexdigest()
    doc = json.loads(path.read_bytes())
    return doc.get("summary", doc)


def _read(path):
    try:
        stat = path.stat()
        return _artifact(path, stat.st_mtime_ns, stat.st_size)
    except (OSError, ValueError, AttributeError):
        return None


def _source(run, records, ref):
    """A reference must point to an actual training row and immutable file."""
    if not isinstance(ref, dict):
        return None
    name = ref.get("source")
    if (isinstance(name, str) and name in records and records[name]["kind"] == "train"
            and ref.get("sha256") and _read(run/(name+".pt")) == ref["sha256"]):
        return name
    return None


def _scores(record):
    if record.get("stage") != "match" or record.get("trials") != 2:
        return None
    try:
        a, b = record["official"], record["random"]
        scores = dict(official=a["verified"], random=b["verified"], shots=record["shots"],
                      cycles=record["cycles"], returns=record["returns"], departures=record["handoffs"])
        if (a["trials"] == b["trials"] == 1
                and all(type(n) is int and n >= 0 for n in scores.values())
                and a["verified"] + b["verified"] == record["verified"] <= record["shots"]):
            return scores
    except (KeyError, TypeError):
        return None
    return None


def _records(run):
    try:
        lines = (run/"metrics.jsonl").read_bytes().splitlines()
    except OSError:
        return
    for line in lines:
        try:
            r = json.loads(line)
            if (r["kind"] in ("train", "control", "candidate")
                    and re.fullmatch(r"[0-9]{4}_" + r["kind"], r["label"])
                    and all(type(r[k]) is int for k in ("block", "updates", "seed", "trials"))
                    and isfinite(r["seconds"]) and isinstance(r.get("pace", ""), str)
                    and isinstance(r.get("ppo", {}), dict)
                    and (r["stage"] != "match" or r["trials"] != 2 or _scores(r))):
                yield r
        except (KeyError, TypeError, ValueError):
            continue


def _replays(run, records, candidates):
    """Accept only replays for the matching held-out seed and simulation setup."""
    audit = run.with_name(run.name+"-audit")
    for folder in audit.glob("historical_eval*"):
        request = folder/"compare.json"
        spec = _read(request if request.is_file() else folder/"compare.paused.json")
        name = _source(run, records, spec)
        if not name:
            continue
        block = spec.get("block")
        for candidate in candidates.get(block, ()):
            label = candidate["label"]
            rec = _read(folder/(label+".json"))
            if not isinstance(rec, dict) or rec.get("kind") != "historical_eval":
                continue
            keys = ("stage", "seed", "trials", "assisted", "physics_threads", "physx_dispatcher", "ticks")
            if (rec.get("paired_with") == label and rec.get("source") == name
                    and rec.get("sha256") == spec["sha256"]
                    and all(rec.get(key) == candidate.get(key) for key in keys)):
                yield block, name, rec


def _comparisons(run, records):
    groups = defaultdict(dict)
    candidates = defaultdict(list)
    last_training = {}
    training_seeds = {r["seed"] for r in records.values() if r["kind"] == "train"}

    def add(block, source, record):
        if (not source or record["seed"] in training_seeds
                or records[source].get("pace") != record.get("pace")
                or not re.fullmatch(r"neural_return_v[0-9]+", record.get("pace", ""))):
            return
        if scores := _scores(record):
            groups[block, source][record["seed"]] = scores

    for r in records.values():
        block = r["block"]
        if block < 5 or r.get("assisted") or r["stage"] != "match":
            continue
        if r["kind"] == "train":
            last_training[block] = r["label"]
        elif pair := r.get("neural_pair"):
            side = "reference" if r["kind"] == "control" else "candidate"
            add(block, _source(run, records, pair.get(side)), r)
        elif r["kind"] == "candidate":
            # The first neural comparison used separate, frozen replays.
            candidates[block].append(r)
            add(block, last_training.get(block), r)
    for block, source, rec in _replays(run, records, candidates):
        add(block, source, rec)

    result = []
    for (block, source), by_seed in sorted(groups.items(), reverse=True):
        values = by_seed.values()
        result.append(dict(block=block, checkpoint=source[:4],
                           version=records[source]["pace"].split("_")[-1].upper(),
                           official=[s["official"] for s in values],
                           random=[s["random"] for s in values],
                           complete=len(values) == 2,
                           **{k: sum(s[k] for s in values)
                              for k in ("shots", "cycles", "returns", "departures")}))
        if records[source].get("shift_trial") == 1:
            result[-1]["strategy"] = True
    return result


def history(run: Path) -> dict:
    """Each row describes one committed batch. Replays only enter comparisons."""
    records = {rec["label"]: rec for rec in _records(run)}
    rows, base = [], None
    for r in records.values():
        restart = r.get("training_restart", {})
        winner = r.get("comparison", {}).get("neural_winner")
        if winner or "neural_selection" in restart:
            source = _source(run, records, winner or restart)
            base = source[:4] if source else None
        if scores := _scores(r):
            rows.append(dict(id=r["label"][:4], block=r["block"], kind=r["kind"],
                             pace=r.get("pace", "baseline"), seed=r["seed"], updates=r["updates"],
                             samples=r.get("ppo", {}).get("samples"), seconds=r["seconds"], **scores))
            if r.get("shift_trial") == 1:
                rows[-1]["strategy"] = True
    last = next(reversed(records.values()), {})
    result = dict(updates=last.get("updates", 0), block=last.get("block", 0), base=base,
                  rows=rows, comparisons=_comparisons(run, records))
    # A branch inherits the old ledger, but its first live batch can run for
    # several minutes before its own restart record appears in metrics.jsonl.
    branch = _read(run/"branch.json")
    if isinstance(branch, dict):
        source = _source(run, records, branch.get("reference"))
        contract = branch.get("contact_contract")
        after = branch.get("serial")
        if (source and isinstance(contract,dict) and contract.get("template") in ("v6","v7","v8","v9","v10")
                and type(after) is int and int(source[:4]) == after):
            result["branch"] = dict(after=after, template=contract["template"])
            if last.get("label") == source:
                # A rollover at the end of training still owes the validation
                # pairs in that same block, starting with the frozen control.
                if not branch.get("pending_validation"):
                    result.update(base=source[:4], block=last["block"]+1)
    return result
