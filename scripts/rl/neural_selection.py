"""Select a training reference on matched full matches, outside rollout and PPO."""
from __future__ import annotations

import hashlib
import io
import json
import re

from frc_rebuilt.rl.cycle_pace import COLLECTION, paired_win
from scripts.rl.match_pace import episode_pace


def _require(condition, reason):
    if not condition:
        raise ValueError(f"Invalid neural reference: {reason}")


def frozen(out, ref, history, origin):
    """Resolve an immutable V5 learner together with its own optimizer."""
    import torch
    name = ref["source"]
    _require(re.fullmatch(r"[0-9]+_train", name), "training label")
    raw = (out / (name + ".pt")).read_bytes()
    _require(hashlib.sha256(raw).hexdigest() == ref["sha256"], "checkpoint digest")
    saved = torch.load(io.BytesIO(raw), weights_only=True, map_location="cpu")
    prefix = saved["history"]
    _require(saved["origin"] == origin and saved["architecture"] == COLLECTION
             and prefix and prefix[-1]["label"] == name and prefix[-1]["kind"] == "train"
             and prefix[-1]["pace"] == COLLECTION and prefix == history[:len(prefix)],
             "checkpoint ancestry")
    return saved


def _read(path):
    return json.loads(path.read_text(encoding="utf8"))


def evaluation_pair(out, history, j, origin, learner):
    """Lock both sources on the first control and reuse them across restarts."""
    import torch
    if j:
        pair = history[-1].get("neural_pair")
        if pair is None:
            return None, None
    else:
        ref = None
        for row in reversed(history):
            ref = row.get("comparison", {}).get("neural_winner")
            if ref:
                break
            note = row.get("training_restart", {})
            if "neural_selection" in note:
                ref = dict(source=note["source"], sha256=note["sha256"])
                break
        if ref is None:
            return None, None
        name = next(r["label"] for r in reversed(history) if r["kind"] == "train")
        _require(re.fullmatch(r"[0-9]+_train", name), "candidate label")
        sha = hashlib.sha256((out/(name+".pt")).read_bytes()).hexdigest()
        pair = dict(reference=ref, candidate=dict(source=name, sha256=sha))
    checkpoint = frozen(out, pair["candidate"], history, origin)
    actual, expected = learner.state_dict(), checkpoint["policy"]
    _require(actual.keys() == expected.keys() and
             all(torch.equal(actual[k].detach().cpu(), expected[k]) for k in actual), "candidate drift")
    return pair, frozen(out, pair["reference"], history, origin)


def _validated(doc, row):
    summary = doc["summary"]
    for key in ("stage", "pace", "seed", "trials", "physics_threads", "physx_dispatcher", "assisted"):
        _require(summary[key] == row[key], key)
    _require(len(doc["episodes"]) == len(doc["paths"]) == row["trials"] == 2, "number of fields")
    scores = []
    for slot, (ep, path) in enumerate(zip(doc["episodes"], doc["paths"], strict=True)):
        _require(ep["slot"] == slot and ep["layout"] == ("official", "random")[slot], "layout")
        timing = episode_pace(ep, path)
        _require(timing["duration_s"] == 159.9 and path[0][4] == 8, "initial load or horizon")
        _require(ep["new_scores"] + ep["repeat_scores"] + ep["preload_scores"] == ep["verified"],
                 "score ledger")
        scores.append(ep["verified"])
    for key in ("verified", "shots", "new_scores", "returns", "handoffs", "cycles"):
        _require(sum(e[key] for e in doc["episodes"]) == summary[key], key)
    _require(summary["scored_trips"] == sum(v > 0 for v in scores), "number of scoring matches")
    return scores


def select(out, plan, history, origin, request):
    """Only run before the first new training update. Fail closed on incomplete evidence."""
    block = request["after_block"]
    if plan.block != block + 1 or plan.cursor or plan.eval_fields or plan.stage != 3:
        return None
    _require(plan.serial == len(history) and history[-1]["block"] == block, "block boundary")
    rows = [r for r in history if r["block"] == block]
    _require("comparison" in rows[-1] and [r["kind"] for r in rows[-4:]] == ["control","candidate"]*2,
             "incomplete evaluation")
    latest = request["current"]
    prior = request["previous"]
    _require(latest["source"] == [r["label"] for r in rows if r["kind"] == "train"][-1]
             and prior["source"] != latest["source"], "candidate source")
    directory = out.with_name(out.name + "-audit") / "historical_eval"
    _require(_read(directory/"compare.json") == dict(block=block, **prior), "historical request")
    held = rows[-3::2]
    seeds = [r["seed"] for r in held]
    _require(len(set(seeds)) == 2 and not any(r["kind"] == "train" and r["seed"] in seeds
                                              for r in history), "seed separation")
    scores = {"current": [], "previous": []}
    shots = {"current": 0, "previous": 0}
    for r in held:
        _require(r["stage"] == "match" and not r["assisted"] and r["pace"] == COLLECTION
                 and all(r[k] == held[0][k] for k in ("physics_threads", "physx_dispatcher")),
                 "evaluation contract")
        _require(re.fullmatch(r"[0-9]+_candidate", r["label"]), "candidate label")
        file = r["label"] + ".json"
        current, previous = _read(out/file), _read(directory/file)
        _require(current["summary"] == r, "current evaluation ledger")
        meta = previous["summary"]
        _require(meta["paired_with"] == r["label"] and meta["kind"] == "historical_eval"
                 and meta["source"] == prior["source"] and meta["sha256"] == prior["sha256"],
                 "historical evaluation identity")
        for key, doc in (("current", current), ("previous", previous)):
            scores[key].extend(_validated(doc, r))
            shots[key] += doc["summary"]["shots"]

    def stats(key):
        values = scores[key]
        return dict(verified=sum(values), mean_verified=sum(values)/len(values),
                    shots=shots[key], scored_trips=sum(v > 0 for v in values))

    # Current is the incumbent. Use the same accuracy and nonzero-match guards
    # as future comparisons. Ties continue from the current neural checkpoint.
    winner = "previous" if paired_win(stats("current"), stats("previous"), guarded=True) else "current"
    saved = {key: frozen(out, request[key], history, origin) for key in scores}
    detail = dict(after_block=block, **request[winner],
                  neural_selection=dict(**scores, shots=shots, seeds=seeds, winner=winner,
                                        sources={k: request[k] for k in scores}))
    return saved[winner], detail
