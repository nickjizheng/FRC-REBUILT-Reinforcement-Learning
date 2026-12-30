"""Run archived neural actors on completed V5 evaluation seeds, outside PPO."""
from __future__ import annotations

import hashlib
import io
import json
import random
import re
import time

import numpy as np

from frc_rebuilt.rl.cycle_pace import COLLECTION, RECOVER

REPLAY_DIRS = (("historical_eval", COLLECTION), ("historical_eval_v4", RECOVER))


def _pending(directory, history, spec, fields, dispatcher, threads):
    block = spec["block"]
    rows = [r for r in history if r["block"] == block]
    if len(rows) < 5 or "comparison" not in rows[-1]:
        return
    paired = rows[-4:]
    if [r["kind"] for r in paired] != ["control", "candidate"] * 2:
        return
    if any(r["stage"] != "match" or r["assisted"] or r["trials"] != fields
           or r["physics_threads"] != threads or r["physx_dispatcher"] != dispatcher
           for r in paired):
        return
    if any(a["seed"] != b["seed"] or b["pace"] != COLLECTION
           for a, b in zip(paired[::2], paired[1::2])):
        return
    seeds = {r["seed"] for r in paired}
    if len(seeds) != 2 or any(r["seed"] in seeds for r in history if r["kind"] == "train"):
        return
    # The optional diagnostic has two attempts. A neural comparison needs
    # both matched seeds, so allow extra interrupted starts for this block.
    selection = directory.parent / "neural_selection.json"
    attempts = 2
    if selection.is_file() and json.loads(selection.read_text(encoding="utf8"))["after_block"] == block:
        attempts = 5
    for row in paired[1::2]:
        label = row["label"]
        if not re.fullmatch(r"[0-9]+_candidate", label):
            return
        dest = directory / (label + ".json")
        if dest.exists():
            continue
        # An interrupted simulator leaves a marker. Bound retries even if
        # the optional probe repeatedly encounters a native physics stall.
        for attempt in range(attempts):
            marker = directory / f"{label}.{attempt}.attempt"
            if not marker.exists():
                return row, dest, marker
        return


def run_one(out, history, origin, env, collector, navigator, dispatcher, threads,
            deadline, batch, write_json, progress, *, parallel=False):
    audit = out.with_name(out.name + "-audit")
    queue = list(REPLAY_DIRS)
    queue.extend((p.name,COLLECTION) for p in sorted(audit.glob("historical_eval_[0-9]*"))
                 if re.fullmatch("historical_eval_[0-9]+",p.name))
    queue = [(folder,pace) for folder,pace in queue
             if (audit/folder/"PARALLEL").is_file() == parallel
             and (audit/folder/"compare.json").is_file()]
    if not queue:
        return False
    import torch
    from frc_rebuilt.rl.score_ppo import CollectionScorePolicy, RecoveryScorePolicy, decide
    try:
        for folder, pace in queue:
            directory = audit / folder
            request = directory / "compare.json"
            if not request.is_file():
                continue
            spec = json.loads(request.read_text(encoding="utf-8"))
            work = _pending(directory, history, spec, len(env.slots), dispatcher, threads)
            if work:
                break
        else:
            return False
        row, dest, marker = work
        source = spec["source"]
        if not re.fullmatch(r"[0-9]+_train", source):
            raise ValueError("Invalid historical source")
        raw = (out / (source + ".pt")).read_bytes()
        if hashlib.sha256(raw).hexdigest() != spec["sha256"]:
            raise ValueError("Historical source digest mismatch")
        ck = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        if (ck["origin"] != origin or ck["architecture"] != pace or not ck["history"]
                or ck["history"][-1]["label"] != source or ck["history"][-1]["kind"] != "train"
                or ck["history"][-1].get("pace",COLLECTION) != pace
                or ck["history"] != history[:len(ck["history"])]
                or ck["history"][-1]["block"] > spec["block"]):
            raise ValueError("Historical controller or history mismatch")
        with torch.random.fork_rng(devices=[]):
            from scripts.rl import unified_trial
            if pace == RECOVER:
                model = RecoveryScorePolicy().eval()
                model.load_state_dict(ck["policy"], strict=True)
            else:
                device = next(collector.parameters()).device if isinstance(collector,torch.nn.Module) else "cpu"
                model = unified_trial.inference(ck["policy"],device=device)
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        print("HISTORICAL_EVAL_SKIPPED", exc, flush=True)
        return False

    def actor(x, kind, *, surround=None):
        return decide(model, x, kind, explore=False, surround=surround)
    if hasattr(model,"legacy"):
        from frc_rebuilt.rl.unified_ppo import MatchActor
        actor = MatchActor(model,False)
    actor.pace = pace
    actor.strategy = getattr(model, "strategy", None) is not None
    actor.anticipate = bool(getattr(getattr(model, "strategy", None), "anticipate", False))
    actor.sweep_exit = bool(ck["history"][-1].get("sweep_exit"))
    actor.piles = getattr(model, "pile", None) is not None
    actor.navigation = getattr(model, "navigation", None) is not None
    actor.turn_recovery = bool(ck["history"][-1].get("turn_recovery"))
    if (deadline and time.time() >= deadline) or any(
            (out / flag).exists() for flag in ("STOP","COMPLETE","DAY_COMPLETE")):
        return False
    marker.touch(exist_ok=False)
    prefix = "historical_v4_" if pace == RECOVER else "historical_"
    print("BATCH_START", prefix + row["label"], "match", row["seed"], len(env.slots), flush=True)
    print("HISTORICAL_EVAL", source, spec["sha256"], row["label"], flush=True)
    py_state, np_state = random.getstate(), np.random.get_state()
    devices = [torch.cuda.current_device()] if torch.cuda.is_initialized() else []
    try:
        with torch.random.fork_rng(devices=devices):
            fields, stats = batch(env, collector, navigator, actor, row["seed"], False, 3, out,
                                  progress=progress)
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
    rec = dict(source=source, sha256=spec["sha256"], paired_with=row["label"],
               kind="historical_eval", stage="match", pace=pace, assisted=False,
               seed=row["seed"], physics_threads=threads, physx_dispatcher=dispatcher, **stats)
    if actor.navigation:
        rec["navigation_trial"] = 1
    if getattr(actor,"unified",False):
        rec["unified_trial"] = 1
    write_json(dest, dict(summary=rec, episodes=[f.result for f in fields],
                         paths=[f.path for f in fields], motion=[f.motion for f in fields]))
    print("HISTORICAL_EVAL_DONE", row["label"], rec["verified"], rec["shots"], flush=True)
    return True
