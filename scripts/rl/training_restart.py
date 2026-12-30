"""Opt-in PPO restart after a decline, using the previous block's training history."""
from __future__ import annotations

import copy
import hashlib
import io
import json
import re


def _mean(rows):
    return sum(r["verified"] for r in rows) / sum(r["trials"] for r in rows)


def _decline(history, plan, request, pace):
    """Use both halves of a full block. A successful matched evaluation wins."""
    block = request["after_block"]
    if (plan.stage != 3 or plan.block != block + 1 or plan.eval_fields
            or plan.serial != len(history)):
        return None
    current = [r for r in history if r["block"] == plan.block]
    if any("training_restart" in r or r["kind"] != "train" or r["pace"] != pace
           for r in current):
        return None
    prior = [r for r in history if r["block"] == block]
    if len(prior) < 6 or "comparison" not in prior[-1]:
        return None
    evaluation = prior[-4:]
    if [r["kind"] for r in evaluation] != ["control","candidate"] * 2:
        return None
    if any((a["seed"],a["trials"]) != (b["seed"],b["trials"]) or b["pace"] != pace
           for a,b in zip(evaluation[::2], evaluation[1::2])):
        return None
    if prior[-1]["comparison"]["accepted"] or _mean(evaluation[1::2]) >= _mean(evaluation[::2]):
        return None
    runs = [r for r in prior if r["kind"] == "train"]
    if (len(runs) < 2 or len(runs) % 2 or any(r["pace"] != pace or r["assisted"]
                                               for r in runs)):
        return None
    split = len(runs)//2
    first, last = _mean(runs[:split]), _mean(runs[split:])
    if last >= first or (current and _mean(current) >= first):
        return None
    # A train checkpoint contains the update *after* its own rollout.
    source = request["source"]
    peak = max(runs + current, key=lambda r: _mean([r]))
    if not any(a["label"] == source and b is peak for a,b in zip(runs, runs[1:])):
        return None
    return dict(after_block=block, source=source, sha256=request["sha256"],
                peak_rollout=peak["label"], first_mean=first, second_mean=last,
                candidate_mean=_mean(evaluation[1::2]), control_mean=_mean(evaluation[::2]))


def _restore(ck, learner, opt, detail):
    import torch
    new_model, new_opt = copy.deepcopy((learner, opt))
    if hasattr(new_model, "pile"):
        from scripts.rl.pile_trial import restore
        new_model, new_opt = restore(new_model, new_opt, ck)
    else:
        new_model.load_state_dict(ck["policy"], strict=True)
        new_opt.load_state_dict(ck["optimizer"])
    if not all(torch.isfinite(v).all() for v in new_model.state_dict().values()):
        raise ValueError("Invalid training weights")
    for param, state in new_opt.state.items():
        if (param.shape != state["exp_avg"].shape or param.shape != state["exp_avg_sq"].shape
                or not all(torch.isfinite(v).all() for v in state.values())):
            raise ValueError("Invalid Adam moments")
    return new_model, new_opt, detail


def maybe_restart(out, plan, history, origin, pace, learner, opt):
    """Return private copies on success. Keep all live state intact on rejection."""
    import torch
    directory = out.with_name(out.name + "-audit")
    selection = directory / "neural_selection.json"
    if selection.is_file():
        # A long-lived worker can have the V5-only evaluator cached. Its
        # run_one has already returned and is imported again next boundary.
        # Refresh only this stateless module, never the live actor or scene.
        if (directory / "historical_eval_v4" / "compare.json").is_file():
            from scripts.rl import historical_eval
            if not hasattr(historical_eval, "REPLAY_DIRS"):
                import importlib
                importlib.reload(historical_eval)
                print("REPLAY_QUEUE_REFRESHED", flush=True)
        from scripts.rl.neural_selection import select
        result = select(out, plan, history, origin, json.loads(selection.read_text(encoding="utf8")))
        if result is None:
            return learner, opt, None
        ck, detail = result
        return _restore(ck, learner, opt, detail)
    path = directory / "training_restart.json"
    if not path.is_file():
        return learner, opt, None
    try:
        request = json.loads(path.read_text(encoding="utf-8"))
        detail = _decline(history, plan, request, pace)
        if detail is None:
            return learner, opt, None
        source = detail["source"]
        if not re.fullmatch(r"[0-9]+_train", source):
            raise ValueError("Invalid training checkpoint name")
        data = (out / (source + ".pt")).read_bytes()
        if hashlib.sha256(data).hexdigest() != detail["sha256"]:
            raise ValueError("Training source digest mismatch")
        ck = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
        index = next(i for i,r in enumerate(history) if r["label"] == source)
        if (ck["origin"] != origin or ck["architecture"] != pace
                or ck["history"] != history[:index+1]):
            raise ValueError("Training source has different ancestry or controller")
        return _restore(ck, learner, opt, detail)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
        print("TRAINING_RESTART_SKIPPED", exc, flush=True)
        return learner, opt, None
