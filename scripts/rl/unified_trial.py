"""Opt-in migration from a matched V5 winner to a trainable spatial policy.

The run keeps the same schedule, history and independent release champion.
The policy keys identify the learner on resume, even if the request is gone.
"""
from __future__ import annotations

import copy
import json

import torch

from frc_rebuilt.rl.cycle_pace import COLLECTION
from frc_rebuilt.rl.score_ppo import CollectionScorePolicy, option_groups
from scripts.rl import pile_trial
from scripts.rl.neural_selection import frozen


def has_unified(weights):
    return any(key.startswith(("spatial.", "legacy.")) for key in weights)


def _load_model(weights, device):
    # Rebuilding a control for evaluation must not advance the learner's RNG.
    with torch.random.fork_rng(devices=[]):
        if has_unified(weights):
            from frc_rebuilt.rl.spatial_model import SpatialPolicy
            from frc_rebuilt.rl.unified_model import UnifiedPolicy
            model = UnifiedPolicy(SpatialPolicy(), CollectionScorePolicy())
            model.to(device)
        else:
            model = pile_trial.configure(CollectionScorePolicy(), weights)
        model.load_state_dict(weights, strict=True)
        if not all(torch.isfinite(t).all() for t in weights.values()):
            raise ValueError("Non-finite policy checkpoint")
        return model


def inference(weights, *, device="cpu"):
    """Build an independent control or replay actor. Original V5 runs on CPU."""
    return _load_model(weights, device).eval().requires_grad_(False)


def _append_groups(model, optimizer):
    # Retain the original seven Adam groups in their original order. Record
    # names for the two new groups because Adam otherwise loads by index only.
    for name, spatial, lr in (("spatial", True, 1e-6), ("shared", False, 8e-5)):
        params = {k: p for k, p in model.named_parameters()
                  if not k.startswith("legacy.") and k.startswith("spatial.") == spatial}
        if not params:
            raise ValueError("Missing unified parameter group " + name)
        # PyTorch reserves param_names for optimizers with all groups named.
        optimizer.add_param_group(dict(name=name, params=list(params.values()),
                                       parameter_order=list(params), lr=lr))


def _optimizer(model, saved, *, migrate=False):
    legacy = getattr(model, "legacy", model)
    core = [p for k, p in legacy.named_parameters()
            if k.startswith(("actor.", "critic.", "encoder.", "log_std."))]
    opt = torch.optim.Adam([dict(params=core), *option_groups(legacy)], lr=.0009)
    if model is not legacy and not migrate:
        _append_groups(model, opt)
    # Adam accepts mistakenly reordered parameters and even wrong moment
    # shapes until the first step. Validate before handing a model to PPO.
    expected = opt.state_dict()["param_groups"]
    for group, source in zip(expected, saved["param_groups"], strict=True):
        if any(group.get(k) != source.get(k) for k in ("params", "name", "parameter_order")):
            raise ValueError("Invalid Adam parameter order")
    params = [p for g in opt.param_groups for p in g["params"]]
    for idx, state in saved["state"].items():
        if not 0 <= idx < len(params):
            raise ValueError("Unbound Adam state")
        for key in ("step", "exp_avg", "exp_avg_sq"):
            t = state.get(key)
            shape = () if key == "step" else params[idx].shape
            if not torch.is_tensor(t) or t.shape != shape or not torch.isfinite(t).all():
                raise ValueError("Invalid Adam " + key)
    opt.load_state_dict(saved)
    if migrate:
        _append_groups(model, opt)
    return opt


def restore(checkpoint, *, device="cpu", restore_rng=True):
    """Reconstruct the exact model and Adam groups for a resume or rollback."""
    model = _load_model(checkpoint["policy"], device)
    opt = _optimizer(model, checkpoint["optimizer"])
    if restore_rng:
        torch.set_rng_state(checkpoint["rng"])
    return model, opt


def _winner(history, plan):
    """Find the last locked, fully matched verdict before this training block."""
    end = len(history) - plan.cursor
    rows = history[end-4:end]
    if (end < 4 or plan.serial != len(history)
            or any(r["kind"] != "train" or r["block"] != plan.block for r in history[end:])
            or [r["kind"] for r in rows] != ["control", "candidate"] * 2):
        return None
    pair = rows[-1].get("neural_pair")
    verdict = rows[-1].get("comparison", {})
    if (not pair or not verdict.get("neural_winner")
            or any(r["block"] != plan.block - 1 or r.get("neural_pair") != pair
                   or r["pace"] != COLLECTION or r["assisted"] for r in rows)
            or any((a["seed"], a["trials"]) != (b["seed"], b["trials"])
                   for a, b in zip(rows[::2], rows[1::2]))):
        return None
    ref = pair["candidate" if verdict["accepted"] else "reference"]
    if ref != verdict["neural_winner"]:
        raise ValueError("Inconsistent matched winner")
    return ref


def activate(out, plan, history, origin, learner, opt, collector, *, device="cpu"):
    """Switch exactly once at a training boundary, including mid-block.

    Only a digest-checked matched winner can supply the V5 weights and Adam
    moments. Discard the current experimental branch, never the frozen control.
    """
    unchanged = (learner, opt, None)
    marker = out.with_name(out.name + "-audit") / "unified_trial.json"
    if (not marker.is_file() or plan.stage != 3 or plan.eval_fields
            or not 0 <= plan.cursor < origin["train_batches"]
            or hasattr(learner, "legacy")
            or any(r.get("unified_trial") or r.get("unified_init") for r in history)):
        return unchanged
    request = json.loads(marker.read_text(encoding="utf8"))
    if request["version"] != 1 or plan.serial + 1 < request["min_serial"]:
        return unchanged
    ref = _winner(history, plan)
    if not ref or ref["source"] != request["parent"]:
        return unchanged
    parent = frozen(out, ref, history, origin)
    from frc_rebuilt.rl.unified_model import UnifiedPolicy
    with torch.random.fork_rng(devices=[]):
        legacy = CollectionScorePolicy()
        legacy.load_state_dict(parent["policy"], strict=True)
        model = UnifiedPolicy(copy.deepcopy(collector), legacy).to(device)
        model.train().requires_grad_(True)
        if not all(torch.isfinite(t).all() for t in model.state_dict().values()):
            raise ValueError("Non-finite unified initialization")
        optimizer = _optimizer(model, parent["optimizer"], migrate=True)
    detail = dict(version=1, **ref, parent_serial=parent["plan"]["serial"],
                  verdict_serial=plan.serial - plan.cursor)
    return model, optimizer, detail
