"""Activate a single strategy-only PPO challenger on the matched winner."""
import json


def catch_lobs(out):
    """Change external containment only between completed comparison blocks."""
    path = out / "leave_trial.json"
    if not path.is_file():
        return False
    request = json.loads(path.read_text(encoding="utf-8-sig"))
    serial = request["serial"]
    if request["version"] != 1 or type(serial) is not int or serial < 1:
        raise ValueError("Invalid leave trial request")
    return (out / f"{serial:04d}_candidate.pt").is_file()


def activate(out, plan, history, origin, learner, opt):
    path = out / "leave_trial.json"
    if (plan.stage != 3 or plan.cursor or plan.eval_fields or not path.is_file()
            or learner.strategy is not None or any(row.get("shift_trial") for row in history)):
        return None
    request = json.loads(path.read_text(encoding="utf-8-sig"))
    if request != dict(version=1, serial=plan.serial, block=plan.block):
        return None
    import torch
    from scripts.rl import neural_selection, unified_trial
    from frc_rebuilt.rl.score_ppo import option_groups

    winner = unified_trial._winner(history, plan)
    if winner is None:
        raise ValueError("Shift training requires a completed matched comparison")
    parent = neural_selection.frozen(out, winner, history, origin)
    current = learner.state_dict()
    if (parent["policy"].keys() != current.keys() or
            any(not torch.equal(current[k], v) for k, v in parent["policy"].items())):
        raise ValueError("Shift trial does not match winning weights")
    learner.enable_strategy()
    opt.add_param_group(option_groups(learner)[-1])
    from frc_rebuilt.rl.shift_timing import STRATEGY
    return dict(version=1, parent=winner, skills=list(STRATEGY))


def anticipate(out, plan, history, origin, learner, opt):
    """Opt in once during a shift trial, with a full block if the preview loses.

    Never revive rejected weights. A full run after a short preview starts
    with the matched winner and fresh strategy heads. Each model's buffer
    selects its own physical execution during paired testing and replay.
    """
    path = out / "ferry_plan.json"
    if (plan.stage != 3 or plan.eval_fields or not path.is_file()
            or hasattr(learner.strategy, "anticipate")):
        return None
    request = json.loads(path.read_text(encoding="utf-8-sig"))
    if (request.get("version") != 1 or type(request.get("serial")) is not int
            or type(request.get("block")) is not int or plan.serial != len(history)):
        raise ValueError("Invalid ferry training boundary")
    preview = (plan.block == request["block"] and plan.serial == request["serial"]
               and plan.cursor and learner.strategy is not None)
    fresh = (plan.block == request["block"] + 1 and not plan.cursor
             and learner.strategy is None and history and
             any(r.get("anticipate") and r.get("kind") == "train" and
                 r.get("block") == request["block"] for r in history)
             and history[-1].get("comparison", {}).get("accepted") is False)
    if not (preview or fresh):
        return None
    import torch
    from scripts.rl import neural_selection, unified_trial
    from frc_rebuilt.rl.score_ppo import option_groups
    winner = unified_trial._winner(history, plan)
    if winner is None:
        raise ValueError("Ferry trial needs a matched control")
    parent = neural_selection.frozen(out, winner, history, origin)
    current = learner.state_dict()
    if (not all(k in current and torch.equal(current[k], v) for k,v in parent["policy"].items())
            or {k for k in current if not k.startswith("strategy.")} != set(parent["policy"])):
        raise ValueError("Ferry trial changed the inherited controller")
    if fresh:
        learner.enable_strategy()
        opt.add_param_group(option_groups(learner)[-1])
    group = opt.param_groups[-1]
    if group.get("name") != "shift_v1":
        raise ValueError("Missing strategy optimizer")
    # A batch can have only one positive pass. Limit the resulting logit
    # drift while retaining the existing strategy optimizer's moments.
    group["lr"] = .006
    learner.strategy.enable_anticipation()
    return dict(version=2, parent=winner, preview=bool(preview), lr=group["lr"])
