"""Opt-in a single PPO challenger. Frozen weights determine evaluation behavior."""
import json


def has_piles(weights):
    return "pile.rank" in weights


def has_navigation(weights):
    return any(name.startswith("navigation.") for name in weights)


def turn_recovery(history, kind, pair, capacity):
    """Pin blocked-turn detection to the exact rollout version of each actor."""
    if capacity is None:
        return False
    if kind == "train":
        return True
    if pair:
        name = pair["reference" if kind=="control" else "candidate"]["source"]
        source = next(r for r in reversed(history) if r["label"]==name)
    elif kind == "candidate":
        source = next(r for r in reversed(history) if r["kind"]=="train")
    else:
        source = next((r for r in reversed(history) if r.get("comparison",{}).get("accepted")
                       and "neural_pair" not in r), {})
    return bool(source.get("turn_recovery"))


def configure(model, weights):
    """Match the saved actor before strict loading. Only for inference/new optimizers."""
    from frc_rebuilt.rl.pile_attention import PileAttention
    if has_piles(weights):
        if model.pile is None:
            model.pile = PileAttention()
    else:
        model.pile = None
    if "fullness.capacity" in weights:
        if model.fullness is None:
            model.enable_fullness(float(weights["fullness.capacity"]))
    else:
        model.fullness = None
    if has_navigation(weights):
        model.enable_navigation()
    else:
        model.navigation = None
    if "strategy.heads.leave.weight" in weights:
        model.enable_strategy()
        if "strategy.anticipate" in weights:
            model.strategy.enable_anticipation()
        elif hasattr(model.strategy, "anticipate"):
            del model.strategy.anticipate
    elif model.strategy is not None:
        model.strategy = None
        model.kinds = type(model).kinds
        model.requires_grad_(True)
    return model


def activate(out, plan, history, learner, opt):
    """Add one parameter group at a training boundary. Never retry a losing trial."""
    if (plan.stage != 3 or plan.eval_fields or learner.pile is not None
            or any(r.get("pile_trial") for r in history)):
        return False
    path = out.with_name(out.name+"-audit") / "pile_trial.json"
    if not path.is_file():
        return False
    request = json.loads(path.read_text(encoding="utf8"))
    if (request["version"] != 1 or plan.serial + 1 < request["min_serial"]
            or plan.block > request["max_block"]):
        return False
    from frc_rebuilt.rl.pile_attention import PileAttention
    from frc_rebuilt.rl.score_ppo import option_groups
    learner.pile = PileAttention()
    opt.add_param_group(option_groups(learner)[-1])
    return True


def activate_fullness(out, plan, history, learner, opt):
    """Apply the optional occupancy preference once, before training only."""
    if (plan.stage != 3 or plan.eval_fields or learner.fullness is not None
            or any(row.get("full_load") for row in history)):
        return False
    path = out.with_name(out.name+"-audit") / "full_load.json"
    if not path.is_file():
        return False
    request = json.loads(path.read_text(encoding="utf8"))
    if (request["version"] != 1 or plan.serial+1 < request["min_serial"]
            or plan.block > request["max_block"]):
        return False
    from frc_rebuilt.rl.score_ppo import option_groups
    learner.enable_fullness(request["capacity"])
    opt.add_param_group(option_groups(learner)[-1])
    return True


def activate_navigation(out, plan, history, learner, opt):
    """Start one map trial from a completed neural comparison's winner."""
    if (plan.stage != 3 or plan.eval_fields or plan.cursor or learner.navigation is not None
            or not history or plan.serial != len(history)
            or history[-1]["block"] != plan.block-1
            or not history[-1].get("comparison", {}).get("neural_winner")
            or any(row.get("navigation_trial") for row in history)):
        return False
    path = out.with_name(out.name+"-audit") / "navigation_trial.json"
    if not path.is_file():
        return False
    request = json.loads(path.read_text(encoding="utf8"))
    if request["version"] != 1 or plan.block < request["min_block"]:
        return False
    from frc_rebuilt.rl.score_ppo import option_groups
    learner.enable_navigation()
    opt.add_param_group(option_groups(learner)[-1])
    return True


def restore(learner, opt, checkpoint):
    """Restore the exact winning actor and Adam groups after a paired comparison."""
    import torch
    from frc_rebuilt.rl.score_ppo import option_groups
    weights = checkpoint["policy"]
    if ((learner.pile is not None) != has_piles(weights)
            or (learner.fullness is not None) != ("fullness.capacity" in weights)
            or (learner.navigation is not None) != has_navigation(weights)
            or (learner.strategy is not None) != ("strategy.heads.leave.weight" in weights)
            or hasattr(learner.strategy, "anticipate") != ("strategy.anticipate" in weights)):
        configure(learner, weights)
        core = [p for k,p in learner.named_parameters() if k.startswith(
            ("actor.", "critic.", "encoder.", "log_std."))]
        opt = torch.optim.Adam([dict(params=core), *option_groups(learner)], lr=.0009)
    learner.load_state_dict(weights, strict=True)
    opt.load_state_dict(checkpoint["optimizer"])
    return learner, opt
