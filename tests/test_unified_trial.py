"""CPU tests for a private matched V5 winner and opt-in recurrent migration."""
import hashlib
import json
from types import SimpleNamespace

import pytest
import torch

from frc_rebuilt.rl.cycle_pace import COLLECTION
from frc_rebuilt.rl.score_ppo import CollectionScorePolicy, option_groups
from frc_rebuilt.rl.spatial_model import SpatialPolicy
from frc_rebuilt.rl.unified_model import UnifiedPolicy
from scripts.rl import unified_trial as trial
from scripts.rl.neural_selection import evaluation_pair
from scripts.rl.overnight import Plan


def _step(opt):
    opt.zero_grad(set_to_none=True)
    for group in opt.param_groups:
        p = min(group["params"], key=lambda p: p.numel())
        p.grad = torch.full_like(p, .25)
    opt.step()


def _saved(history, model, opt, origin):
    return dict(history=list(history), origin=origin, architecture=COLLECTION,
                policy=model.state_dict(), optimizer=opt.state_dict(),
                plan=dict(serial=len(history)), rng=torch.get_rng_state())


def _same(saved, model, opt):
    torch.testing.assert_close(saved["policy"], model.state_dict(), rtol=0, atol=0)
    actual = opt.state_dict()
    assert saved["optimizer"]["param_groups"] == actual["param_groups"]
    torch.testing.assert_close(saved["optimizer"]["state"], actual["state"], rtol=0, atol=0)
    assert torch.equal(saved["rng"], torch.get_rng_state())


@pytest.fixture
def run(tmp_path):
    out = tmp_path / "run"
    out.mkdir()
    audit = tmp_path / "run-audit"
    audit.mkdir()
    marker = audit / "unified_trial.json"
    marker.write_text(json.dumps(dict(version=1, min_serial=87, parent="0068_train")))
    origin = dict(train_batches=8)
    parent = CollectionScorePolicy()
    core = [p for k, p in parent.named_parameters()
            if k.startswith(("actor.", "critic.", "encoder.", "log_std."))]
    opt = torch.optim.Adam([dict(params=core), *option_groups(parent)], lr=.0009)
    _step(opt)
    history = [dict(kind="train", label=f"{i:04d}_train", pace=COLLECTION)
               for i in range(1, 69)]
    checkpoint = _saved(history, parent, opt, origin)
    path = out / "0068_train.pt"
    torch.save(checkpoint, path)
    ref = dict(source="0068_train", sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    pair = dict(reference=ref, candidate=dict(source="0080_train", sha256="a" * 64))
    history.extend(dict(block=6) for _ in range(12))
    for i, kind in enumerate(("control", "candidate") * 2):
        history.append(dict(kind=kind, block=6, seed=100 + i//2, trials=2,
                            neural_pair=pair, assisted=False, pace=COLLECTION))
    history[-1]["comparison"] = dict(accepted=False, neural_winner=ref)
    history.extend(dict(block=7, kind="train", navigation_trial=1) for _ in range(2))
    plan = Plan(stage=3, block=7, serial=86, cursor=2)
    running = CollectionScorePolicy()
    running.enable_navigation()
    current = torch.optim.Adam(running.parameters())
    args = out, plan, history, origin, running, current
    return SimpleNamespace(args=args, history=history, path=path, parent=checkpoint,
                           plan=plan, marker=marker, out=out, origin=origin, ref=ref)


def test_guarded_switch_is_optional_and_training_only(run):
    learner, opt = run.args[-2:]
    rng = torch.get_rng_state()

    def no_switch():
        assert trial.activate(*run.args, None) == (learner, opt, None)
        assert torch.equal(torch.get_rng_state(), rng)

    run.plan.eval_fields = 2
    no_switch()
    run.plan.eval_fields = 0
    run.plan.cursor = 8
    no_switch()
    run.plan.cursor = 2
    run.history[-1]["unified_init"] = run.ref
    no_switch()
    del run.history[-1]["unified_init"]
    run.history[81]["seed"] += 1
    no_switch()
    run.history[81]["seed"] -= 1
    for request in (dict(version=1, min_serial=88), dict(version=2),
                    dict(version=1, min_serial=87, parent="0080_train")):
        run.marker.write_text(json.dumps(request))
        no_switch()
    run.marker.unlink()
    no_switch()


def test_corrupt_or_unrelated_reference_cannot_enter_training(run):
    run.history[0]["changed"] = True
    with pytest.raises(ValueError, match="ancestry"):
        trial.activate(*run.args, None)
    del run.history[0]["changed"]
    run.path.write_bytes(run.path.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="digest"):
        trial.activate(*run.args, None)


def test_train_resume_pair_and_rollback_preserve_private_actors(run):
    frozen = SpatialPolicy().eval().requires_grad_(False)
    rng = torch.get_rng_state()
    model, opt, detail = trial.activate(*run.args, frozen)
    assert detail == dict(version=1, **run.ref, parent_serial=68, verdict_serial=84)
    assert isinstance(model, UnifiedPolicy) and trial.has_unified(model.state_dict())
    assert torch.equal(torch.get_rng_state(), rng)
    assert all(p.requires_grad for p in model.parameters())
    assert not frozen.training and not any(p.requires_grad for p in frozen.parameters())
    for a, b in zip(model.spatial.parameters(), frozen.parameters(), strict=True):
        assert a.data_ptr() != b.data_ptr() and torch.equal(a, b)
    torch.testing.assert_close(model.legacy.state_dict(), run.parent["policy"], rtol=0, atol=0)
    saved = opt.state_dict()
    assert saved["param_groups"][:7] == run.parent["optimizer"]["param_groups"]
    torch.testing.assert_close(saved["state"], run.parent["optimizer"]["state"], rtol=0, atol=0)
    assert [(g["name"], g["lr"]) for g in opt.param_groups[7:]] == [
        ("spatial", 1e-6), ("shared", 8e-5)]
    assert {p for g in opt.param_groups for p in g["params"]} == set(model.parameters())
    _step(opt)
    for i in range(87, 93):
        run.history.append(dict(block=7, label=f"{i:04d}_train", kind="train",
                                unified_trial=1, pace=COLLECTION))
    candidate = _saved(run.history, model, opt, run.origin)
    path = run.out / "0092_train.pt"
    torch.save(candidate, path)
    run.marker.unlink()
    ck = torch.load(path, weights_only=True, map_location="cpu")
    torch.rand(5)
    resumed, updated = trial.restore(ck)
    _same(candidate, resumed, updated)
    for j in range(4):
        pair, ref = evaluation_pair(run.out, run.history, j, run.origin, resumed)
        assert pair["reference"] == run.ref and pair["candidate"]["source"] == "0092_train"
        run.history.append(dict(neural_pair=pair, kind=("control", "candidate")[j % 2]))
    control = trial.inference(ref["policy"])
    assert not control.training and not trial.has_unified(control.state_dict())
    assert torch.equal(torch.get_rng_state(), rng)
    torch.testing.assert_close(control.state_dict(), run.parent["policy"], rtol=0, atol=0)
    back, original = trial.restore(ref)
    _same(run.parent, back, original)
    actor = trial.inference(resumed.state_dict())
    assert not actor.training and not any(p.requires_grad for p in actor.parameters())
    torch.testing.assert_close(actor.state_dict(), resumed.state_dict(), rtol=0, atol=0)


def test_strict_adam_and_state_validation_do_not_advance_rng(run):
    rng = torch.get_rng_state()
    trial.restore(run.parent, restore_rng=False)
    state = next(iter(run.parent["optimizer"]["state"].values()))
    state["exp_avg"] = torch.zeros(12345)
    with pytest.raises(ValueError, match="Adam exp_avg"):
        trial.restore(run.parent)
    del run.parent["policy"]["actor.collect.bias"]
    with pytest.raises(RuntimeError, match="Missing key"):
        trial.restore(run.parent)
    assert torch.equal(torch.get_rng_state(), rng)
