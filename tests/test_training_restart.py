"""Training warm starts must never select the control or interrupt a paired trial."""
import copy
import hashlib
import json

import pytest
import torch

from scripts.rl.overnight import Plan
from scripts.rl.training_restart import maybe_restart
from frc_rebuilt.rl.cycle_pace import COLLECTION


def example(tmp_path):
    out = tmp_path / "run"
    out.mkdir()
    folder = tmp_path / "run-audit"
    folder.mkdir()
    model = torch.nn.Linear(2, 1)
    opt = torch.optim.Adam(model.parameters(), lr=.03)
    model(torch.ones(2)).sum().backward()
    opt.step()
    origin = {"test": True}
    hist = [dict(block=5, label=f"{n:04d}_train", trials=2, pace=COLLECTION,
                 seed=n, verified=v, kind="train", assisted=False)
            for n,v in enumerate([280,407,220,200], 1)]
    for n in range(4):
        hist.append(dict(block=5, label=str(n+5), trials=2, seed=300+n//2,
                         kind="candidate" if n%2 else "control",
                         verified=150 if n%2 else 290, pace=COLLECTION if n%2 else "baseline"))
    hist[-1]["comparison"] = dict(accepted=False)
    source = out / "0001_train.pt"
    torch.save(dict(origin=origin, architecture=COLLECTION, history=hist[:1],
                    policy=model.state_dict(), optimizer=opt.state_dict()), source)
    request = dict(after_block=5, source=source.stem, sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    (folder / "training_restart.json").write_text(json.dumps(request))
    opt.step()
    return out, Plan(stage=3, block=6, serial=len(hist)), hist, origin, COLLECTION, model, opt


def test_training_branch_retries_until_commit_and_keeps_rng(tmp_path):
    args = example(tmp_path)
    out, plan, history, _, _, model, opt = args
    saved = torch.load(out / "0001_train.pt", weights_only=True)
    before = copy.deepcopy(model.state_dict())
    rng = torch.get_rng_state()
    for _ in range(2):
        learner, updated, note = maybe_restart(*args)
        assert note["source"]=="0001_train" and note["peak_rollout"]=="0002_train"
        assert note["first_mean"]==171.75 and note["second_mean"]==105.
        assert torch.equal(rng, torch.get_rng_state())
        assert updated is not opt and learner is not model
        assert updated.param_groups[0]["params"][0] is learner.weight
        assert torch.equal(learner.weight, saved["policy"]["weight"])
        for key, value in saved["optimizer"]["state"][0].items():
            assert torch.equal(updated.state[learner.weight][key], value)
        assert int(opt.state[model.weight]["step"]) == 2
        assert torch.equal(model.weight, before["weight"])
    history.append(dict(block=6, kind="train", pace=COLLECTION, training_restart=note))
    plan.serial += 1
    plan.cursor += 1
    assert maybe_restart(*args)==(model, opt, None)


@pytest.mark.parametrize("case", ["no_request","before","evaluation","won","healthy","new_best",
                                  "recovered","different_seed","wrong_digest","wrong_origin","later"])
def test_training_restart_guards(tmp_path, case):
    args = example(tmp_path)
    out, plan, history, origin, _, model, opt = args
    if case == "no_request":
        (tmp_path / "run-audit" / "training_restart.json").unlink()
    elif case == "before":
        plan.block = 5
    elif case == "evaluation":
        plan.eval_fields = 2
    elif case == "won":
        history[-1]["comparison"]["accepted"] = True
    elif case == "healthy":
        history[2]["verified"] = history[3]["verified"] = 390
    elif case == "new_best":
        history[3]["verified"] = 410
    elif case == "recovered":
        history.append(dict(block=6, kind="train", pace=COLLECTION, trials=2, verified=390))
        plan.serial += 1
    elif case == "different_seed":
        history[-1]["seed"] += 1
    elif case == "wrong_digest":
        (out / "0001_train.pt").write_bytes(b"not a checkpoint")
    elif case == "wrong_origin":
        origin["test"] = False
    elif case == "later":
        plan.block = 7
    assert maybe_restart(*args)==(model, opt, None)
