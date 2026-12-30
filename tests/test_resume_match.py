"""CPU-only bootstrap and restart checks for the repaired local match."""
import json
from types import SimpleNamespace as NS

import pytest
import torch

from scripts.rl import overnight, resume_match as rm, train_recovery
from frc_rebuilt.rl import score_ppo


@pytest.fixture
def snapshot(tmp_path, monkeypatch):
    source = tmp_path / "original"
    source.mkdir()
    (source / "STOP").touch()
    origin = dict(seed=37210, train_batches=8, version="score_v1",
                  collector="collector.pt", navigator="navigator.pt")
    model = score_ppo.CollectionScorePolicy()
    core = [p for k, p in model.named_parameters()
            if k.startswith(("actor.", "critic.", "encoder.", "log_std."))]
    opt = torch.optim.Adam([dict(params=core), *score_ppo.option_groups(model)], lr=.0009)
    history = [dict(kind="train", label=f"{n:04d}_train", pace=rm.COLLECTION,
                    block=(n-1)//12, seed=37210+n) for n in range(1,81)]
    ck = dict(origin=origin, policy=model.state_dict(), optimizer=opt.state_dict(),
              architecture=rm.COLLECTION, rng=torch.get_rng_state(), champion=model.state_dict(),
              champion_opt=opt.state_dict())
    hashes = {}
    for n in (68, 80):
        label = f"{n:04d}_train"
        path = source / (label + ".pt")
        plan = overnight.Plan(stage=3, block=history[n-1]["block"], cursor=8,
                              updates=n-24, serial=n)
        torch.save(dict(**ck, history=history[:n], plan=vars(plan)), path)
        hashes[label] = rm.manifest.digest(path)
    monkeypatch.setattr(rm.manifest, "SOURCES", hashes)
    monkeypatch.setattr(rm.manifest, "DEPENDENCIES", {})
    def scene(out, cfg):
        return dict(**json.loads((out/"match_repairs.json").read_text()), sha256="example")
    monkeypatch.setattr(rm, "configure", scene)
    return source, tmp_path/"new"


def test_preserve_source_and_reject_reuse(snapshot):
    source, out = snapshot
    with pytest.raises(ValueError, match="isolated"):
        rm.bootstrap(source, source/"child", "v7")
    with pytest.raises(ValueError, match="overlapping"):
        rm.bootstrap(source, out, "v6", blocks=20000)
    assert not out.exists()
    for label in (rm.REFERENCE, rm.BASELINE):
        rm.manifest.check_digest(source/(label+".pt"), rm.manifest.SOURCES[label])
    rm.bootstrap(source, out, "v6")
    with pytest.raises(ValueError, match="isolated"):
        rm.bootstrap(source, out, "v6")
    assert (source/"STOP").exists() and not (out/"STOP").exists()
    for label in (rm.REFERENCE, rm.BASELINE):
        assert (source/(label+".pt")).read_bytes() == (out/(label+".pt")).read_bytes()
    ck = torch.load(out/"latest.pt", weights_only=True)
    src = torch.load(source/"0080_train.pt", weights_only=True)
    assert ck["history"] == src["history"] and ck["origin"] == src["origin"]
    assert ck["plan"] == dict(src["plan"], block=7, cursor=0)
    assert torch.equal(ck["rng"], src["rng"])
    assert ck["contact_contract"]["template"] == "v6"
    assert (out/"recovery_credit.txt").read_text().strip() == "trip_v1"
    assert (out/"USE_PHYSX_DISPATCHER").is_file()


@pytest.mark.parametrize("template", ["v7", "v8"])
def test_restart_pins_contract_and_initial_pair(snapshot, monkeypatch, template):
    source, out = snapshot
    rm.bootstrap(source, out, template, blocks=8)
    ck = torch.load(out/"latest.pt", weights_only=True)
    a = NS(**json.loads((out/"config.json").read_text()), contact_contract=ck["contact_contract"],
           physx_dispatcher=True, physics_threads=4)
    a.out = out
    experiment = rm.Experiment.read(out)
    for change in (dict(contact_contract=None), dict(physics_threads=2),
                   dict(num_envs=4), dict(physx_dispatcher=False)):
        with pytest.raises(ValueError):
            rm.validate_resume(NS(**dict(vars(a), **change)), ck, "trip_v1", experiment)
    with pytest.raises(ValueError):
        rm.validate_resume(a, ck, None, experiment)
    monkeypatch.setattr(train_recovery, "load_drivers",
                        lambda args: (NS(to=lambda _:None), None, ck["origin"].copy()))
    env = NS(fuel_per_env=504, cameras=[None]*8)
    seeds = []
    def play(env, collector, navigator, actor, seed, assisted, stage, out, progress=None):
        seeds.append(seed)
        if len(seeds) == 2:
            raise RuntimeError("mock restart")
        episodes = [dict(handoffs=1, returns=1, cycles=1, verified=10, shots=10,
                         new_scores=9) for _ in range(2)]
        fields = [NS(path=[[0]*8]*201, motion=[], rows=[], result=e) for e in episodes]
        return fields, overnight.report(episodes)
    monkeypatch.setattr(overnight, "batch", play)
    monkeypatch.setattr(score_ppo, "update", lambda *args, recovery_credit:
                        dict(samples=1, recovery_credit=dict(mode=recovery_credit)))
    with pytest.raises(RuntimeError, match="mock restart"):
        overnight.worker(a, env)
    assert seeds == [137266,137267]
    overnight.worker(a, env)
    assert seeds[2:10] == list(range(137267,137274)) + [271730]
    result = torch.load(out/"latest.pt", weights_only=True)
    new = result["history"][80:]
    assert [r["kind"] for r in new] == ["train"]*8 + ["control","candidate"]*2
    assert all(r["contact_contract"] == result["contact_contract"] for r in new)
    assert all(r["neural_pair"]["reference"] == rm.reference() for r in new[-4:])
    assert new[-1]["comparison"]["neural_winner"] == rm.reference()
    result["history"][-1]["contact_contract"] = None
    with pytest.raises(ValueError):
        rm.validate_resume(a, result, "trip_v1", experiment)


@pytest.mark.parametrize("template,overlay", [
    ("v9", "fuel_skirt_retry_v1"),
    ("v10", "fuel_skirt_retry_clearance_v1"),
])
def test_overlay_child_preserves_training_and_restarts_both_sides(snapshot, monkeypatch, tmp_path,
                                                                 template, overlay):
    from scripts.rl import neural_selection, rollover_match as handoff, unified_trial

    source, parent = snapshot
    rm.bootstrap(source, parent, "v8")
    scene = rm.configure
    def configure(folder, cfg):
        contract = scene(folder, cfg)
        if contract["template"] == template:
            contract["overlay"] = overlay
        return contract
    monkeypatch.setattr(rm, "configure", configure)
    monkeypatch.setattr(rm, "GUARDED_TEMPLATE", ("original.usd", "example"))
    ck = torch.load(parent/"latest.pt", weights_only=True)
    model, opt = unified_trial.restore(ck, restore_rng=False)
    # An actual Adam update distinguishes the candidate from the reference.
    next(model.parameters()).sum().backward()
    opt.step()
    ck.update(policy=model.state_dict(), optimizer=opt.state_dict())
    for n in range(81,89):
        label = f"{n:04d}_train"
        row = dict(label=label, kind="train", block=7, pace=rm.COLLECTION, seed=137266+n-81,
                   contact_contract=ck["contact_contract"], ppo=dict(recovery_credit=dict(mode="trip_v1")))
        if n == 81:
            row["training_restart"] = dict(**rm.reference(), neural_selection=dict(reason="repaired_branch"))
        ck["history"].append(row)
        ck["plan"].update(cursor=n-80, serial=n, updates=n-24)
        torch.save(ck, parent/(label+".pt"))
        rm.manifest.write_json(parent/(label+".json"), dict(summary=row))
    (parent/"metrics.jsonl").write_text("".join(json.dumps(r)+"\n" for r in ck["history"]))
    marker = parent/"0088_train.pt"
    monkeypatch.setattr(rm, "ROLLOVER_SHA256", rm.manifest.digest(marker))
    # Ignore a newer partial validation. Source artifacts must stay untouched.
    (parent/"latest.pt").write_bytes(b"later comparison")
    out = tmp_path/"child"
    argv = handoff.rollover(parent, out, template=template)
    assert argv[1] == str(out.resolve()) and (parent/"latest.pt").read_bytes() == b"later comparison"
    assert (out/marker.name).read_bytes() == marker.read_bytes()
    assert not (out/"STOP").exists()
    with pytest.raises(ValueError, match="isolated"):
        handoff.rollover(parent, out)
    new = torch.load(out/"latest.pt", weights_only=True)
    assert new["history"] == ck["history"] and new["plan"] == ck["plan"]
    torch.testing.assert_close(new["policy"], ck["policy"], rtol=0, atol=0)
    torch.testing.assert_close(new["optimizer"], ck["optimizer"], rtol=0, atol=0)
    assert torch.equal(new["rng"], ck["rng"])
    info = json.loads((out/"branch.json").read_text())
    assert info["pending_validation"] is True
    assert info["first_seed"] == 271730 and info["first_train_seed"] == 137274
    contract = new["contact_contract"]
    assert contract == dict(version=1, template=template, sha256="example", overlay=overlay)
    args = NS(out=out, blocks=12, num_envs=2, physx_dispatcher=True, physics_threads=4,
              contact_contract=contract, train_batches=8, seed=37210)
    experiment = rm.Experiment.read(out)
    def check():
        return rm.validate_resume(args, new, "trip_v1", experiment)
    assert check() == new["match_branch"]
    contract["overlay"] = "fuel_skirt_retry_v1" if template == "v10" else "fuel_skirt_retry_clearance_v1"
    with pytest.raises(ValueError):
        check()
    contract["overlay"] = overlay
    pair, _ = neural_selection.evaluation_pair(out, new["history"], 0, new["origin"], model)
    assert pair == dict(reference=rm.reference(), candidate=info["reference"])
    new["plan"]["cursor"] = 0
    with pytest.raises(ValueError):
        check()
    new["plan"]["cursor"] = 8
    new["history"][84]["seed"] += 1
    with pytest.raises(ValueError):
        check()
    new["history"][84]["seed"] -= 1
    control = dict(contact_contract=contract, kind="control", seed=271730, neural_pair=pair)
    new["history"].append(control)
    new["plan"].update(serial=89, cursor=9, eval_fields=2)
    assert check() == new["match_branch"]
    control["seed"] += 1
    with pytest.raises(ValueError):
        check()
    control.update(seed=271730, contact_contract=ck["contact_contract"])
    with pytest.raises(ValueError):
        check()
    config = json.loads((parent/"config.json").read_text())
    rm.manifest.write_json(parent/"config.json", dict(config, seed=17))
    with pytest.raises(ValueError):
        handoff.rollover(parent, tmp_path/"wrong-seed")
    assert not (tmp_path/"wrong-seed").exists()
    rm.manifest.write_json(parent/"config.json", config)
    marker.write_bytes(b"untrusted")
    with pytest.raises(ValueError):
        handoff.rollover(parent, tmp_path/"wrong-digest")
    assert not (tmp_path/"wrong-digest").exists()
