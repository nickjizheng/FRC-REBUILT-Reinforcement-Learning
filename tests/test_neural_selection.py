"""Two neural checkpoints are compared independently of the hybrid score."""
import copy
import hashlib
import json

import pytest
import torch

from frc_rebuilt.rl.cycle_pace import COLLECTION
from scripts.rl.overnight import Plan, report
from scripts.rl.training_restart import maybe_restart


def save(path, data):
    path.write_text(json.dumps(data))


def matches(scores):
    episodes, paths = [], []
    for slot, score in enumerate(scores):
        episodes.append(dict(slot=slot, layout=("official","random")[slot], shots=score,
                             verified=score, new_scores=score, preload_scores=0, repeat_scores=0,
                             returns=1, handoffs=1, cycles=1, duration=159.9, reason="unloaded"))
        paths.append([[i, ("exit" if i < 20 else "return" if i < 50 else "shoot"),
                       0, 0, 8, score if i>52 else 0, score if i>55 else 0] for i in range(1600)])
    return dict(episodes=episodes, paths=paths)


@pytest.fixture
def contest(tmp_path):
    out=tmp_path/"run"
    out.mkdir()
    side=tmp_path/"run-audit"
    diag=side/"historical_eval"
    diag.mkdir(parents=True)
    model = torch.nn.Linear(2, 1)
    opt = torch.optim.Adam(model.parameters(), lr=.03)
    history, refs = [], []
    for i in (1,2):
        model(torch.ones(2)).sum().backward()
        opt.step()
        label=f"{i:04d}_train"
        history.append(dict(block=5,label=label,stage="match",kind="train",pace=COLLECTION,
                            seed=i,assisted=False,trials=2,verified=300))
        path=out/(label+".pt")
        torch.save(dict(origin={},architecture=COLLECTION,history=history,policy=model.state_dict(),
                        optimizer=opt.state_dict()),path)
        refs.append(dict(source=label,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    save(side/"neural_selection.json",dict(after_block=5, current=refs[1], previous=refs[0]))
    save(diag/"compare.json",dict(block=5,**refs[0]))
    for seed in (901,902):
        for kind in ("control","candidate"):
            label=f"{len(history)+1:04d}_{kind}"
            doc=matches([40,50] if kind=="control" else [120,100])
            row=dict(block=5,label=label,stage="match",kind=kind,seed=seed,assisted=False,
                     pace="baseline" if kind=="control" else COLLECTION,
                     physics_threads=4,physx_dispatcher=True,**report(doc["episodes"]))
            if label=="0006_candidate":
                row["comparison"]=dict(accepted=True)
            history.append(row)
            save(out/(label+".json"),dict(summary=row,**doc))
            if kind=="candidate":
                old=matches([180,160] if seed==901 else [130,140])
                info=dict(stage="match",kind="historical_eval",seed=seed,assisted=False,
                          pace=COLLECTION,physics_threads=4,physx_dispatcher=True,
                          paired_with=label,**refs[0],**report(old["episodes"]))
                save(diag/(label+".json"),dict(summary=info,**old))
    return out,Plan(stage=3,block=6,serial=len(history)),history,{},COLLECTION,model,opt


def test_neural_comparison_overrides_hybrid_win_and_restores_exact_adam_once(contest):
    out, plan, history, _, _, model, opt = contest
    rng=torch.get_rng_state()
    before=copy.deepcopy(model.state_dict())
    for attempt in range(2):
        new, updated, detail=maybe_restart(*contest)
        assert detail and detail["source"]=="0001_train"
        assert detail["neural_selection"]["previous"]==[180,160,130,140]
        assert detail["neural_selection"]["current"]==[120,100,120,100]
        assert int(updated.state[new.weight]["step"])==1
        assert int(opt.state[model.weight]["step"])==2
        assert torch.equal(model.weight,before["weight"]) and torch.equal(torch.get_rng_state(),rng)
    history.append(dict(block=6,kind="train",pace=COLLECTION,training_restart=detail))
    plan.cursor=1
    plan.serial+=1
    assert maybe_restart(*contest)==(model,opt,None)


def test_current_can_win_after_hybrid_rollback(contest):
    out,_,history,_,_,model,opt=contest
    history[-1]["comparison"]["accepted"]=False
    for row in history[3::2]:
        doc=matches([198,200])
        row.update(report(doc["episodes"]))
        save(out/(row["label"]+".json"),dict(summary=row,**doc))
    with torch.no_grad():
        model.weight.zero_()
    new,updated,detail=maybe_restart(*contest)
    assert detail and detail["source"]=="0002_train"
    assert torch.count_nonzero(new.weight)>0 and int(updated.state[new.weight]["step"])==2


@pytest.mark.parametrize("issue",["incomplete","same_seed","digest","slots","timing","fields",
                                  "shots","ledger","threads","overlap","wrong_source","ancestry"])
def test_invalid_neural_pairs_never_select(contest,issue):
    out,plan,h,origin,_,model,opt=contest
    folder=out.parent/"run-audit"/"historical_eval"
    path=folder/"0006_candidate.json"
    data=json.loads(path.read_text())
    info=data["summary"]
    if issue=="same_seed":info["seed"]=901
    if issue=="digest":info["sha256"]="a"*64
    if issue=="slots":data["episodes"].reverse()
    if issue=="timing":data["paths"][0].pop()
    if issue=="fields":info["trials"]=1
    if issue=="threads":info["physics_threads"]=2
    if issue=="shots":info["shots"]=10
    if issue=="ledger":data["episodes"][1]["new_scores"]=0
    if issue=="overlap":h[1]["seed"]=902
    if issue=="wrong_source":info["source"]="0002_train"
    if issue=="ancestry":origin["other"]=1
    save(path,data)
    if issue=="incomplete":path.unlink()
    with pytest.raises((ValueError,RuntimeError,FileNotFoundError)):
        maybe_restart(*contest)


@pytest.mark.parametrize("wins",[False,True])
def test_later_worker_pairs_neural_weights_across_restart_and_preserves_release(tmp_path,monkeypatch,wins):
    from types import SimpleNamespace as NS
    import numpy as np
    from scripts.rl import overnight, train_recovery
    from frc_rebuilt.rl.score_ppo import CollectionScorePolicy, option_groups, decide

    out=tmp_path/"run"
    out.mkdir()
    save(out/"cycle_plan.json",dict(challenger=COLLECTION,physics_threads=4))
    origin=dict(version="score_v1",seed=44,train_batches=1)
    monkeypatch.setattr(train_recovery,"load_drivers",lambda _: (NS(to=lambda device:None),None,{}))
    torch.manual_seed(21)
    release=CollectionScorePolicy()
    history=[]
    def checkpoint(model,block,ref=None):
        params=[p for k,p in model.named_parameters() if k.startswith(("actor.","critic.","encoder.","log_std."))]
        opt=torch.optim.Adam([dict(params=params),*option_groups(model)],lr=.0009)
        model.direct[0].weight.square().sum().backward()
        opt.step()
        label=f"{len(history)+1:04d}_train"
        row=dict(label=label,block=block,stage="match",pace=COLLECTION,kind="train",seed=44+block)
        if ref:
            row["training_restart"]=dict(**ref,neural_selection=dict(winner="previous"))
        history.append(row)
        data=dict(plan=vars(Plan(stage=3,block=block,cursor=1,serial=len(history))),
                  history=history,origin=origin,architecture=COLLECTION,policy=model.state_dict(),
                  optimizer=opt.state_dict(),champion=release.state_dict(),champion_opt={},
                  champion_pace="baseline",rng=torch.get_rng_state())
        path=out/(label+".pt")
        torch.save(data,path)
        torch.save(data,out/"latest.pt")
        return dict(source=label,sha256=hashlib.sha256(path.read_bytes()).hexdigest())

    reference=CollectionScorePolicy()
    candidate=CollectionScorePolicy()
    ref=checkpoint(reference,5)
    current=checkpoint(candidate,6,ref)
    seen=[]
    class SimError(Exception):pass
    def rollout(env,collector,navigator,actor,seed,assisted,stage,out,progress):
        assert stage==3 and not assisted and actor.pace==COLLECTION
        if len(seen)==1 and not getattr(rollout,"interrupted",False):
            rollout.interrupted=True
            raise SimError
        is_ref=len(seen)%2==0
        state=np.full(32,.21,dtype=np.float32)
        for kind in ("return","leave","intent"):
            expected=decide(reference if is_ref else candidate,state,kind,explore=False)[0]
            np.testing.assert_equal(actor(state,kind)[0],expected)
        seen.append(seed)
        doc=matches([110,140] if is_ref else ([160,165] if wins else [80,90]))
        fields=[NS(path=p,result=e,motion=[]) for e,p in zip(doc["episodes"],doc["paths"])]
        return fields,report(doc["episodes"])
    monkeypatch.setattr(overnight,"batch",rollout)
    args=NS(out=out,seed=44,train_batches=1,num_envs=2,blocks=7,physics_threads=4,physx_dispatcher=True)
    env=NS(fuel_per_env=504,cameras=[None]*8)
    with pytest.raises(SimError):
        overnight.worker(args,env)
    overnight.worker(args,env)
    assert seen==[271630,271630,271631,271631]
    result=torch.load(out/"latest.pt",weights_only=True)
    for row in result["history"][-4:]:
        assert row["neural_pair"]==dict(reference=ref,candidate=current)
        assert row["pace"]==COLLECTION
    assert result["history"][-1]["comparison"]["neural_winner"]==(current if wins else ref)
    assert result["champion_pace"]=="baseline" and result["champion_opt"]=={}
    for key,value in release.state_dict().items():
        assert torch.equal(value,result["champion"][key])
        assert torch.equal((candidate if wins else reference).state_dict()[key],result["policy"][key])
    chosen=torch.load(out/((current if wins else ref)["source"]+".pt"),weights_only=True)
    for k,v in chosen["optimizer"]["state"].items():
        for name,tensor in v.items():
            assert torch.equal(tensor,result["optimizer"]["state"][k][name])
