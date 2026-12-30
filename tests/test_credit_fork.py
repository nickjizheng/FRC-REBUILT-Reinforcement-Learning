"""A new seed can reuse a verified policy without rewriting its predecessor."""
from types import SimpleNamespace as NS
import hashlib
import json

import pytest
import torch

from frc_rebuilt.rl import night_ladder as ladder


def stats(first, **changes):
    row=dict(first=first,end=first+7,train=430,evaluation=455,typical=432,score=624,
             recovery=41,blocked=5,loaded=0,low=364,rank=420,stage=2,
             speed=0,circle=0,home=False,variant="refine",eval_total=644,eval_floor=441)
    row.update(changes)
    return row


def test_sprint_keeps_a_useful_improvement_otherwise_runs_a_separate_credit_seed():
    assert ladder.keep_sprint(stats(227))
    assert not ladder.keep_sprint(stats(227,eval_total=600))
    assert not ladder.keep_sprint(stats(227,train=376))
    assert not ladder.keep_sprint(stats(227,eval_floor=320))
    assert not ladder.keep_sprint(stats(227,loaded=78))


def test_fork_rollbacks_never_pick_the_retired_weights():
    seed=stats(195)
    first=ladder.fork_plan(seed,[])
    assert first["restore"]==202 and first["restore_lane"]=="extra" and first["lr"]==.00015
    failed=stats(235,train=380)
    restart=ladder.fork_plan(seed,[failed])
    assert restart["restore"]==202 and restart["restore_lane"]=="extra"
    improved=stats(235,train=455,score=650,rank=440)
    hold=ladder.fork_plan(seed,[improved])
    assert hold["restore"] is None and hold["reference"]==242
    local=ladder.fork_plan(seed,[improved,stats(243,train=300)])
    assert local["restore"]==242 and "restore_lane" not in local


def setup_fork(root,monkeypatch):
    src=root/"extra"
    dst=root/"plus"
    src.mkdir()
    dst.mkdir()
    (dst/"night_plan.json").write_text(json.dumps(dict(version=1,first=227,lane="plus")))
    initial=dict(explore=False,index=202)
    (src/"0202_result.json").write_text(json.dumps(initial))
    source=torch.nn.Linear(1,1)
    adam=torch.optim.Adam(source.parameters(),lr=.0003)
    source(torch.ones(1,1)).sum().backward()
    adam.step()
    parent=src/"0202_team.pt"
    torch.save(dict(policy=source.state_dict(),optimizer=adam.state_dict(),next=203,
                    contract=dict(seed=209901,robots=3),result=initial),parent)
    sha=hashlib.sha256(parent.read_bytes()).hexdigest()
    (dst/"credit_fork.json").write_text(json.dumps(dict(version=1,first=235,checkpoint=202,sha256=sha)))
    monkeypatch.setattr(ladder,"summary",lambda d,i:stats(i,train=390 if d==dst else 431))
    child=torch.nn.Linear(1,1)
    opt=torch.optim.Adam(child.parameters(),lr=.0003)
    args=NS(out=dst,contract=dict(seed=309901,robots=3))
    return parent,source,child,opt,args


def test_replace_plus_at_boundary_preserves_old_parent(tmp_path,monkeypatch):
    parent,source,child,opt,args=setup_fork(tmp_path,monkeypatch)
    original=ladder.read(args.out/"credit_fork.json")
    previous=ladder.config_for(args.out,243)
    ck=torch.load(parent,weights_only=True)
    ck.update(next=243,result=dict(explore=False,index=242))
    seed=parent.with_name("0242_team.pt")
    torch.save(ck,seed)
    seed.with_name("0242_result.json").write_text(json.dumps(ck["result"]))
    new=dict(version=1,first=251,checkpoint=242,sha256=hashlib.sha256(seed.read_bytes()).hexdigest())
    (args.out/"credit_fork_0251.json").write_text(json.dumps(new))
    assert ladder.config_for(args.out,243)==previous
    assert ladder.read(args.out/"credit_fork.json")==original
    plan=ladder.begin(args,251,child,opt)
    assert plan["credit_parent"]==plan["restore"]==242
    assert plan["restore_lane"]=="extra" and torch.equal(child.weight,source.weight)
    assert ladder.read(args.out/"credit_fork.json")==new
    assert ladder.config_for(args.out,243)==previous
    assert ladder.begin(args,251,child,opt)==plan
    assert ladder.config_for(args.out,259)["credit_parent"]==242


def test_fork_keeps_seed_and_adam_and_restarts_mid_block_without_reloading(tmp_path,monkeypatch):
    parent,source,child,opt,args=setup_fork(tmp_path,monkeypatch)
    assert not ladder.config_for(args.out,227).get("credit_parent")
    plan=ladder.begin(args,235,child,opt)
    assert plan["credit_parent"]==202 and args.contract["seed"]==309901
    assert torch.equal(child.weight,source.weight) and opt.state[child.weight]["step"]==1
    assert opt.param_groups[0]["lr"]==.00015
    (args.out/"0235_result.json").write_text(json.dumps(dict(night_trial=plan)))
    with torch.no_grad():
        child.weight.add_(2.)
    assert ladder.begin(args,236,child,opt)==plan
    assert not torch.equal(child.weight,source.weight)


@pytest.mark.parametrize("bad",["hash","robots","foreign","cross_path"])
def test_reject_corrupted_or_incompatible_fork_before_model_mutation(tmp_path,monkeypatch,bad):
    parent,_,child,opt,args=setup_fork(tmp_path,monkeypatch)
    initial=child.weight.detach().clone()
    plan=ladder.config_for(args.out,235)
    if bad=="hash":
        parent.write_bytes(parent.read_bytes()+b'bad')
    if bad=="robots":
        args.contract['robots']=2
    if bad in ("foreign","cross_path"):
        plan.update({"restore_lane":"../outside"} if bad=="cross_path" else {"restore":218})
        (args.out/"night_trial_0235.json").write_text(json.dumps(plan))
    with pytest.raises(ValueError):
        ladder.begin(args,235,child,opt)
    assert torch.equal(initial,child.weight) and not opt.state


@pytest.mark.parametrize("keep",[False,True])
def test_wall_trial_can_earn_its_slot_and_decision_is_latched(tmp_path,monkeypatch,keep):
    d=tmp_path/"local159"
    d.mkdir()
    marker=dict(version=1,first=251,checkpoint=234,sha256="3"*64)
    (d/"credit_fork.json").write_text(json.dumps(marker))
    assert ladder._fork(d,243) is None
    fork=ladder._fork(d,251)
    monkeypatch.setattr(ladder,"summary",lambda path,first:stats(first))
    hist=[stats(235),stats(243,variant="wall_sweep",train=430 if keep else 390)]
    plan=ladder._choose(d,251,hist,fork)
    assert plan.get("credit_parent")== (None if keep else 234)
    if not keep:
        assert plan["restore_lane"]=="extra" and plan["restore"]==234
    (d/"night_trial_0251.json").write_text(json.dumps(plan))
    hist.append(stats(251,train=350 if keep else 450))
    again=ladder._choose(d,259,hist,fork)
    assert again.get("credit_parent")==plan.get("credit_parent")
    for change in (dict(first=235),dict(checkpoint=202),dict(first=259)):
        (d/"credit_fork.json").write_text(json.dumps(dict(marker,**change)))
        with pytest.raises(ValueError):
            ladder._fork(d,259)
