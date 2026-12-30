"""Independent value fitting must not replay actor actions or change checkpoint units."""
import copy
import json

import numpy as np
import pytest
import torch

from frc_rebuilt.rl import team_ppo as ppo


def scene():
    torch.manual_seed(101)
    m=ppo.TeamPolicy(9)
    opt=torch.optim.Adam(m.parameters(),lr=.0003)
    x=np.arange(27,dtype=np.float32).reshape(3,9)/30.
    rows=[(m.act(x+t/10),np.array([2.,0.,4.]),1) for t in range(18)]
    ppo.update(m,opt,rows)
    return m,opt,x


def test_critic_fit_keeps_value_units_and_actor_moments():
    m,opt,x=scene()
    before=m.act(x,explore=False)
    state=copy.deepcopy(opt.state[m.actor[0].weight])
    assert m.context[0].weight in opt.state
    ppo.enable_value_fit(m,opt)
    assert m.context[0].weight not in opt.state and m.critic[-1].bias not in opt.state
    for key,v in state.items():
        assert torch.equal(opt.state[m.actor[0].weight][key],v)
    after=m.act(x,explore=False)
    for k in ("value","logp","raw"):
        assert torch.equal(getattr(before,k),getattr(after,k))
    rows=[(m.act(x+t/70),np.array([3.,1.,2.]),1) for t in range(20)]
    stats=ppo.update(m,opt,rows,epochs=1)
    assert stats["ratio"]==pytest.approx(1.)
    assert opt.state[m.actor[0].weight]["step"]==5
    assert opt.state[m.critic[0].weight]["step"]==24
    assert opt.param_groups[0]["lr"]==pytest.approx(.0003)
    assert stats["value_fit"]["mae_after"] < stats["value_fit"]["mae_before"]
    assert stats["value_fit"]["mae_after"]>0
    assert stats["value_fit"]["target_mean"]==pytest.approx(stats["mean_return"])
    assert stats["value_fit"]["value_before"]==pytest.approx(torch.stack([s.value for s,_,_ in rows]).mean().item())
    json.dumps(stats,allow_nan=False)
    ppo.enable_value_fit(m,opt)
    assert opt.state[m.critic[0].weight]["step"]==24


def test_value_fit_restores_raw_value_units_and_optimizer_on_resume(tmp_path):
    m,opt,x=scene()
    ppo.enable_value_fit(m,opt)
    rows=[(m.act(x+t/90),np.array([3.,1.,2.]),1) for t in range(25)]
    ppo.update(m,opt,rows)
    torch.save((m.state_dict(),opt.state_dict()),tmp_path/"state.pt")
    weights,state=torch.load(tmp_path/"state.pt",map_location="cpu",weights_only=True)
    other=ppo.TeamPolicy(9)
    other.load_state_dict(weights,strict=True)
    opt2=torch.optim.Adam(other.parameters())
    opt2.load_state_dict(state)
    assert torch.equal(m.act(x).value,other.act(x).value)
    ppo.enable_value_fit(other,opt2)
    more=[(m.act(x+t/80),np.array([1.,0.,2.]),1) for t in range(16)]
    one,two=ppo.update(m,opt,more),ppo.update(other,opt2,more)
    assert one==two
    assert opt2.state[other.critic[-1].weight]["step"]==48
    assert opt2.state[other.actor[0].weight]["step"]==12
    for a,b in zip(m.parameters(),other.parameters(),strict=True):
        assert torch.equal(a,b)


def test_no_leak_from_critic_into_actor_or_zero_variance_report():
    m,opt,x=scene()
    ppo.enable_value_fit(m,opt)
    rows=[(m.act(x,mask=np.zeros((3,4))),np.zeros(3),1) for _ in range(7)]
    stats=ppo.update(m,opt,rows,epochs=1)
    assert opt.state[m.actor[0].weight]["step"]==4 and stats["samples"]==0
    assert stats["value_fit"]["explained_before"] is None
    assert stats["value_fit"]["explained_after"] is None
    json.dumps(stats,allow_nan=False)


def test_bad_scale_rejected_before_any_update():
    m,opt,x=scene()
    opt.param_groups[0]["team_value_scale"]=17
    with pytest.raises(ValueError,match="scale"):
        ppo.update(m,opt,[(m.act(x),np.ones(3),1)])
    assert opt.state[m.actor[0].weight]["step"]==4


def test_value_passes_cannot_change_an_active_actor(monkeypatch):
    m,opt,x=scene()
    ppo.enable_value_fit(m,opt)
    ref,other=copy.deepcopy((m,opt))
    rows=[(m.act(x+t/10),np.array([4.,1.,3.]),1) for t in range(12)]
    ppo.update(m,opt,rows,epochs=1)
    monkeypatch.setattr(ppo,"_fit_value",lambda *a: {})
    ppo.update(ref,other,rows,epochs=1)
    for name,p in m.named_parameters():
        if name.startswith(("critic.","context.")):
            continue
        q=ref.get_parameter(name)
        assert torch.equal(p,q)
        for k,v in opt.state[p].items():
            assert torch.equal(v,other.state[q][k])


def test_failed_value_pass_restores_scale_and_learning_rate(monkeypatch):
    m,opt,x=scene()
    ppo.enable_value_fit(m,opt)
    saved=m.critic[-1].weight.detach().clone()
    rows=[(m.act(x),np.array([1.,0.,2.]),1) for _ in range(3)]
    step=opt.step
    def fail_critic():
        if m.critic[-1].weight.grad is not None:
            raise RuntimeError("test interruption")
        step()
    monkeypatch.setattr(opt,"step",fail_critic)
    with pytest.raises(RuntimeError,match="test interruption"):
        ppo.update(m,opt,rows,epochs=1)
    assert opt.param_groups[0]["lr"]==pytest.approx(.0003)
    assert torch.equal(saved,m.critic[-1].weight)
