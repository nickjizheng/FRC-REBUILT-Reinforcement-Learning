"""Physical delivery incentives and opt-in, learned V5 timing."""
import copy
from types import SimpleNamespace
import numpy as np
import pytest
import torch

from frc_rebuilt.rl import score_ppo as ppo
from scripts.rl import pile_trial
from scripts.rl.overnight import Points


def test_delivered_load_bonus_requires_fresh_scored_retained_ids_and_never_credits_twice():
    p = Points(range(8), capacity=70)
    p.depart(range(65))
    assert p.components["full_load"] == 0
    p.arrive(range(64), {8})
    # Preload, already-scored, lost, unrelated and one new load ID.
    ever = {0,8,64,77,10}
    p.observe([],5,5,"shoot",ever)
    assert 1.5 < p.components["full_load"] <= 2.
    paid = p.components["full_load"]
    p.observe([],5,5,"shoot",ever)
    p.observe([],6,6,"shoot",ever)
    assert p.components["full_load"] == paid
    assert p.components["goals"] == 60 and p.components["miss"] == 0
    p.depart(range(65))
    p.observe([],7,7,"return",ever | {15})
    assert p.components["full_load"] == paid


def test_soft_occupancy_bonus_saturates_and_lost_balls_do_not_help():
    def bonus(load, arrived, capacity=70):
        p = Points([],capacity=capacity)
        p.depart(range(load))
        p.arrive(range(arrived),set())
        p.observe([],1,1,"shoot",{0})
        return p.components["full_load"]
    assert 0 < bonus(35,35) < bonus(53,53) < bonus(63,63) <= bonus(67,67)
    assert bonus(67,67) == bonus(71,71) == 2.
    assert bonus(65,30) == bonus(30,65) == bonus(30,30)
    assert bonus(65,65,capacity=None)==0


def optimizer(model):
    core = [p for k,p in model.named_parameters() if k.startswith(
        ("actor.", "critic.", "encoder.", "log_std."))]
    return torch.optim.Adam([dict(params=core), *ppo.option_groups(model)],lr=.0009)


def test_fullness_changes_only_leave_and_preserves_endgame_and_slow_pickup():
    parent=ppo.CollectionScorePolicy(piles=True)
    m=copy.deepcopy(parent)
    m.enable_fullness(70)
    x=torch.zeros(7,96)
    x[:,8]=torch.tensor([35,35,35,55,63,66,70])/64.
    x[1,10]=.85  # long idle
    x[2,24]=.99  # last moments
    before=parent.distribution(x,"leave")[0]
    after=m.distribution(x,"leave")[0]
    delta=after.logits-before.logits
    assert delta[0] < -2 and delta[0] < delta[1] < 0
    assert -.1 < delta[2] <= 0
    assert delta[3] < delta[4] < 0 < delta[5] < delta[6]
    assert ((after.probs>0)&(after.probs<1)).all()
    for k in m.kinds:
        if k!="leave":
            np.testing.assert_array_equal(ppo.decide(parent,x[0],k,False)[0],
                                          ppo.decide(m,x[0],k,False)[0])


def test_productive_pass_still_gets_strong_signal_at_five_sixths_full():
    net=ppo.CollectionScorePolicy()
    net.enable_fullness(72)
    x=torch.zeros(3,32)
    x[:,8]=torch.tensor([60.,65.,68.])/64
    x[:,12]=.6
    delta=net.fullness(x).detach().flatten()
    assert delta[0]<-4. and delta[0]<delta[1]<0<delta[2]


def test_activation_checkpoints_and_rollback_preserve_old_actor_and_optimizer(tmp_path):
    plan=SimpleNamespace(block=6,stage=3,serial=77,eval_fields=0)
    out=tmp_path/"run"
    notes=tmp_path/"run-audit"
    notes.mkdir()
    model=ppo.CollectionScorePolicy(piles=True)
    opt=optimizer(model)
    def save():
        return copy.deepcopy(dict(policy=model.state_dict(),optimizer=opt.state_dict()))
    def step():
        x=torch.zeros(96)
        x[8]=.65
        x[12]=.7
        rows=[(ppo.decide(model,x,k)[1],i+4.,2) for i,k in enumerate(model.kinds)]
        assert ppo.update(model,opt,[rows],epochs=1)["ratio"]==pytest.approx(1.,abs=1e-5)
    step()
    prior=save()
    assert not pile_trial.activate_fullness(out,plan,[],model,opt)
    (notes/"full_load.json").write_text('{"version":1,"capacity":70,"min_serial":78,"max_block":6}')
    assert pile_trial.activate_fullness(out,plan,[],model,opt)
    assert not pile_trial.activate_fullness(out,plan,[],model,opt)
    for k,v in prior["policy"].items():
        assert torch.equal(v,model.state_dict()[k])
    old=model.fullness.weight.detach().clone()
    step()
    assert not torch.equal(old,model.fullness.weight)
    assert opt.state[model.fullness.weight]["step"]==1
    active=save()
    model,opt=pile_trial.restore(model,opt,prior)
    assert model.fullness is None and model.pile is not None
    assert not pile_trial.activate_fullness(out,plan,[{"full_load":70}],model,opt)
    assert len(opt.param_groups)==len(prior["optimizer"]["param_groups"])
    model,opt=pile_trial.restore(model,opt,active)
    assert model.fullness.capacity.item()==70
    assert opt.state[model.fullness.weight]["step"]==1
    step()


@pytest.mark.parametrize("mode",["blocked","rotating","noise","parking","legacy"])
def test_blocked_yaw_can_request_learned_escape_without_interrupting_motion(mode):
    from scripts.rl.overnight import Driver, COLLECTION
    def actor(x,k):
        if k=="escape":
            return np.array([-.4,.5,.1]),k
        assert k=="return"
        return np.array([.04,-.31,.63]),k
    actor.turn_recovery=mode!="legacy"
    slot=SimpleNamespace(controller=SimpleNamespace(magazine=[]))
    d=Driver(slot,actor,0,"official",False,99,COLLECTION)
    d.enter("return",0)
    d.handoff_x=.1
    s=np.zeros(30,np.float32)
    s[3]=1.
    img=np.zeros((5,160,160),np.float32)
    for t in range(12):
        turn=-.63 if mode=="noise" and t%2 else .63
        angle=.04*(t-12) if mode=="rotating" else 0.
        d.path.append([t,"return",0.,0.,55,0,0,.04,-.31,turn])
        d.motion.append([np.sin(angle),np.cos(angle),0.,0.,0.])
    cmd=d.return_command(s,img,12,mode!="parking")
    if mode=="blocked":
        np.testing.assert_allclose(cmd[:3],[-.4,.5,.1])
        assert d.events[-1]["yaw_effort"]==pytest.approx(.63)
    else:
        np.testing.assert_allclose(cmd[:3],[.04,-.31,.63])


def test_turn_recovery_uses_frozen_source_for_each_side_of_the_pair():
    from scripts.rl.pile_trial import turn_recovery
    hist=[dict(label="0068_train",kind="train"),
          dict(label="0078_train",kind="train",full_load=72),
          dict(label="0080_train",kind="train",full_load=72,turn_recovery=True)]
    pair=dict(reference=dict(source="0068_train"),candidate=dict(source="0080_train"))
    assert turn_recovery(hist,"train",None,72)
    assert not turn_recovery(hist,"train",None,None)
    assert not turn_recovery(hist,"control",pair,72)
    assert turn_recovery(hist,"candidate",pair,72)
    pair["candidate"]["source"]="0078_train"
    assert not turn_recovery(hist,"candidate",pair,72)
