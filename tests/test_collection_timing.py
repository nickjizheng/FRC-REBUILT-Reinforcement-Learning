"""Regression checks for the v5 pickup timing experiment."""
import copy
import json
import numpy as np
import pytest
import torch

from frc_rebuilt.rl import score_ppo as ppo
from scripts.rl.fit_collection import dataset, exposure, fit, opportunities


def trajectory():
    path=[[t, "exit" if t<10 else "collect" if t<80 else "return" if t<90 else "shoot",
           0.,t/10., int(t>=11)+int(t>=72)*20,0,0] for t in range(101)]
    path[-1][4:]=[0,21,20]
    events=[dict(t=t,phase=path[t][1]) for t in (0,10,80,90)]
    return dict(events=events,verified=20,shots=21,duration=10.),path


def test_fit_uses_past_features_and_weights_only_real_deliveries():
    ep,path=trajectory()
    (rows,rate),=opportunities(ep["events"],path)
    assert rate==2. and rows[0][0]==1/64. and rows[-1][0]==21/64.
    assert rows[0][-2:]==pytest.approx((5/150,15/1600))
    assert rows[-1][-2:]==pytest.approx((70/150,80/1600))
    path[80][4]=57
    path[-1][6]=0
    (changed,failed),=opportunities(ep["events"],path)
    assert rows[:-1]==changed[:-1] and failed==0.
    samples=exposure([(rows,rate),(changed,failed)])
    assert len(samples)==len(rows) and sum(y for x,y,w in samples)==1
    assert samples[-1][1:]==(1,rate)


def test_fit_separates_training_and_evaluation_and_only_reads_commits(tmp_path):
    ep,rows=trajectory()
    records=[]
    for label in ("0013_train","0037_train","0049_train","0056_train","0057_train",
                  "0035_control","0036_candidate","0022_train"):
        rec=dict(label=label,kind=label.split("_")[1],assisted=label=="0022_train")
        records.append(rec)
        data=dict(summary=rec,episodes=[ep],paths=[rows])
        if label=="0056_train":
            data=copy.deepcopy(data)
            data["episodes"][0]["verified"]=3
            data["paths"][0][-1][6]=3
        (tmp_path/(label+".json")).write_text(
            "do not read" if rec["kind"]!="train" or rec["assisted"] or label=="0057_train"
            else json.dumps(data))
    (tmp_path/"0030_train.json").write_text("uncommitted")
    (tmp_path/"metrics.jsonl").write_text("\n".join(map(json.dumps,records)))
    train,held,forecast,check,rate,sources,validation=dataset(tmp_path)
    assert sources==["0013_train","0049_train"] and validation==["0037_train","0056_train"]
    assert len(train)==len(held)==2 and len(forecast)==len(check)>0 and rate==2.
    weights,report=fit(tmp_path)
    json.dumps(report,allow_nan=False)
    assert weights["timing"]["weight"].shape==(1,7)
    assert weights["forecast"]["weight"].shape==(1,5)


def optimizer(model):
    original=set(ppo.ScorePolicy().state_dict())
    base=[p for k,p in model.named_parameters() if k in original]
    return torch.optim.Adam([dict(params=base),*ppo.option_groups(model)],lr=.0009)


def test_v4_v5_optimizer_preserves_control_and_complete_adam_state():
    torch.manual_seed(510)
    model=ppo.RecoveryScorePolicy()
    opt=optimizer(model)
    x=np.linspace(-.45,.6,32,dtype=np.float32)
    def train(net,adam):
        rows=[(ppo.decide(net,x,k)[1],(i+1.)*20,1) for i,k in enumerate(net.kinds)]
        return ppo.update(net,adam,[rows],epochs=1)
    train(model,opt)
    ck=dict(architecture="neural_return_v4",policy=model.state_dict(),
            champion=copy.deepcopy(model.state_dict()),optimizer=opt.state_dict(),
            champion_opt=copy.deepcopy(opt.state_dict()))
    weights=dict(timing=torch.nn.Linear(7,1).state_dict(),forecast=torch.nn.Linear(5,1).state_dict())
    state=torch.get_rng_state()
    ppo.add_collection(ck,weights)
    assert torch.equal(state,torch.get_rng_state())
    assert ppo.add_collection(ck,None) is ck
    net=ppo.CollectionScorePolicy()
    net.load_state_dict(ck["champion"])
    adam=optimizer(net)
    adam.load_state_dict(ck["champion_opt"])
    for name,param in model.named_parameters():
        restored=net.get_parameter(name)
        assert torch.equal(param,restored)
        for key,value in opt.state.get(param,{}).items():
            assert torch.equal(value,adam.state[restored][key])
    net.use_collection=False
    for flag in (False,True):
        model.learned_return=net.learned_return=flag
        model.use_pickup_value=net.use_pickup_value=flag
        for kind in model.kinds:
            np.testing.assert_array_equal(ppo.decide(model,x,kind,False)[0],ppo.decide(net,x,kind,False)[0])
    net.use_collection=True
    net.load_state_dict(ck["policy"])
    adam.load_state_dict(ck["optimizer"])
    before=copy.deepcopy(net.state_dict())
    stats=train(net,adam)
    assert stats["ratio"]==pytest.approx(1.,abs=1.e-5)
    assert stats["actor_delta"]["leave"]>0
    for key in ("timing.weight","forecast.weight","collection_mix"):
        assert not torch.equal(before[key],net.state_dict()[key])
        assert torch.equal(before[key],ck["champion"][key])
    assert torch.equal(before["pickup_value.weight"], net.pickup_value.weight)


def test_both_choices_trainable_for_low_and_high_loads_in_both_halves():
    net=ppo.CollectionScorePolicy()
    x=torch.zeros(4,32)
    x[:,8]=torch.tensor([1.,72.,1.,72.])/64
    x[:,24]=torch.tensor([.1,.1,.9,.9])
    x[:,13]=torch.tensor([0.,.05,.4,.2])
    dist,_=net.distribution(x,"leave")
    assert ((dist.probs>0)&(dist.probs<1)).all()
    dist.logits.sum().backward()
    assert net.timing.weight.grad[0,-1].item()!=0.
    assert net.timing.weight.grad[0,-2].item()!=0.
    assert net.actor["leave"].weight.grad.abs().sum()>0.
