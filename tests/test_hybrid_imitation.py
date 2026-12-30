"""Hybrid commands are training labels, never a student input or steering fallback."""
import copy
import hashlib
import json

import numpy as np
import pytest
import torch

from scripts.rl.fit_hybrid_imitation import recorded_returns, label_trip
from frc_rebuilt.rl import score_ppo as ppo
from frc_rebuilt.rl.return_ppo import ReturnPolicy


def test_only_training_motion_and_observed_features(tmp_path):
    source=dict(label="0043_train",kind="train",assisted=False,stage="match",seed=37240)
    path=[[0,"collect",2.,1.,35,10,8],[1,"return",1.6,2.,37,10,8],
          [2,"return",1.2,1.9,38,10,8],[3,"shoot",.2,-5.,37,10,8]]
    motion=[[0.,1.,0.,0.,0.],[1.,0.,.5,-.1,.08],[1.,0.,.2,-.2,.1],[1.,0.,0.,0.,0.]]
    doc=dict(summary=source,paths=[path],motion=[motion])
    (tmp_path/"0043_train.json").write_text(json.dumps(doc))
    (tmp_path/"0043_control.json").write_text("must not read")
    (tmp_path/"0044_train.json").write_text("uncommitted")
    control=dict(source,label="0043_control",kind="control")
    (tmp_path/"metrics.jsonl").write_text("\n".join(map(json.dumps,(source,control))))
    (seed,obs),=recorded_returns(tmp_path,[43])
    assert seed==37240 and obs.shape==(2,9)
    np.testing.assert_allclose(obs[0],[.2,.25,1.,0.,.5,-.1,.08,37/64,.2])
    assert obs[1,8]==obs[0,0]
    saved=obs.copy()
    targets=label_trip(obs,ReturnPolicy())
    assert targets.shape==(2,3) and np.abs(targets).max()<=1.
    np.testing.assert_array_equal(obs,saved)
    with pytest.raises(ValueError,match="Unknown training split"):
        list(recorded_returns(tmp_path,[57]))
    with pytest.raises(ValueError,match="Missing committed"):
        list(recorded_returns(tmp_path,[44]))


def test_behavior_clone_loads_once_preserves_reference_and_unrelated_adam(tmp_path):
    torch.manual_seed(616)
    original=ppo.RecoveryScorePolicy()
    base=set(ppo.ScorePolicy().state_dict())
    def adam(model):
        original_params=[p for k,p in model.named_parameters() if k in base]
        return torch.optim.Adam([dict(params=original_params),*ppo.option_groups(model)],lr=.0009)
    opt=adam(original)
    x=np.arange(32,dtype=np.float32)/32
    ppo.update(original,opt,[[(ppo.decide(original,x,k)[1],100.,2) for k in original.kinds]],epochs=1)
    ck=dict(architecture="neural_return_v4",policy=original.state_dict(),
            champion=copy.deepcopy(original.state_dict()),optimizer=opt.state_dict(),
            champion_opt=copy.deepcopy(opt.state_dict()))
    old=copy.deepcopy(ck)
    torch.save(dict(timing=torch.nn.Linear(7,1).state_dict(),
                    forecast=torch.nn.Linear(5,1).state_dict()),tmp_path/"collection_v5.pt")
    assert "imitation" not in ppo.collection_weights(tmp_path)
    clone=ppo.NeuralScorePolicy().direct
    weights=tmp_path/"collection_imitation.pt"
    marker=tmp_path/"collection_imitation.json"
    torch.save(clone.state_dict(),weights)
    data=dict(ready=True,steps=920,best_step=760,sha256=hashlib.sha256(weights.read_bytes()).hexdigest())
    marker.write_text(json.dumps(dict(data,ready=False)))
    with pytest.raises(ValueError,match="stabilized"):
        ppo.collection_weights(tmp_path)
    marker.write_text(json.dumps(dict(data,sha256="wrong")))
    with pytest.raises(ValueError,match="changed"):
        ppo.collection_weights(tmp_path)
    marker.write_text(json.dumps(data))
    ppo.add_collection(ck,ppo.collection_weights(tmp_path))
    for k,v in old["champion"].items():
        assert torch.equal(ck["champion"][k],v)
        assert torch.equal(ck["policy"][k],clone.state_dict()[k[7:]] if k.startswith("direct.") else v)
    direct_ids=set(old["optimizer"]["param_groups"][1]["params"])
    assert direct_ids.issubset(old["optimizer"]["state"])
    assert set(ck["optimizer"]["state"])==set(old["optimizer"]["state"])-direct_ids
    assert set(ck["champion_opt"]["state"])==set(old["champion_opt"]["state"])
    net=ppo.CollectionScorePolicy()
    net.load_state_dict(ck["policy"],strict=True)
    fresh=adam(net)
    fresh.load_state_dict(ck["optimizer"])
    weights.unlink()
    marker.unlink()
    samples=[(ppo.decide(net,x,k)[1],20.*i,1) for i,k in enumerate(net.kinds)]
    ppo.update(net,fresh,[samples],epochs=1)
    assert any(not torch.equal(a,b) for a,b in zip(net.direct.parameters(),clone.parameters()))
    ck["policy"]=net.state_dict()
    updated=copy.deepcopy(ck["policy"])
    ppo.add_collection(ck,None)
    assert all(torch.equal(v,ck["policy"][k]) for k,v in updated.items())
