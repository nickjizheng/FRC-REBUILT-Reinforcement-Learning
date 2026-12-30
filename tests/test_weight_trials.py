from types import SimpleNamespace as NS
import pytest
from scripts.rl import train_team as trainer

def test_seeded_frozen_trial_cannot_change_training_or_layout():
    layout = dict(first_index=163,official_only=True)
    args = NS(seed=9901,layout_plan=layout)
    assert trainer.match_settings(args,229) == ("match",True,False,0,1599,10130)
    args.rollout_only=True
    assert trainer.match_settings(args,229)[1] is True
    args.evaluation_seed=10234
    assert trainer.match_settings(args,229)==("match",False,False,0,1599,10234)
    for bad in (dict(rollout_only=False),dict(layout_plan=None),dict(evaluation_seed=-1)):
        with pytest.raises(ValueError):
            trainer.match_settings(NS(**dict(vars(args),**bad)),229)
    with pytest.raises(ValueError):
        trainer.match_settings(args,1)


def test_actor_edit_isolated_and_only_softens_the_team_leave_correction():
    import torch
    from frc_rebuilt.rl.team_ppo import TeamPolicy
    from scripts.rl.edit_team_leave import candidate
    torch.manual_seed(12)
    model = TeamPolicy(63)
    with torch.no_grad():
        model.options.weight.normal_(0,.04)
        model.options.bias.fill_(.12)
    old = {k:p.clone() for k,p in model.state_dict().items()}
    inputs = (torch.randn(36,3,63),torch.rand(36,3,3),torch.randn(36,3,3),
              torch.ones((36,3,4),dtype=torch.bool))
    drive,flags,value=model(*inputs)
    edited=candidate(model.state_dict())
    assert all(torch.equal(t,model.state_dict()[k]) for k,t in old.items())
    for k,t in old.items():
        if k in ("options.weight","options.bias"):
            assert torch.equal(t[[0,2]],edited[k][[0,2]])
            assert torch.equal(t[1]*.8,edited[k][1])
        else:
            assert torch.equal(t,edited[k])
    model.load_state_dict(edited)
    new,out,v=model(*inputs)
    assert torch.equal(value,v) and torch.equal(drive.loc,new.loc) and torch.equal(drive.scale,new.scale)
    assert torch.equal(flags.logits[...,[0,2]],out.logits[...,[0,2]])
    prior=inputs[2][...,1]
    torch.testing.assert_close(out.logits[...,1],.8*flags.logits[...,1]+.2*prior)
    agree=(flags.logits[...,1]>0)==(prior>0)
    assert ((out.logits[...,1][agree]>0)==(prior[agree]>0)).all()
    with pytest.raises(ValueError):
        candidate({"options.weight":torch.ones(3,32),"options.bias":torch.ones(3)})
