"""Camera attention must actually be part of the PPO distribution and checkpoint."""
import copy
import numpy as np
import pytest
import torch

from frc_rebuilt.rl import score_ppo as ppo


def vector(side=1., sine=0., cosine=1., rich=16.):
    x = np.zeros(96, np.float32)
    x[3:5] = sine, cosine
    x[8], x[24] = .55, .25
    if side:
        x[32:36] = rich, .88, .475*side, 3.28
        x[36:40] = 4., .80, -.60*side, 1.49
    return x


def optimizer(net):
    core = [p for k,p in net.named_parameters() if k.startswith(
        ("actor.", "critic.", "encoder.", "log_std."))]
    return torch.optim.Adam([dict(params=core), *ppo.option_groups(net)], lr=.0009)


def test_camera_attention_reverses_on_swap_and_rotates_into_field():
    model = ppo.CollectionScorePolicy(piles=True)
    def steer(x):
        return ppo.decide(model, x, "collect", explore=False)[0]
    left, right = steer(vector()), steer(vector(-1))
    assert left[1] > .2 and left[2] > .15
    np.testing.assert_allclose(right, left * [1,-1,-1], atol=1e-6)
    np.testing.assert_allclose(steer(vector(1,1,0)), [-left[1],left[0],left[2]], atol=1e-6)
    assert steer(vector(rich=1.))[1] < 0
    np.testing.assert_array_equal(steer(vector(0)), np.zeros(3))


def test_profitable_pickup_reduces_but_never_vetoes_leaving():
    net = ppo.CollectionScorePolicy(piles=True)
    x = torch.stack([torch.from_numpy(vector())]*5)
    x[:,12] = torch.tensor([0., .75, .75, .75, .75])
    x[2,8] = 1.
    x[3,24] = 1.
    x[4,32:] = 0
    base = ppo.CollectionScorePolicy()
    base.load_state_dict({k:v for k,v in net.state_dict().items() if not k.startswith("pile.")})
    a = net.distribution(x, "leave")[0]
    b = base.distribution(x[:,:32], "leave")[0]
    delta = a.logits - b.logits
    assert delta[1] < delta[4] < -.5
    assert delta[1] < delta[0] < 0
    assert delta[2] == 0 and delta[3] == 0
    assert ((a.probs > 0) & (a.probs < 1)).all()


def test_real_ppo_updates_attention_with_matching_likelihood_and_mixed_heads():
    torch.manual_seed(82)
    net = ppo.CollectionScorePolicy(piles=True)
    adam = optimizer(net)
    before = copy.deepcopy(net.pile.state_dict())
    rows = []
    for i,kind in enumerate(net.kinds):
        x = vector()
        if kind == "leave":
            x[12] = .8
        _, sample = ppo.decide(net, x, kind)
        rows.append((sample, (i+1.)*20, 1))
    result = ppo.update(net,adam,[rows],epochs=1)
    assert result["ratio"] == pytest.approx(1.,abs=1.e-5)
    for k,v in net.pile.state_dict().items():
        assert not torch.equal(before[k],v), k
    for param in net.pile.parameters():
        assert adam.state[param]["step"] == 1
    assert result["piles"]["collect"] == 1 and result["piles"]["visible"] == 1
    assert result["piles"]["mean_peak"] == 16
    for kind in net.kinds:
        if kind not in ("collect","leave"):
            x = vector()
            a = ppo.decide(net,x,kind,False)[0]
            x[32:] = 0.
            np.testing.assert_array_equal(a,ppo.decide(net,x,kind,False)[0])


def test_opt_in_preserves_adam_legacy_eval_and_rolls_back_without_rng_change(tmp_path):
    from scripts.rl.pile_trial import activate, restore, configure
    from types import SimpleNamespace
    out = tmp_path / "run"
    audit = tmp_path / "run-audit"
    audit.mkdir()
    current = ppo.CollectionScorePolicy()
    opt = optimizer(current)
    rows = [(ppo.decide(current,vector()[:32],kind)[1],10.,1) for kind in current.kinds]
    ppo.update(current,opt,[rows],epochs=1)
    legacy = copy.deepcopy(dict(policy=current.state_dict(),optimizer=opt.state_dict()))
    rng = torch.get_rng_state()
    plan = SimpleNamespace(block=6, stage=3, serial=76, eval_fields=0)
    assert not activate(out,plan,[],current,opt)
    (audit/"pile_trial.json").write_text('{"version":1,"min_serial":77,"max_block":7}')
    plan.eval_fields = 2
    assert not activate(out,plan,[],current,opt)
    plan.eval_fields = 0
    assert activate(out,plan,[],current,opt)
    assert not activate(out,plan,[],current,opt)
    assert len(opt.param_groups) == len(legacy["optimizer"]["param_groups"])+1
    assert torch.equal(rng,torch.get_rng_state())
    for k,v in legacy["policy"].items():
        assert torch.equal(v,current.state_dict()[k])
    test = copy.deepcopy(dict(policy=current.state_dict(),optimizer=opt.state_dict()))
    control = configure(ppo.CollectionScorePolicy(),legacy["policy"])
    control.load_state_dict(legacy["policy"], strict=True)
    for kind in current.kinds:
        x = vector(0)
        a = ppo.decide(control,x[:32],kind,False)[0]
        b = ppo.decide(current,x,kind,False)[0]
        np.testing.assert_array_equal(a,b)
    restored, opt = restore(current,opt,legacy)
    assert restored.pile is None
    assert set(restored.state_dict()) == set(legacy["policy"])
    for k,v in legacy["optimizer"]["state"].items():
        for key,t in v.items():
            assert torch.equal(t,opt.state_dict()["state"][k][key])
    assert not activate(out,plan,[{"pile_trial":1}],restored,opt)
    restored, opt = restore(restored,opt,test)
    assert restored.pile is not None
    assert len(opt.param_groups) == len(test["optimizer"]["param_groups"])
    # Constructing the bare control above consumes RNG. Restore must not.
    check = torch.get_rng_state()
    restore(restored,opt,legacy)
    assert torch.equal(check,torch.get_rng_state())


def test_driver_feeds_only_collection_heads_and_legacy_actors_stay_unchanged():
    from types import SimpleNamespace
    from scripts.rl.overnight import Driver, COLLECTION
    net = ppo.CollectionScorePolicy(piles=True)
    slot = SimpleNamespace(controller=SimpleNamespace(magazine=[]))
    pose = np.zeros(30,np.float32)
    pose[3] = 1
    image = np.zeros((5,160,160),np.float32)
    image[:,10:22,44:56] = np.asarray([.9,.8,.1,.15,1])[:,None,None]
    def actor(v,k):
        return ppo.decide(net,v,k,False)
    actor.piles = True
    d = Driver(slot,actor,0,"official",False,99,COLLECTION)
    d.enter("collect",0)
    d.loads = [15]
    d.gain = 0
    for k in ("collect","leave","intent","outbound"):
        d.decide(k,pose,np.zeros(6),image,0)
        state = d.tape.last.state
        assert state.shape == (96,)
        assert bool(state[32:].any()) == (k in ("collect","leave"))
    move = d.drive("collect",pose,np.zeros(6),image,0)
    assert move[1] > 0 and move[2] > 0
    other = d.drive("collect",pose,np.zeros(6),image[:,:,::-1],4)
    assert other[1] < 0 and other[2] < 0
    assert [v["tick"] for v in d.pile_views] == [0,0,0,4]
    assert [v["kind"] for v in d.pile_views] == ["collect","leave","collect","collect"]
    np.testing.assert_array_equal(d.pile_views[-1]["features"],d.tape.last.state.numpy())
    net = ppo.CollectionScorePolicy()
    actor.piles = False
    actor.log_piles = True
    d.decide("collect",pose,np.zeros(6),image,8)
    assert d.tape.last.state.shape == (32,)
    assert d.pile_views[-1]["tick"] == 8 and len(d.pile_views[-1]["features"]) == 96
    np.testing.assert_array_equal(d.pile_views[-1]["features"][:32],d.tape.last.state.numpy())
