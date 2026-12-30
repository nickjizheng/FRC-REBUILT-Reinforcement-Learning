"""Four-camera policy tests. Synthetic scenes are inputs, never training labels in the simulator."""
import copy
import json
from types import SimpleNamespace as S

import numpy as np
import pytest
import torch

from frc_rebuilt.rl import score_ppo as ppo
from frc_rebuilt.rl.surround_policy import pack_surround
from scripts.rl import pile_trial
from scripts.rl.overnight import Driver, COLLECTION, PARK

DRIVING = ("opening", "outbound", "collect", "pickup_retry", "return", "escape", "return_retry")


def camera(clear=False):
    frame = np.zeros((5, 160, 160), np.float32)
    frame[4] = 1.
    for row in (48, 52, 56, 60):
        for offset in (3, 7):
            c = offset + (18 if clear else 0)
            for col in (79-c, 80+c):
                frame[:4, row-1:row+2, col-1:col+2] = np.array([.95, .82, .05, .13])[:,None,None]
    return frame


def vector(piles):
    x = np.zeros(96 if piles else 32, np.float32)
    x[4] = 1.
    return x


def optimizer(m):
    core = [p for k,p in m.named_parameters() if k.startswith(
        ("actor.", "critic.", "encoder.", "log_std."))]
    return torch.optim.Adam([dict(params=core), *ppo.option_groups(m)], lr=.0009)


def checkpoint(m, opt):
    return copy.deepcopy(dict(policy=m.state_dict(), optimizer=opt.state_dict()))


@pytest.mark.parametrize("piles", [False, True])
def test_new_camera_path_is_neutral_on_both_possible_winners(piles):
    m = ppo.CollectionScorePolicy(piles=piles)
    if piles:
        m.enable_fullness(72)
    x = vector(piles)
    before = {k: ppo.decide(m, x, k, explore=False) for k in m.kinds}
    rng = torch.get_rng_state()
    m.enable_navigation()
    assert torch.equal(torch.get_rng_state(), rng)
    for kind, (original, sample) in before.items():
        image = camera() if kind in DRIVING else None
        after, observed = ppo.decide(m, x, kind, explore=False, surround=image)
        np.testing.assert_array_equal(original, after)
        for key in ("raw", "logp", "value", "state"):
            assert torch.equal(getattr(sample, key), getattr(observed, key))
        assert (observed.frame is not None) == (kind in DRIVING)
        if image is not None:
            expected = pack_surround(image[None])[0]
            image.fill(0.)
            assert observed.frame.dtype == torch.uint8
            np.testing.assert_array_equal(observed.frame.numpy(), expected)


def test_no_missing_or_bad_camera_accepted_for_navigation():
    m = ppo.CollectionScorePolicy()
    m.enable_navigation()
    for image in (None, camera()[:3], np.full_like(camera(), np.nan)):
        with pytest.raises(ValueError):
            ppo.decide(m, vector(False), "return", surround=image)
    with pytest.raises(ValueError):
        m.distribution(torch.from_numpy(vector(False)), "return")
    with pytest.raises(ValueError):
        ppo.decide(m, vector(False), "fire", surround=camera())


def test_driver_uses_different_cells_for_identical_quadrant_inputs():
    m = ppo.CollectionScorePolicy(piles=True)
    m.enable_navigation()
    def actor(x, k, surround=None):
        return ppo.decide(m, x, k, False, surround=surround)
    actor.piles = actor.navigation = True
    pose = np.zeros(30, np.float32)
    pose[3] = 1.
    d = Driver(S(controller=S(magazine=[])), actor, 0, "official", False, 99, COLLECTION)
    d.handoff_x, d.motion_response = .25, (.01, .01)
    for kind in DRIVING:
        d.enter("return" if kind in ("return", "escape", "return_retry") else "exit", 0)
        d.decide(kind, pose, PARK, camera(), 1)
        a = d.tape.last
        d.decide(kind, pose, PARK, camera(True), 2)
        b = d.tape.last
        assert torch.equal(a.state[:13], b.state[:13])
        assert torch.equal(a.state[16:24], b.state[16:24])
        assert a.frame.shape == (5,160,160)
        assert not torch.equal(a.frame, b.frame)
    d.enter("collect", 3)
    d.loads, d.gain = [5], 0
    for kind in ("fire", "leave", "intent", "turn_early"):
        d.decide(kind, pose, PARK, camera(), 3)
        assert d.tape.last.frame is None
    assert all(len(e["features"]) == 96 for e in d.pile_views)


@pytest.mark.parametrize("piles", [False, True])
def test_map_ppo_replays_the_exact_frame_and_trains_spatial_weights(piles):
    torch.manual_seed(414)
    m = ppo.CollectionScorePolicy(piles=piles)
    m.enable_navigation()
    opt = optimizer(m)
    x = vector(piles)
    initial = copy.deepcopy(m.navigation.state_dict())
    def row(k, i):
        _, s = ppo.decide(m, x, k, surround=camera(i%2) if k in DRIVING else None)
        return s, float(i%11-3), i%4
    rows = [row(k,i) for i,k in enumerate(m.kinds)] + [row("return", i) for i in range(68)]
    stats = ppo.update(m, opt, [rows[:12], rows[12:]], epochs=1)
    assert stats["ratio"] == pytest.approx(1., abs=2.e-5)
    assert stats["clipped"] == 0.
    assert stats["navigation"]["frames"] == len(DRIVING)+68
    assert set(stats["navigation"]["heads"]) == set(DRIVING)
    for k in DRIVING:
        a = m.navigation.heads[k].weight
        assert torch.count_nonzero(a[:-1]) > 0
        assert int(opt.state[a]["step"]) == 1
    # A new on-policy batch must now train the encoder itself.
    rows = [row(k,i) for i,k in enumerate(m.kinds)] + [row("return", i) for i in range(68)]
    stats = ppo.update(m, opt, [rows], epochs=1)
    assert stats["ratio"] == pytest.approx(1., abs=2.e-5)
    assert any(not torch.equal(initial["encoder."+k],p) for k,p in m.navigation.encoder.named_parameters())
    for k in ("outbound","return","escape","opening","pickup_retry"):
        obs = [ppo.decide(m, x, k, False, surround=camera(c))[1] for c in (False,True)]
        dists = [m.distribution(s.state, k, frame=s.frame)[0] for s in obs]
        pred = [d.probs if k=="pickup_retry" else d.mean for d in dists]
        assert (pred[0]-pred[1]).abs().max().item() > 1e-7
    json.dumps(stats, allow_nan=False)


def test_chunking_preserves_ppo_gradient_for_mixed_heads(monkeypatch):
    torch.manual_seed(888)
    original = ppo.CollectionScorePolicy()
    original.enable_navigation()
    # Use a nonzero correction so gradients reach the entire encoder.
    with torch.no_grad():
        for layer in original.navigation.heads.values():
            layer.weight.normal_(0., .002)
    x = vector(False)
    rows = []
    for i, kind in enumerate(("return", "fire", "collect", "return", "escape", "pickup_retry") * 9):
        image = camera(i % 2) if kind in DRIVING else None
        _, sample = ppo.decide(original, x, kind, surround=image)
        rows.append((sample, float(i % 11 - 4), i % 4))
    def run(chunk):
        monkeypatch.setattr(ppo, "MAP_BATCH", chunk)
        model = copy.deepcopy(original)
        opt = optimizer(model)
        result = ppo.update(model, opt, [rows[:13], rows[13:]], epochs=1)
        return result, {k: p.grad for k,p in model.named_parameters()}
    a, large = run(64)
    b, small = run(5)
    for key in ("policy", "entropy", "value", "loss", "ratio", "grad_norm"):
        assert a[key] == pytest.approx(b[key], rel=1.e-5, abs=2.e-6)
    for key in large:
        torch.testing.assert_close(large[key], small[key], rtol=1.e-4, atol=2.e-6)


def test_one_time_activation_reloads_and_restores_adam(tmp_path):
    out = tmp_path/"run"
    audit = tmp_path/"run-audit"
    audit.mkdir()
    model = ppo.CollectionScorePolicy()
    opt = optimizer(model)
    s = ppo.decide(model, vector(False), "return")[1]
    ppo.update(model,opt,[[(s,100.,1)]],epochs=1)
    parent = checkpoint(model,opt)
    plan = S(stage=3, block=7, cursor=0, serial=1, eval_fields=0)
    history = [dict(kind="candidate",block=6,comparison={"neural_winner":{"source":"0068_train"}})]
    activate = pile_trial.activate_navigation
    assert not activate(out,plan,history,model,opt)
    (audit/"navigation_trial.json").write_text('{"version":1,"min_block":7}')
    for key,bad in (("stage",2), ("eval_fields",2), ("cursor",2), ("block",6)):
        assert not activate(out,S(**{**vars(plan),key:bad}),history,model,opt)
    assert activate(out,plan,history,model,opt)
    assert not activate(out,plan,history,model,opt)
    assert len(opt.param_groups)==len(parent["optimizer"]["param_groups"])+1
    s = ppo.decide(model, vector(False), "return",surround=camera())[1]
    ppo.update(model,opt,[[(s,100.,1)]],epochs=2)
    active = checkpoint(model,opt)
    control = ppo.CollectionScorePolicy()
    rng = torch.get_rng_state()
    for ck in [active,parent,active,parent]:
        pile_trial.configure(control, ck["policy"])
        control.load_state_dict(ck["policy"],strict=True)
        model,opt = pile_trial.restore(model,opt,ck)
        assert (control.navigation is None) == (model.navigation is None)
        assert torch.equal(torch.get_rng_state(), rng)
        assert opt.state_dict()["param_groups"]==ck["optimizer"]["param_groups"]
        for idx,v in ck["optimizer"]["state"].items():
            for key,t in v.items():
                assert torch.equal(t,opt.state_dict()["state"][idx][key])
    assert not activate(out,plan,[dict(history[0],navigation_trial=1)],model,opt)
