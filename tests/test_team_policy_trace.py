"""Pre-update rows, including options, must reconstruct the acting policy."""
import numpy as np
import pytest
import torch
from frc_rebuilt.rl.team_ppo import TeamPolicy, update
from scripts.rl import team_policy_trace as trace


def test_no_capture_without_opt_in(tmp_path):
    assert trace.save(tmp_path/"run", 227, 10128, None, [], .9985) is None


def test_trace_before_update_recomputes_actual_action_likelihood(tmp_path):
    torch.manual_seed(14)
    net = TeamPolicy(63)
    net.leave_scale = 1.35
    mask = np.zeros((3,4), bool)
    mask[1,2] = True
    state = np.arange(189).reshape(3,63)/189
    a = net.act(state, prior_logits=np.ones((3,3))*.2, mask=mask)
    mask.fill(False)
    mask[:,0] = True
    b = net.act(state, prior=np.ones((3,3))*.1, mask=mask)
    rows = [(a,np.zeros(3),0),(b,np.array([1.,2.,3.]),1)]
    audit = tmp_path/"run-audit"/"policy_samples"
    audit.mkdir(parents=True)
    rng = torch.random.get_rng_state()
    path = trace.save(tmp_path/"run",227,10128,net,rows,.9985)
    assert torch.equal(rng,torch.random.get_rng_state())
    update(net,torch.optim.Adam(net.parameters()),rows)
    data = torch.load(path,weights_only=True)
    assert not torch.equal(net.options.bias,data["policy"]["options.bias"])
    assert data["elapsed"].tolist()==[0,1] and data["seed"]==10128
    torch.testing.assert_close(data["rewards"][1],torch.tensor([1.,2.,3.]))
    stats=trace.inspect(data, leave_delta=.2)
    assert stats["offers"]==1 and stats["ticks"]==1
    assert stats["odds_multiplier"]==pytest.approx(np.exp(1.35*.2))
    assert stats["mean_after"]>stats["mean_before"]
    assert torch.equal(data["policy"]["options.bias"],torch.zeros(3))
    data["logp"][0,1,2] += 1.
    with pytest.raises(ValueError,match="likelihood"):
        trace.inspect(data)
