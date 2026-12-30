"""The critic report must describe the rollout, even after fitting on it."""
import json

import numpy as np
import pytest
import torch

from frc_rebuilt.rl import team_ppo as ppo


@pytest.mark.parametrize("separate", [False, True])
def test_critic_range_and_errors_use_the_rollout_weights(separate):
    torch.manual_seed(93)
    model = ppo.TeamPolicy(3)
    opt = torch.optim.Adam(model.parameters(), lr=.0003)
    if separate:
        ppo.enable_value_fit(model, opt)
    with torch.no_grad():
        model.critic[0].weight.zero_()
        model.critic[0].bias.zero_()
        head = model.critic[-1]
        head.weight.zero_()
        head.weight[0, :2] = torch.tensor([-1., 2.])
        head.bias.fill_(1.)
    # The hidden features start at zero, so every estimate is 1. Even at
    # saturation the possible outputs are bounded by [-2, 4].
    state = np.ones((2, 3))
    rows = [(model.act(state), [-5., 1.], 1), (model.act(state), [5., 8.], 1)]
    stats = ppo.update(model, opt, rows, gamma=0.)
    report = stats["critic_capacity"]
    assert report["lower_before"] == -2.
    assert report["upper_before"] == 4.
    assert report["outside_fraction_before"] == .75
    assert report["mae_before"] == 4.25
    assert report["explained_before"] == pytest.approx(0.)
    with torch.no_grad():
        assert report["upper_after"] == pytest.approx(head(head.weight.sign()).item())
        assert report["lower_after"] == pytest.approx(head(-head.weight.sign()).item())
    assert report["upper_after"] != report["upper_before"]
    json.dumps(stats, allow_nan=False)


def test_zero_variance_targets_exactly_on_the_limit_are_in_range():
    model = ppo.TeamPolicy(2)
    opt = torch.optim.Adam(model.parameters())
    with torch.no_grad():
        model.critic[-1].weight.zero_()
        model.critic[-1].bias.fill_(4.)
    sample = model.act(np.ones((2, 2)))
    report = ppo.update(model, opt, [(sample, [4., 4.], 1)])["critic_capacity"]
    assert report["explained_before"] is None
    assert report["outside_fraction_before"] == 0.
