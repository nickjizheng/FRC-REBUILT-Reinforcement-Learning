"""Pool separately discounted fields without treating other matches as future rewards."""
import copy
from dataclasses import replace
import json

import numpy as np
import pytest
import torch

from frc_rebuilt.rl import team_ppo as ppo


def scene():
    torch.manual_seed(31)
    net = ppo.TeamPolicy(7)
    opt = torch.optim.Adam(net.parameters(), lr=.0003)
    return net, opt, np.arange(21, dtype=np.float32).reshape(3, 7) / 21


def test_separate_returns_with_zero_tick_option_and_unequal_durations():
    net, opt, x = scene()
    ppo.enable_value_fit(net, opt)
    net.leave_scale = 1.35
    option = np.zeros((3, 4), bool)
    option[0, 2] = True
    a = [(net.act(x, mask=option), [0.] * 3, 0),
         (net.act(x), [1.] * 3, 2),
         (net.act(x + .1), [4.] * 3, 1)]
    b = [(net.act(x - .1), [30.] * 3, 1)]
    stats = ppo.update_fields(net, opt, [a, b], gamma=.5, epochs=2)
    assert stats["fields"] == 2 and stats["field_lengths"] == [3, 1]
    assert stats["mean_return"] == pytest.approx((2 + 2 + 4 + 30) / 4)
    assert stats["value_fit"]["target_mean"] == pytest.approx(stats["mean_return"])
    assert stats["counts"] == dict(drive=9, ferry=9, leave=10, receive=9)
    assert stats["samples"] == 37
    assert opt.state[net.steer.weight]["step"] == 2
    assert opt.state[net.critic[-1].weight]["step"] == ppo.VALUE_PASSES
    assert net.steer.weight.any() and net.options.weight.any()
    json.dumps(stats, allow_nan=False)


def test_gae_and_delayed_credit_stop_at_boundary_even_without_active_second_field():
    net, opt, x = scene()
    ppo.enable_value_fit(net, opt)
    other, opt2 = copy.deepcopy((net, opt))
    first = [(net.act(x), [1., 2., 0.], 1),
             (net.act(x + .1), [3., 0., 4.], 1)]
    inactive = net.act(x, mask=np.zeros((3, 4)))
    for m, o, r in [(net, opt, [0., 0., 0.]), (other, opt2, [80., -40., 20.])]:
        ppo.update_fields(m, o, [first, [(inactive, r, 1)]], epochs=2)
    # The second field has no actor decisions. Its rewards must have no
    # effect on either the drive GAE or the delayed option gradients.
    for name, param in net.named_parameters():
        if not name.startswith(("critic.", "context.")):
            assert torch.equal(param, other.get_parameter(name))
    assert not torch.equal(net.critic[-1].weight, other.critic[-1].weight)


def test_joint_normalization_matches_one_equivalent_batch_with_no_discount_carry():
    net, opt, x = scene()
    reference, opt2 = copy.deepcopy((net, opt))
    only = np.zeros((3, 4), bool)
    only[1, 2] = True
    a = [(net.act(x, mask=only), [0., 1., 0.], 1)]
    b = [(net.act(x * .5, mask=only), [0., 9., 0.], 1),
         (net.act(x * .3), [4., 4., 4.], 1)]
    stats = ppo.update_fields(net, opt, [a, b], gamma=0)
    flat = ppo.update(reference, opt2, a+b, gamma=0)
    assert stats.pop("fields") == 2
    assert stats.pop("field_lengths") == [1, 2]
    assert flat == stats
    for name, p in reference.named_parameters():
        assert torch.equal(p, net.get_parameter(name))
    assert ppo.update(reference, opt2, []) == {"samples": 0}


def test_invalid_field_rejected_before_first_optimizer_step():
    net, opt, x = scene()
    s = net.act(x)
    r = [0., 1., 0.]
    a = [(s, r, 1)]
    for batches in ([], [a], [a, []], [[], a]):
        with pytest.raises(ValueError):
            ppo.update_fields(net, opt, batches)
    for bad in [(replace(s, explore=False), r, 1), (replace(s, leave_scale=1.35), r, 1),
                (replace(s, value=s.value[:, None]), r, 1),
                (replace(s, mask=s.mask.float()), r, 1),
                (replace(s, logp=s.logp * torch.nan), r, 1),
                (s, r, -1), (s, r, 0), (s, r, 1.5), (s, [np.inf] * 3, 1),
                (s, r[:2], 1), (net.act(x[:2]), r[:2], 1)]:
        with pytest.raises((ValueError, FloatingPointError)):
            ppo.update_fields(net, opt, [a, [bad]])
    assert not opt.state
    assert not net.steer.weight.any()
