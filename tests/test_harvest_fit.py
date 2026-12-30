"""The final steering fit uses only past games and preserves the base policy."""
from copy import deepcopy

import numpy as np
import pytest
import torch

from frc_rebuilt.rl.team_ppo import TeamPolicy
from scripts.rl.fit_harvest import examples, fit, pack_samples


def traces():
    # One productive sweep, a protected turn and a marginal option.
    rows = np.zeros((1, 3, 82), np.float32)
    rows[0, :, 7] = .25
    rows[0, :2, 3] = 1.
    rows[0, :2, 14] = 1.
    rows[0, :2, 63] = .4
    rows[0, :2, 69] = 1.
    rows[0, 1, 0] = .49
    rows[0, 2, 70] = 1.
    cap = np.zeros((1630, 3), dtype=[
        ("phase", "U8"), ("action", "f4", (7,)), ("state", "f4", (30,)), ("load", "u1")])
    cap["phase"][430:441, :2] = "collect"
    cap["state"][430] = rows[0, :, :30]
    cap["action"][430] = rows[0, :, 63:70]
    cap["action"][432:435, 0, 1] = .3
    cap["load"][440, 0] = 6
    return rows, cap


def test_steering_targets_end_when_the_robot_leaves_the_pile():
    rows, cap = traces()
    inputs, labels = examples(rows, cap)
    assert labels[0].tolist() == pytest.approx([0., .3, 0., 6., 1.])
    cap["phase"][438, 0] = "return"
    new_inputs, new_labels = examples(rows, cap)
    torch.testing.assert_close(inputs, new_inputs)
    assert new_labels[0].tolist() == [0., 0., 0., 6., 0.]


def test_trace_from_a_different_game_is_rejected():
    rows, cap = traces()
    cap["state"][430, 0, 0] += .1
    with pytest.raises(ValueError, match="disagree"):
        examples(rows, cap)


def test_only_the_new_actor_and_ferry_bias_change():
    base = TeamPolicy(63)
    before = deepcopy(base.state_dict())
    new = fit(base, [traces()], steps=2)
    assert not torch.equal(new.steer.bias, before["steer.bias"])
    for name, tensor in base.state_dict().items():
        assert torch.equal(tensor, before[name])
        if name == "options.bias":
            torch.testing.assert_close(new.options.bias, tensor - torch.tensor([.85, 0., 0.]))
        elif not name.startswith(("steer.", "actor.")):
            assert torch.equal(new.state_dict()[name], tensor)
    assert all(not p.requires_grad for p in new.parameters())


def test_trace_columns_follow_the_live_team_policy():
    rows, cap = traces()
    sample = TeamPolicy(63).act(rows[0, :, :63], prior=rows[0, :, 63:66], explore=False,
                                mask=rows[0, :, 69:73])
    packed = pack_samples([(sample, None, 1)])
    assert packed.shape == (1, 3, 82)
    torch.testing.assert_close(examples(packed, cap)[1][0, 3], torch.tensor(6.))
