"""The PPO rollout must learn from the same actions and episode boundaries it executed."""
import numpy as np
import pytest
import torch

from frc_rebuilt.rl import spatial_ppo as sp


def test_advantages_stop_at_resets_and_bootstrap_only_live_slots():
    reward = torch.tensor([[2., 2.], [5., 5.], [1., 1.]])
    done = torch.tensor([[False, False], [True, False], [False, True]])
    values = torch.tensor([[1., 1.], [2., 2.], [4., 4.]])
    adv, returns = sp.gae(reward, done, values, torch.tensor([6., 9.]), gamma=.5, lam=1.)
    torch.testing.assert_close(returns, torch.tensor([[4.5, 4.75], [5., 5.5], [4., 1.]]))
    torch.testing.assert_close(adv, returns - values)


def test_forced_heads_do_not_contribute_to_policy_ratios():
    from frc_rebuilt.rl.policy_v2 import apply_executed_action_policy
    state = torch.zeros(5, 30)
    state[:, 22:27] = torch.eye(5)
    free = sp.policy_mask(state)
    lo = apply_executed_action_policy(-np.ones((5, 7)), state.numpy())
    hi = apply_executed_action_policy(np.ones((5, 7)), state.numpy())
    np.testing.assert_array_equal(free.numpy(), lo != hi)
    zero = torch.zeros(5, 7)
    first = sp.log_prob(zero, zero, torch.zeros(7), free)
    torch.testing.assert_close(first, sp.log_prob(zero, (~free).float()*10, torch.zeros(7), free))
    assert (first > sp.log_prob(zero, zero+1, torch.zeros(7), free)).all()


def test_imitation_is_collect_only_and_unknown_cells_are_ignored():
    mean = torch.zeros(2, 7, requires_grad=True)
    logits = torch.zeros(2, 1, 40, 40, requires_grad=True)
    state = torch.zeros(2, 30)
    state[0, 24] = state[1, 25] = 1.
    known = torch.zeros_like(logits)
    known[:, :, 2, 8] = 1
    density, guide = sp.auxiliary_loss(mean, logits, state, torch.ones_like(known),
                                      known, torch.ones(2, 3), torch.ones(2))
    (density + guide).backward()
    assert (mean.grad[0, :3] < 0).all() and not mean.grad[1].any()
    assert not mean.grad[:, 3:].any()
    assert torch.count_nonzero(logits.grad) == 2 and (logits.grad[:, :, 2, 8] < 0).all()


def test_policy_refuses_invalid_map_and_pose():
    obs = {"surround": np.zeros((1, 5, 160, 160), np.float32),
           "proprio": np.zeros((1, 30), np.float32)}
    obs["proprio"][0, [3, 24]] = 1
    with pytest.raises(ValueError):
        sp.inputs(obs, "cpu")
    obs["surround"][0, 4, 0, 1] = 1
    obs["proprio"][0, 3] = np.nan
    with pytest.raises(ValueError):
        sp.inputs(obs, "cpu")


def test_rollout_action_is_masked_and_reset_removes_prior_history():
    from frc_rebuilt.rl.spatial_model import SpatialPolicy

    model = SpatialPolicy()
    frames = torch.zeros((2, 5, 160, 160), dtype=torch.uint8)
    frames[:, 4] = 255
    state = torch.zeros(2, 30)
    state[:, [2, 24]] = 1.
    old = torch.randn_like(model.initial_memory(2, "cpu"))
    initial = sp.History(old, state, torch.tensor([True, False]))
    row, action = sp.choose(model, frames, state, initial, explore=False)
    assert torch.equal(row.aligned[0], torch.zeros_like(old[0]))
    torch.testing.assert_close(row.aligned[1], old[1], atol=1.e-5, rtol=1.e-5)
    np.testing.assert_array_equal(action[:, 3:], [[1, 1, -1, -1], [1, 1, -1, -1]])
    np.testing.assert_allclose(action[:, :3], row.raw[:, :3].tanh().numpy(), atol=1e-6)
    assert not row.memory.requires_grad


def test_recurrent_update_replays_action_history_and_trains_value():
    from frc_rebuilt.rl.spatial_model import SpatialPolicy

    model = SpatialPolicy()
    torch.manual_seed(22)
    frames = torch.randint(0, 255, (2, 5, 160, 160), dtype=torch.uint8)
    frames[:, 4] = 255
    state = torch.zeros(2, 30)
    state[:, [3, 24]] = 1.
    history = None
    rows = []
    for tick in range(3):
        p = state.clone()
        p[:, 0] = .02 * tick
        row, _ = sp.choose(model, frames, p, history, explore=True)
        done = torch.tensor([tick == 1, False])
        rows.append(sp.Transition(frames, p, row, torch.tensor([1., .3]), done))
        history = sp.History(row.memory, p, done)
    before = next(model.value.parameters()).detach().clone()
    metrics = sp.update(model, torch.optim.Adam(model.parameters(), lr=1e-5), rows,
                        torch.zeros(2), seq_len=3, epochs=1, imitation=0.)
    assert metrics["ratio"] == pytest.approx(1., abs=1.e-4)
    assert metrics["value"] > 0. and metrics["grad_norm"] > 0.
    assert not torch.equal(next(model.value.parameters()), before)
    assert next(model.recurrent.parameters()).grad.abs().sum() > 0
    assert torch.count_nonzero(model.log_std.grad[3:]) == 0


def test_guide_contribution_is_invariant_to_sequence_partition():
    state = torch.zeros(4, 30)
    state[0, 24] = state[1:, 25] = 1.
    args = (torch.zeros(4, 7), torch.zeros(4, 1, 40, 40), state,
            torch.zeros(4, 1, 40, 40), torch.ones(4, 1, 40, 40),
            torch.ones(4, 3), torch.ones(4))
    whole = sp.auxiliary_loss(*args)[1]
    split = [sp.auxiliary_loss(*(x[i:i+2] for x in args))[1] for i in (0, 2)]
    assert whole > 0 and whole == torch.stack(split).mean()
