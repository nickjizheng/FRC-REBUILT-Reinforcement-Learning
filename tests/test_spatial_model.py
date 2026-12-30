"""Spatial rollouts should retain scene history in the moving robot frame."""

import pytest

torch = pytest.importorskip("torch")


def test_local_forward_rotates_to_field_y_at_90_degrees_and_keeps_turn():
    from frc_rebuilt.rl.spatial_model import _field_mean

    pro = torch.tensor([[0., 0., 1., 0.], [0., 0., 0., -1.]])
    request = torch.tensor([[1., -.3, .4, 0., 1., -1., 0.]]).repeat(2, 1)
    expected = torch.tensor([[.3, 1., .4, 0., 1., -1., 0.],
                             [-1., .3, .4, 0., 1., -1., 0.]])
    torch.testing.assert_close(_field_mean(request, pro), expected)


def test_memory_warp_tracks_world_points_during_translation_and_turns():
    from frc_rebuilt.rl.spatial_model import align_memory

    # Mark a static object ahead and slightly left on a 40 cm grid.
    memory = torch.zeros(5, 1, 20, 20)
    memory[:, 0, 4, 8] = 1.
    previous = torch.tensor([[0., 0., 0., 1.]]).repeat(5, 1)
    previous[3, 2:] = torch.tensor([1., 0.])
    current = torch.tensor([
        [.1, 0., 0., 1.],   # +0.8 m forward
        [0., .05, 0., 1.],  # +0.4 m left
        [0., 0., 1., 0.],   # turn 90 degrees left
        [.1, 0., 1., 0.],   # +0.8 m right at a heading of +90 degrees
        [0., 0., -1., 0.],  # turn 90 degrees right
    ])
    aligned = align_memory(memory, previous, current, torch.zeros(5, dtype=torch.bool))
    expected = torch.zeros_like(memory)
    for i, (r, c) in enumerate(((6, 8), (4, 9), (8, 15), (4, 6), (11, 4))):
        expected[i, 0, r, c] = 1.
    torch.testing.assert_close(aligned, expected, atol=2e-6, rtol=0)


def test_warp_interpolates_without_wrap_or_cross_episode_gradients():
    from frc_rebuilt.rl.spatial_model import align_memory

    prev = torch.tensor([[0., 0., 0., 1.]]).repeat(3, 1)
    curr = prev.clone()
    curr[:, 0] = torch.tensor([.025, .1, 0.])
    memory = torch.zeros(3, 1, 20, 20)
    memory[0, 0, 5, 3] = memory[1, 0, 19, 7] = 1.
    memory[2].fill_(float("nan"))  # an unhealthy slot resets independently
    memory.requires_grad_()
    actual = align_memory(memory, prev, curr, torch.tensor([False, False, True]))
    expected = torch.zeros_like(actual)
    expected[0, 0, 5:7, 3] = .5
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=0)
    actual.sum().backward()
    assert memory.grad[0, 0, 5, 3] > .99
    assert not memory.grad[2].any()


@pytest.fixture
def policy():
    from frc_rebuilt.rl.spatial_model import SpatialPolicy

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(31)
        return SpatialPolicy()


def _batch():
    # Equal vehicle state, mirrored visible FUEL on the near carpet.
    frames = torch.zeros(2, 5, 160, 160, dtype=torch.uint8)
    frames[:, 3] = 32
    frames[:, 4] = 255
    frames[0, :, 40:48, 112:120] = torch.tensor(
        [240, 200, 30, 46, 255], dtype=torch.uint8
    )[:, None, None]
    frames[1] = frames[0].flip(-1)
    pro = torch.zeros(2, 30)
    pro[:, 3] = 1.
    return frames, pro


def test_actor_uses_fuel_location_and_density_supervision_reaches_memory(policy):
    frames, pro = _batch()
    memory = policy.initial_memory(2, "cpu").requires_grad_()
    mean, value, density, state = policy(frames, pro, memory)
    assert mean.shape == (2, 7) and policy.log_std.shape == (7,)
    assert value.shape == (2,) and density.shape == (2, 1, 40, 40)
    assert state.shape == memory.shape and not memory.detach().any()
    assert not torch.allclose(mean[0, :3], mean[1, :3])
    assert not torch.allclose(density[0], density[1])
    density[:, :, 10:12, 28:30].mean().backward()
    assert torch.isfinite(memory.grad).all() and memory.grad.abs().sum() > 0


def test_occluded_memory_fades_and_does_not_leak_across_slots(policy):
    from frc_rebuilt.rl.spatial_model import align_memory

    frames, pro = _batch()
    with torch.no_grad():
        empty = policy.initial_memory(2, "cpu")
        state = policy(frames, pro, empty)[-1]
        aligned = align_memory(state, pro, pro, torch.tensor([False, True]))
        blank = torch.zeros_like(frames)
        mean, _, _, hidden = policy(blank, pro, aligned)
        assert 0. < hidden[0].abs().sum() < state[0].abs().sum()
        assert not hidden[1].any()
        assert not torch.allclose(mean[0], mean[1])
        isolated = policy(blank[1:], pro[1:], empty[1:])[0]
        torch.testing.assert_close(mean[1:], isolated)


def test_model_rejects_legacy_observations(policy):
    frames, pro = _batch()
    memory = policy.initial_memory(2, "cpu")
    with pytest.raises(ValueError):
        policy(torch.zeros(2, 9, 90, 160, dtype=torch.uint8), pro, memory)
    with pytest.raises(ValueError):
        policy(frames.float(), pro, memory)
    with pytest.raises(ValueError):
        policy(frames, pro[:, :22], memory)
    with pytest.raises(ValueError):
        policy(frames, pro, memory[0:1])
