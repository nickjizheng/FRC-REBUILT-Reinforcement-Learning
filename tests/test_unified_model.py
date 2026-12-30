"""CPU tests for sharing one trainable camera representation across all decisions."""
import pytest

torch = pytest.importorskip("torch")

from frc_rebuilt.rl.spatial_model import SpatialPolicy, _field_mean


def observation():
    frame = torch.zeros((2, 5, 160, 160), dtype=torch.uint8)
    frame[:, 3] = 32
    frame[:, 4] = 255
    frame[0, :, 37:57, 20:40] = torch.tensor([240, 200, 36, 46, 255])[:, None, None]
    frame[1] = frame[0].flip(-1)
    proprio = torch.zeros((2, 30))
    proprio[:, 3] = 1.
    return frame, proprio


@torch.no_grad()
def test_shared_features_reproduce_original_spatial_outputs():
    m = SpatialPolicy()
    frame, proprio = observation()
    memory = m.initial_memory(2, "cpu")
    mean, value, density, updated = m(frame, proprio, memory)
    shared, auxiliary, hidden = m.features(frame, proprio, memory)
    assert shared.shape == (2, 512)
    torch.testing.assert_close(_field_mean(m.actor(shared), proprio), mean)
    torch.testing.assert_close(m.value(shared).squeeze(-1), value)
    torch.testing.assert_close(auxiliary, density)
    torch.testing.assert_close(hidden, updated)


@pytest.fixture
def model():
    from frc_rebuilt.rl.score_ppo import CollectionScorePolicy
    from frc_rebuilt.rl.unified_model import UnifiedPolicy

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(470)
        spatial = SpatialPolicy().eval().requires_grad_(False)
        legacy = CollectionScorePolicy().eval().requires_grad_(False)
        policy = UnifiedPolicy(spatial, legacy)
    assert policy.spatial is spatial and policy.legacy is legacy
    assert all(p.requires_grad for p in policy.parameters())
    return policy


def decision_input(model):
    frame, proprio = observation()
    state = torch.zeros(2, 32)
    state[:, 1:8] = proprio[:, :7]
    memory = model.spatial.initial_memory(len(state), "cpu")
    shared, updated, drive = model.features(frame, proprio, memory)
    assert updated.shape == memory.shape and drive.shape == (2, 3)
    assert shared.shape == (2, 512)
    return state, shared, drive


def test_every_actor_reaches_the_same_camera_encoder_and_recurrent_memory(model):
    state, shared, drive = decision_input(model)
    assert model.kinds == model.legacy.kinds
    for kind in model.kinds:
        dist, value = model.distribution(state, kind, shared, drive)
        parent, _ = model.legacy.distribution(state, kind)
        assert type(dist) is type(parent)
        assert dist.batch_shape == parent.batch_shape == (2,)
        assert dist.event_shape == parent.event_shape
        assert dist.log_prob(dist.sample()).shape == (2,)
        assert value.shape == (2,) and torch.isfinite(value).all()
        # Probe the actor alone so critic gradients cannot hide a disconnected head.
        logits = dist.logits if hasattr(dist, "logits") else dist.mean
        assert not torch.equal(logits[0], logits[1]), kind
        grad, = torch.autograd.grad(logits.flatten()[0], model.spatial.recurrent.gates.weight,
                                    retain_graph=True)
        assert torch.isfinite(grad).all() and grad.abs().sum() > 0, kind
        value_grad, = torch.autograd.grad(value.sum(), model.spatial.value[-1].weight,
                                          retain_graph=True)
        assert torch.isfinite(value_grad).all() and value_grad.abs().sum() > 0, kind


def test_full_drive_uses_spatial_mean_and_trains_both_sources_of_exploration(model):
    state, shared, drive = decision_input(model)
    for kind, scale in (("collect", .25), ("outbound", .18)):
        old, _ = model.legacy.distribution(state, kind)
        dist, _ = model.distribution(state, kind, shared, drive)
        shifted, _ = model.distribution(state, kind, shared, drive + 1.)
        torch.testing.assert_close(shifted.mean, dist.mean + 1.)
        torch.testing.assert_close(dist.stddev, old.stddev*scale, rtol=.12, atol=0.)
        assert torch.all((dist.mean-drive).abs() < .05)
        if kind == "collect":
            (dist.mean.square().sum() + dist.entropy().sum()).backward()
            assert model.spatial.log_std.grad[:3].abs().min() > 0
            assert model.legacy.log_std[kind].grad.abs().min() > 0
            assert model.legacy.actor[kind].weight.grad.abs().sum() > 0
            assert model.spatial.actor[-1].weight.grad[:3].abs().sum() > 0
            assert model.spatial.encoder[0][0].weight.grad.abs().sum() > 0


def test_memory_and_pose_are_used_without_a_second_camera_pass(model):
    from frc_rebuilt.rl.spatial_model import align_memory

    frame, pose = observation()
    memory = model.spatial.initial_memory(2, "cpu")
    _, previous, _ = model.features(frame, pose, memory)
    shifted = pose.clone()
    shifted[:, 0] += .05
    aligned = align_memory(previous, pose, shifted, torch.tensor([False, True]))
    shared, next_memory, drive = model.features(torch.zeros_like(frame), shifted, aligned)
    assert not next_memory[1].any() and next_memory[0].abs().sum() > 0
    state = torch.zeros(2, 32)
    state[:, 1:8] = shifted[:, :7]
    dist, _ = model.distribution(state, "return", shared, drive)
    gradient, = torch.autograd.grad(dist.mean.sum(), previous)
    assert gradient[0].abs().sum() > 0 and not gradient[1].any()


def test_batched_contract_rejects_dropped_or_misaligned_rows(model):
    state, shared, drive = decision_input(model)
    for x, h, d in ((state[0], shared[0], drive[0]), (state[:, :-1], shared, drive),
                    (state, shared[:1], drive), (state, shared, drive[:1])):
        with pytest.raises(ValueError):
            model.distribution(x, "return", h, d)
    with pytest.raises(ValueError):
        model.distribution(state, "unrecognized", shared, drive)


@torch.no_grad()
def test_collector_logits_preserve_original_mechanisms_and_no_second_rotation(model):
    frame, pose = observation()
    pose[0, 2:4] = torch.tensor([1., 0.])
    pose[1, 2:4] = torch.tensor([0., -1.])
    memory = model.spatial.initial_memory(2, "cpu")
    expected, _, _, _ = model.spatial(frame, pose, memory)
    shared, _, drive = model.features(frame, pose, memory)
    torch.testing.assert_close(model.collector_logits(shared, drive), expected, rtol=0., atol=0.)

    # A unit local-forward correction drives +Y at 90 degrees, -X at 180.
    head = model.heads["collect"]
    head.weight.zero_()
    head.bias.zero_()
    head.bias[0] = 1.
    state = torch.zeros(2, 32)
    state[:, 1:8] = pose[:, :7]
    dist, _ = model.distribution(state, "collect", shared, drive)
    torch.testing.assert_close(dist.mean - drive, torch.tensor([[0., 1., 0.], [-1., 0., 0.]]))


def test_unified_policy_rejects_an_extra_navigation_encoder():
    from frc_rebuilt.rl.score_ppo import CollectionScorePolicy
    from frc_rebuilt.rl.unified_model import UnifiedPolicy

    legacy = CollectionScorePolicy()
    legacy.enable_navigation()
    with pytest.raises(ValueError, match="32-input"):
        UnifiedPolicy(SpatialPolicy(), legacy)
