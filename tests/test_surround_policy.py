"""The four-camera policy experiment uses an independent encoder and replay."""

import numpy as np
import pytest

from frc_rebuilt.rl.surround_policy import (
    SURROUND_SHAPE,
    pack_surround,
    surround_config,
)


def test_height_rgb_visibility_and_unknown_cells():
    features = np.zeros((2, *SURROUND_SHAPE), np.float32)
    features[0, :, 0, 0] = [1, 0.5, 0, 0.15, 1]
    features[0, :, 0, 1] = [0, 0, 0, 0, 1]
    features[0, :, 0, 2] = [1, 1, 1, 1.5, 0]
    features[1, 3, 0, :3] = [-10, -0.08, 5]
    features[1, 4, 0, :3] = 1
    original = features.copy()
    packed = pack_surround(features)
    assert packed.dtype == np.uint8 and packed.flags.c_contiguous
    np.testing.assert_array_equal(features, original)
    np.testing.assert_array_equal(packed[0, :, 0, 0], [255, 128, 0, 47, 255])
    np.testing.assert_array_equal(packed[0, :, 0, 1], [0, 0, 0, 32, 255])
    assert not packed[0, :, 0, 2].any()
    np.testing.assert_array_equal(packed[1, 3, 0, :3], [0, 24, 255])


@pytest.mark.parametrize("channel,value", [(3, np.nan), (4, 0.5), (0, 2.0), (1, -0.1)])
def test_reject_bad_surround_data(channel, value):
    features = np.zeros((1, *SURROUND_SHAPE), np.float32)
    features[0, channel, 0, 0] = value
    with pytest.raises(ValueError):
        pack_surround(features)


def test_reject_rgb_policy_frames_and_double_packing():
    with pytest.raises(ValueError):
        pack_surround(np.zeros((1, 9, 90, 160), np.float32))
    with pytest.raises(ValueError):
        pack_surround(np.zeros((1, *SURROUND_SHAPE), np.uint8))


def test_cpu_action_replay_and_one_update():
    torch = pytest.importorskip("torch")
    from frc_rebuilt.rl.drqv2 import DrQConfig, DrQV2Agent
    from frc_rebuilt.rl.replay import ReplayRing

    cfg = surround_config()
    assert cfg.privileged_dim == 0
    assert (cfg.frame_channels, cfg.frame_h, cfg.frame_w) == SURROUND_SHAPE
    assert DrQConfig().frame_channels == 9
    # The two inputs differ only in a patch of visible floor and FUEL on the right.
    features = np.zeros((2, *SURROUND_SHAPE), np.float32)
    features[1, 4, 60:90, 104:132] = 1
    features[1, :2, 72:78, 118:124] = 1
    features[1, 3, 72:78, 118:124] = 0.15
    frames = pack_surround(features)
    pro = np.zeros((2, cfg.proprio_dim), np.float32)
    ring = ReplayRing(8, SURROUND_SHAPE, cfg.proprio_dim, 0, cfg.action_dim, n_step=1)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(7)
        agent = DrQV2Agent(cfg)
        actions = agent.act(frames, pro, explore=False)
        assert actions.shape == (2, 7) and np.all(np.abs(actions) <= 1)
        assert not np.allclose(actions[0], actions[1])
        for i in (0, 1, 0, 1):
            ring.add(frames[i], pro[i], np.empty(0, np.float32), actions[i], 0.1, False)
        before = agent.encoder.net[0].weight.detach().clone()
        metrics = agent.update(ring.sample(2))
        assert metrics["skipped"] == 0 and np.isfinite(list(metrics.values())).all()
        assert not torch.equal(before, agent.encoder.net[0].weight)
