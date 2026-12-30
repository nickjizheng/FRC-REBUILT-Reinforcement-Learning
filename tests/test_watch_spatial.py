from types import SimpleNamespace
import numpy as np

from scripts.rl.watch_spatial import camera_tiles, reset_case


def test_camera_health_exposes_one_missing_depth_and_one_black_view():
    from scripts.rl.watch_spatial import camera_health
    names = ("intake", "shooter", "navigation", "right")
    def camera(i):
        depth = np.full((32, 32), np.inf if i == 1 else .7)
        return SimpleNamespace(get_current_frame=lambda: {"distance_to_image_plane": depth})
    cameras = {(0, name): camera(i) for i, name in enumerate(names)}
    rgb = np.full((4, 32, 32, 3), 80, np.uint8)
    rgb[2] = 0
    result = camera_health(names, cameras, rgb)
    assert list(result) == list(names)
    assert result["shooter"]["depth_pct"] == 0
    assert result["right"]["depth_pct"] == 100
    assert result["navigation"]["mean_rgb"] == 0
    assert result["intake"]["mean_rgb"] == 80


def test_display_pixels_are_from_all_four_cameras_without_alpha_or_channel_mixup():
    rgb = np.zeros((4, 360, 640, 3), np.uint8)
    rgb[:, :, :, 0] = np.arange(4)[:,None,None]
    rgb[:, :, :, 2] = 72
    tiles = camera_tiles(rgb)
    assert tiles.shape == (4, 180, 320, 4)
    assert tiles.flags.c_contiguous and (tiles[..., 3] == 255).all()
    np.testing.assert_equal(tiles[:, 9, 12, 0], np.arange(4))
    assert (tiles[..., 2] == 72).all()


def test_repeat_is_reproducible_and_official_alternates_with_random():
    slot = SimpleNamespace(cycle_v2_stats={})
    env = SimpleNamespace(slots=[slot], cfg=SimpleNamespace())
    def reset(indices):
        assert list(indices) == [0]
        random = not env.cfg.balanced_collection_layouts and env.rng.random() < .5
        slot.cycle_v2_stats["fuel_layout"] = "random" if random else "official"
        return env.rng.random()
    env.reset_slots = reset
    first = reset_case(env, 0, 4)
    assert slot.cycle_v2_stats["fuel_layout"] == "random"
    reset_case(env, 1, 4)
    assert slot.cycle_v2_stats["fuel_layout"] == "official"
    assert reset_case(env, 0, 4) == first
    assert reset_case(env, 2, 4) != first
    assert slot.cycle_v2_stats["fuel_layout"] == "random"
