"""CPU coverage for the same camera path the Isaac vector environment uses."""
from types import SimpleNamespace

import numpy as np
import pytest

from frc_rebuilt import isaac_scene
from frc_rebuilt.competition_robot import CAMERA_RIG, camera_orientation_wxyz
from frc_rebuilt.rl import distributed
from frc_rebuilt.rl.camera import (
    CameraFrameError,
    read_camera_batch,
    read_gui_frames,
    to_policy_frames,
    validate_camera_prim,
)
from scripts.rl import play_full_gui, play_full_gui_staged, play_policy, train_drqv2, vec_env_smoke
from scripts.rl.preview_cameras import expected_ball_pixels


class Camera:
    def __init__(self, value, time=1.0):
        self.rgba = np.full((8, 12, 4), value, np.uint8)
        self.rgba[..., 3] = 255
        self.time = time
        self.reads = 0

    def get_current_frame(self):
        return {"rendering_time": self.time}

    def get_rgba(self):
        self.reads += 1
        return self.rgba


def test_transient_depth_dropout_rereads_rgb_and_depth_without_physics(monkeypatch):
    from frc_rebuilt.rl import vec_env, surround
    env = object.__new__(vec_env.VecCompetitionEnv)
    env.cameras = {(0, "test"): Camera(42)}
    env.slots = []
    env.camera_names, env.camera_resolution = ("test",), (12, 8)
    camera = env.cameras[0, "test"]
    def render():
        camera.rgba[:, :, :3] += 1
    env.sim = SimpleNamespace(current_time=1., get_rendering_dt=lambda: 1/60, render=render)
    def read(rgb, *_):
        if rgb[0, 0, 0, 0, 0] == 42:
            raise CameraFrameError("empty map")
        return rgb
    monkeypatch.setattr(surround, "read_surround_batch", read)
    rgb, fused = env._read_surround(1)
    assert np.all(rgb == 43) and fused is rgb
    camera.rgba[:, :, :3] = 42
    env.sim.render = lambda: None
    with pytest.raises(CameraFrameError, match="empty map"):
        env._read_surround(1)
    env.sim.render = lambda: setattr(env.sim, "current_time", 2.)
    with pytest.raises(CameraFrameError, match="advanced physics"):
        env._read_surround(1)


def test_reuse_the_timestamped_rgb_instead_of_reading_the_annotator_twice():
    cam = Camera(42)
    cam.get_current_frame = lambda: {"rendering_time": cam.time, "rgb": cam.rgba}
    sim = SimpleNamespace(current_time=1., get_rendering_dt=lambda: 1/60)
    frames = read_camera_batch({(0, "intake"): cam}, ("intake",), (12, 8), 1, sim=sim)
    assert cam.reads == 0
    cam.rgba.fill(0)
    assert np.all(frames == 42)


def test_camera_order_copy_and_channel_packing():
    names = ("intake", "shooter", "navigation")
    cameras = {
        (i, name): Camera(100 * i + j + 1)
        for i in (1, 0) for j, name in reversed(list(enumerate(names)))
    }
    cameras[1, "shooter"].rgba[4, 8] = [31, 32, 33, 255]
    raw = read_camera_batch(cameras, names, (12, 8), 2)
    for camera in cameras.values():
        assert camera.reads == 1
        camera.rgba.fill(0)
    assert raw.shape == (2, 3, 8, 12, 3)
    expected = np.concatenate(
        [raw[:, j, ::4, ::4].transpose(0, 3, 1, 2) for j in range(3)], axis=1
    )
    for pack in (
        distributed.to_policy_frames, train_drqv2.to_policy_frames,
        play_policy.to_policy_frames, play_full_gui.to_policy_frames,
        isaac_scene._RLPolicyDriver._to_policy_frames,
    ):
        packed = pack(raw)
        assert packed.flags.c_contiguous and not np.shares_memory(packed, raw)
        np.testing.assert_array_equal(packed, expected)
        assert list(packed[1, :, 1, 2]) == [101] * 3 + [31, 32, 33] + [103] * 3
    with pytest.raises(ValueError, match="uint8"):
        to_policy_frames(raw.astype(np.float32))


@pytest.mark.parametrize("bad", [None, np.empty(0), np.empty((8, 12, 1), np.uint8),
                                 np.empty((8, 12, 3), np.float32), np.empty((12, 8, 4), np.uint8)])
def test_invalid_frames_cannot_be_silently_zero_filled_or_cast(bad):
    camera = Camera(12)
    camera.rgba = bad
    with pytest.raises(CameraFrameError, match="intake"):
        read_camera_batch({(0, "intake"): camera}, ("intake",), (12, 8), 1)


def test_dark_occluded_view_and_flat_visible_view_are_valid_but_dead_sensor_is_not():
    cameras = {"intake": Camera(1), "shooter": Camera(80)}
    order = tuple(cameras)
    raw, _ = read_gui_frames(cameras, order, (12, 8), ready=False)
    assert raw is not None
    cameras["intake"] = Camera(0)
    assert read_gui_frames(cameras, order, (12, 8), ready=False)[0] is None
    with pytest.raises(CameraFrameError, match="intake"):
        read_gui_frames(cameras, order, (12, 8), ready=True)
    with pytest.raises(CameraFrameError, match="Incomplete"):
        read_gui_frames({}, order, (12, 8), ready=True)


def test_old_reset_frame_is_flushed_without_an_extra_physics_tick():
    camera = Camera(7, 1.0 - 1 / 60)
    calls = []

    def render():
        calls.append(1)
        if len(calls) == 3:
            camera.time = 1.0 - 1 / 240  # Kit can interpolate within the render tick
            camera.rgba[..., :3] = 99

    sim = SimpleNamespace(current_time=1.0, get_rendering_dt=lambda: 1 / 60, render=render)
    raw = read_camera_batch({(0, "intake"): camera}, ("intake",), (12, 8), 1, sim=sim)
    assert len(calls) == 3 and camera.reads == 1 and np.all(raw == 99)


@pytest.mark.parametrize("timestamp", [0.9, 1.01, np.nan, None, 1 - 1 / 240])
def test_stale_or_mixed_camera_clocks_fail_before_the_actor(timestamp):
    sim = SimpleNamespace(current_time=1.0, get_rendering_dt=lambda: 1 / 60, render=lambda: None)
    cameras = {(0, "left"): Camera(60), (0, "right"): Camera(60, timestamp)}
    with pytest.raises(CameraFrameError, match="right"):
        read_camera_batch(cameras, ("left", "right"), (12, 8), 1, sim=sim)
    assert all(cam.reads == 0 for cam in cameras.values())


def test_camera_calibration_checked_before_attaching_annotator():
    spec = CAMERA_RIG["navigation"]
    q = -camera_orientation_wxyz(spec["direction"])
    attrs = {
        "xformOp:translate": spec["position"],
        "xformOp:orient": SimpleNamespace(GetReal=lambda: q[0], GetImaginary=lambda: q[1:]),
        "horizontalAperture": 16, "verticalAperture": 9,
        "focalLength": 8 / np.tan(np.deg2rad(spec["hfov_deg"]) / 2),
    }
    prim = SimpleNamespace(
        IsValid=lambda: True, GetTypeName=lambda: "Camera",
        GetAttribute=lambda key: SimpleNamespace(Get=lambda: attrs[key]),
    )
    stage = SimpleNamespace(GetPrimAtPath=lambda path: prim)
    validate_camera_prim(stage, "/camera", "navigation")
    attrs["focalLength"] *= 2
    with pytest.raises(CameraFrameError, match="field of view"):
        validate_camera_prim(stage, "/camera", "navigation")
    attrs["xformOp:translate"] = (0, 0, 0)
    with pytest.raises(CameraFrameError, match="mount"):
        validate_camera_prim(stage, "/camera", "navigation")


def test_gui_composite_preserves_the_prefix_training_inputs():
    driver = play_full_gui_staged._make_driver_class(isaac_scene)
    assert driver._read_frames is isaac_scene._RLPolicyDriver._read_frames
    driver("test.pt", 160, True, True, False, prefix_checkpoint=None, stage_d_first_inactive="blue")
    observed = []

    def act(frames, proprio, explore):
        observed.append((frames, proprio.copy()))
        return np.zeros((1, 7), np.float32)

    agent = SimpleNamespace(act=act, train_steps=1, device="cpu")
    combo = play_full_gui_staged._CompositeAgent(
        agent, agent, stage_d_ferry=True, intake_during_return=False, episode_len_s=160
    )
    proprio = np.zeros((1, 30), np.float32)
    proprio[0, 7] = 45 / 160
    proprio[0, 22] = 1  # FIRST
    frames = np.zeros((1, 9, 90, 160), np.uint8)
    combo.act(frames, proprio)
    assert observed[0][0] is observed[1][0] is frames
    assert observed[0][1].shape == (1, 22)
    assert observed[0][1][0, 7] == pytest.approx(0.5)
    assert observed[0][1][0, 12] == 1
    np.testing.assert_array_equal(observed[1][1], proprio)


def test_drive_sensitivity_changes_only_one_image_at_a_time():
    frames = np.zeros((2, 9, 2, 2), np.uint8)
    frames[:, 3:6, 0, 0] = 100
    original = frames.copy()
    proprio = np.full((2, 22), 0.75, np.float32)

    def act(rgb, state, explore):
        assert not explore and state is proprio
        return rgb[:, 3:6, 0, 0].astype(np.float32) / 100

    result = vec_env_smoke._drive_sensitivity(
        SimpleNamespace(act=act), ("intake", "shooter", "navigation"), frames, proprio
    )
    assert result == {"intake": 0, "shooter": 0.75, "navigation": 0}
    np.testing.assert_array_equal(frames, original)


def test_pinhole_ball_diameter_is_measured_from_the_lens():
    # At 90 degrees HFOV a 640-pixel frame has focal length 320 pixels.
    sizes = expected_ball_pixels(640, 90)
    assert sizes["1m"] == pytest.approx(48.14, abs=0.01)
    assert sizes["6m"] == pytest.approx(8.0, abs=0.01)
    assert expected_ball_pixels(640, 110)["1m"] < sizes["1m"]
