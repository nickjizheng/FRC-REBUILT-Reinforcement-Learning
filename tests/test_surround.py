"""CPU checks of the optional RGB-D path using synthetic sensor samples."""

import numpy as np
import pytest

from frc_rebuilt.competition_robot import CAMERA_RIG, camera_orientation_wxyz
from frc_rebuilt.rl.surround import birdseye, unproject_rgbd
from frc_rebuilt.robot_model import quat_wxyz_to_matrix


def test_axial_depth_uses_pixel_centres_and_original_focal_length_after_stride():
    rgba = np.arange(2 * 4 * 4, dtype=np.uint8).reshape(2, 4, 4)
    depth = np.full((2, 4, 1), 2.0, np.float32)
    points, colors = unproject_rgbd(rgba, depth, 90.0, np.eye(4))
    assert points.dtype == np.float32 and colors.dtype == np.uint8
    # A frontoparallel plane has constant Z even in the corners of the frame.
    np.testing.assert_allclose(
        points[[0, 3, 4, 7]],
        [
            [-1.5, 0.5, -2],
            [1.5, 0.5, -2],
            [-1.5, -0.5, -2],
            [1.5, -0.5, -2],
        ],
    )
    np.testing.assert_array_equal(colors, rgba[..., :3].reshape(-1, 3))
    sparse, rgb = unproject_rgbd(rgba, depth, 90.0, np.eye(4), stride=2)
    np.testing.assert_array_equal(sparse, points[[0, 2]])
    np.testing.assert_array_equal(rgb, colors[[0, 2]])
    assert not np.shares_memory(rgb, rgba)


@pytest.mark.parametrize("camera", list(CAMERA_RIG))
def test_real_camera_mount_projects_center_pixel_forward(camera):
    spec = CAMERA_RIG[camera]
    direction = np.asarray(spec["direction"])
    transform = np.eye(4)
    transform[:3, :3] = quat_wxyz_to_matrix(camera_orientation_wxyz(direction))
    transform[:3, 3] = spec["position"]
    points, _ = unproject_rgbd(
        np.zeros((1, 1, 3), np.uint8), np.array([[2.0]]), spec["hfov_deg"], transform
    )
    expected = transform[:3, 3] + 2.0 * direction / np.linalg.norm(direction)
    np.testing.assert_allclose(points[0], expected, atol=1e-6)


def test_invalid_depth_discarded_with_corresponding_rgb_and_empty_cloud_supported():
    depth = np.array([[0.0, np.nan, np.inf, -1.0, 0.02, 0.1, 2.0, 2.01]], np.float32)
    image = np.arange(24, dtype=np.uint8).reshape(1, 8, 3)
    points, colors = unproject_rgbd(
        image, depth, 100.0, np.eye(4), min_depth_m=0.1, max_depth_m=2.0
    )
    np.testing.assert_array_equal(colors, image[0, [5, 6]])
    np.testing.assert_allclose(points[:, 2], [-0.1, -2.0])
    points, colors = unproject_rgbd(image, np.zeros_like(depth), 90.0, np.eye(4), min_depth_m=0.0)
    assert points.shape == colors.shape == (0, 3)
    bev = birdseye(points, colors)
    assert bev.features().shape == (5, 160, 160)
    assert not bev.observed.any() and not bev.features().any()


def test_multiple_views_fuse_highest_visible_color_then_nearest_with_registered_height():
    rgb = np.array([[[255, 64, 0]]], np.uint8)
    views = []
    for xyz, color in [
        ((0.1, 0.1, 1.1), rgb),
        ((0.8, 0.8, 1.6), rgb),
        ((0.4, 0.4, 1.6), 255 - rgb),
    ]:
        transform = np.eye(4)
        transform[:3, 3] = xyz
        views.append(unproject_rgbd(color, np.ones((1, 1)), 90.0, transform))
    points, colors = (np.concatenate(v) for v in zip(*views, strict=True))
    for order in (slice(None), slice(None, None, -1)):
        bev = birdseye(points[order], colors[order], size=4, cell_m=1)
        assert bev.observed.sum() == 1 and bev.observed[1, 1]
        np.testing.assert_array_equal(bev.rgb[1, 1], [0, 191, 255])
        assert bev.height_m[1, 1] == pytest.approx(0.6)
        features = bev.features()
        assert features.dtype == np.float32 and features.flags.c_contiguous
        np.testing.assert_allclose(features[:, 1, 1], [0.0, 191 / 255.0, 1.0, 0.6, 1.0])


def test_grid_orientation_half_open_bounds_and_unseen_cells():
    points = np.array(
        [
            [1.5, 1.5, -0.4],
            [-2.0, -2.0, 0.0],
            [-0.25, 0.25, 1.0],
            [0.25, -0.25, 2.0],
            [2.0, 0.0, 4.0],
            [0.0, 2.0, 4.0],
            [-2.01, 0.0, 4.0],
            [np.nan, 0.0, 4.0],
            [1.0, 1.0, np.inf],
        ]
    )
    bev = birdseye(points, np.zeros(points.shape, np.uint8), size=4, cell_m=1)
    assert bev.observed.dtype == bool and bev.height_m.dtype == np.float32
    assert bev.observed.sum() == 4
    assert bev.height_m[0, 0] == pytest.approx(-0.4)
    assert bev.height_m[2, 1] == 1 and bev.height_m[1, 2] == 2
    assert bev.observed[3, 3] and not bev.observed[0, 3]
    assert bev.height_m[3, 3] == bev.height_m[0, 3] == 0


def test_reject_misaligned_frames_and_malformed_calibration():
    image, depth = np.zeros((2, 2, 3), np.uint8), np.ones((2, 2))
    with pytest.raises(ValueError, match="registered"):
        unproject_rgbd(image, depth[:1], 90.0, np.eye(4))
    with pytest.raises(ValueError, match="stride"):
        unproject_rgbd(image, depth, 90.0, np.eye(4), stride=0)
    with pytest.raises(ValueError, match="hfov"):
        unproject_rgbd(image, depth, 180.0, np.eye(4))
    with pytest.raises(ValueError, match="bounds"):
        unproject_rgbd(image, depth, 90.0, np.eye(4), max_depth_m=0.01)
    transposed = np.eye(4)
    transposed[3, :3] = [1.0, 2.0, 3.0]
    for transform in [np.eye(3), np.diag([-1, 1, 1, 1]), transposed, np.full((4, 4), np.nan)]:
        with pytest.raises(ValueError):
            unproject_rgbd(image, depth, 90.0, transform)
    with pytest.raises(ValueError, match="positive"):
        birdseye(np.ones((1, 3)), image[0, :1], cell_m=0)
    with pytest.raises(ValueError, match="uint8"):
        birdseye(np.ones((1, 3)), np.ones((1, 3)))


def test_optional_observation_uses_slide_readings_and_four_registered_depths():
    from types import SimpleNamespace

    from frc_rebuilt.competition_robot import CAMERA_SURROUND_NAMES
    from frc_rebuilt.rl.camera import CameraFrameError
    from frc_rebuilt.rl.surround import from_camera, read_surround_batch

    c = SimpleNamespace(
        _np=np.asarray,
        _mechanism_indices={"horizontal_retract": 0, "shooter_lower": 1},
        articulation=SimpleNamespace(get_joint_positions=lambda: np.array([-0.145, -0.14])),
    )
    slots = [SimpleNamespace(controller=c, index=0)]
    images = np.full((1, 4, 20, 32, 3), 64, np.uint8)
    cams = {
        (0, name): SimpleNamespace(
            get_current_frame=lambda: {
                "distance_to_image_plane": np.full((20, 32), 1.0, np.float32)
            }
        )
        for name in CAMERA_SURROUND_NAMES
    }
    a = read_surround_batch(images, cams, slots)
    assert a.shape == (1, 5, 160, 160)
    assert a[0, 4].sum() > 10
    compact = {"horizontal_retract": -0.145, "shooter_lower": -0.14}
    assert from_camera("intake", compact)[0, 3] == pytest.approx(0.403)
    assert from_camera("shooter", compact)[2, 3] == pytest.approx(0.39)
    for camera in cams.values():
        camera.get_current_frame = lambda: {
            "distance_to_image_plane": np.full((20, 32), np.inf, np.float32)
        }
    with pytest.raises(CameraFrameError, match="empty.*field 0"):
        read_surround_batch(images, cams, slots)
    cams[0, "right"].get_current_frame = dict
    with pytest.raises(CameraFrameError):
        read_surround_batch(images, cams, slots)
