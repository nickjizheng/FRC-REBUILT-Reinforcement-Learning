"""Geometry and screening for camera-only collection features."""

import numpy as np
import pytest

from frc_rebuilt.rl.pile_observation import pile_observation


def scene():
    image = np.zeros((5, 160, 160), dtype=np.float32)
    image[4] = 1.
    return image


def patch(image, row, col, size=1):
    yellow = np.array([.93, .81, .20, .14, 1.])[:, None, None]
    for r in range(row, row + 4 * size, 4):
        for c in range(col, col + 4 * size, 4):
            image[:, r:r+3, c:c+3] = yellow


def test_reject_self_hidden_elevated_tape_and_noise():
    image = scene()
    patch(image, 76, 78)
    patch(image, 30, 20)
    image[4, 30:33, 20:23] = 0
    patch(image, 40, 35)
    image[3, 40:43, 35:38] = .5
    patch(image, 50, 22)
    image[3, 50:53, 22:25] = 0.
    image[:, 122, 130] = [.9, .8, .2, .13, 1.]
    obs = pile_observation(image)
    assert obs.shape == (16, 4) and obs.dtype == np.float32
    assert obs.flags.c_contiguous and not obs.any()


def test_distant_rich_pile_and_close_sparse_pile_are_both_preserved():
    image = scene()
    patch(image, 14, 44, 4)
    patch(image, 54, 97, 2)
    before = image.copy()
    obs = pile_observation(image)
    np.testing.assert_array_equal(image, before)
    rich = obs[obs[:, 2] > 0]
    sparse = obs[obs[:, 2] < 0]
    assert rich[:, 0].max() == 16 * 9 / 8
    assert sparse[:, 0].max() == 4 * 9 / 8
    assert (rich[:, 3] > 2.7).all() and (sparse[:, 3] < 2.).all()
    assert np.all(obs[obs[:, 0] > 0, 1] > 0)
    np.testing.assert_allclose(np.linalg.norm(obs[:, 1:3], axis=1), obs[:, 0] > 0, atol=1e-6)
    assert not obs[obs[:, 0] == 0].any()


def test_mirroring_preserves_peaks_including_diagonal_ties_and_behind():
    image = scene()
    patch(image, 24, 24, 3)
    patch(image, 38, 81)
    patch(image, 116, 91, 2)
    patch(image, 126, 24, 4)
    obs = pile_observation(image)
    assert obs[15, 0] and obs[15, 1] > 0 and obs[15, 2] < 0
    assert np.any(obs[:, 1] < 0)
    np.testing.assert_allclose(pile_observation(image[:, :, ::-1]),
                               obs[::-1] * [1, 1, -1, 1], atol=1e-6)


def test_disconnected_clumps_in_one_sector_are_never_summed():
    image = scene()
    patch(image, 4, 68, 2)
    patch(image, 48, 72)
    obs = pile_observation(image)
    assert np.count_nonzero(obs[:, 0]) == 1
    assert obs[0, 0] == 4 * 9 / 8 and obs[0, 3] > 3.


def test_wall_screens_a_distant_pile_but_keeps_an_open_one():
    image = scene()
    patch(image, 32, 56, 2)
    patch(image, 42, 110)
    image[3, 58:61, 56:80] = .75
    obs = pile_observation(image)
    assert (obs[:, 2] < 0).any() and not (obs[:, 2] > 0).any()
    np.testing.assert_allclose(pile_observation(image[:, :, ::-1]),
                               obs[::-1] * [1, 1, -1, 1], atol=1e-6)


def test_one_ball_across_tile_edges_has_no_extra_mass():
    image = scene()
    patch(image, 46, 46)
    assert pile_observation(image)[:, 0].max() == 9 / 8


def test_reject_packed_malformed_and_nonfinite_inputs():
    image = scene()
    for frame in (image.astype(np.uint8), image[:4]):
        with pytest.raises(ValueError):
            pile_observation(frame)
    image[0, 2, 3] = np.nan
    with pytest.raises(ValueError):
        pile_observation(image)
