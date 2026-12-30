import json

import numpy as np
import pytest

from frc_rebuilt.rl.auto_clearance import clearance


def test_all_pairs_and_asymmetric_envelope():
    result = clearance([[[0, 0, 0], [1.20, 0, 180], [0, .80, 0]]])
    assert result["pair"] == [0, 2]
    assert result["time_s"] == 0.
    assert result["gap_m"] == pytest.approx(-.06)
    assert set(result["pairs"]) == {"0-1", "0-2", "1-2"}
    assert result["pairs"]["0-1"]["gap_m"] == pytest.approx(.02)
    assert json.loads(json.dumps(result, allow_nan=False)) == result


def test_mid_interval_crossing_and_final_endpoint():
    p = np.array([[[0, 0, 0], [-2, 0, 0], [0, 5, 90]],
                  [[0, 0, 0], [2, 0, 0], [0, 3, 90]]], dtype=float)
    assert clearance(p, 1)["gap_m"] == pytest.approx(.83)
    result = clearance(p, 4)
    assert result["time_s"] == .05
    assert result["gap_m"] == pytest.approx(-.86)
    assert result["pairs"]["0-2"]["time_s"] == .1
    assert result["pairs"]["0-2"]["gap_m"] == pytest.approx(3 - .58 - .43)


def test_yaw_takes_short_arc_across_wrap():
    p = [[[0, 0, 179], [0, .9, 0], [8, 8, 0]],
         [[0, 0, -179], [0, .9, 0], [8, 8, 0]]]
    assert clearance(p, 8)["gap_m"] > .02


def test_rotated_axes_can_separate_diagonal_neighbors():
    p = [[[0, 0, 0], [.80, .80, 45], [8, 8, 0]]]
    expected = (1.60 - .59 - .43) / np.sqrt(2) - .58
    assert clearance(p)["gap_m"] == pytest.approx(expected)


@pytest.mark.parametrize("samples", [0, -1, 1.5, True])
def test_invalid_subdivision(samples):
    with pytest.raises(ValueError):
        clearance(np.zeros((1, 3, 3)), samples)


@pytest.mark.parametrize("p", [[], np.zeros((3, 3)), np.zeros((0, 3, 3)),
                               np.full((2, 3, 3), np.nan)])
def test_invalid_poses(p):
    with pytest.raises(ValueError):
        clearance(p)
