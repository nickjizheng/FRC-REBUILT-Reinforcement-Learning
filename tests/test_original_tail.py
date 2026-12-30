"""Captured FUEL replay must reject incomplete rings and mismatched match logs."""
import json

import numpy as np
import pytest

from scripts.rl.original_tail import load_tail


@pytest.fixture
def pair(tmp_path):
    # Deliberately put the latest tick in the penultimate ring row.
    ring = np.zeros((40, 2), dtype=[
        ("tick", "i4"), ("phase", "U12"), ("state", "f4", (7,)),
        ("drive", "f4", (3,)), ("load", "i4"), ("shots", "i4"),
        ("height_m", "f4"), ("chassis_wxyz", "f4", (4,)), ("intake_rad", "f4"),
        ("fuel", "f4", (504, 3)), ("pending", "i4"), ("released", "i4"),
    ])
    paths, motion, episodes = [], [], []
    for slot, layout in enumerate(("official", "random")):
        rows = [[t] for t in range(1559)]
        states = [[0.] * 5 for _ in rows]
        for t in range(1559, 1599):
            k = max(0, t - 1580)
            goals = 264 + k + slot
            e = ring[t % 40, slot]
            e["tick"] = t
            e["phase"] = "shoot"
            e["state"] = [-.215012, -.72, 1., 0., 0., 0., 0.]
            e["drive"] = [.15001, .01, 0.]
            e["height_m"] = .003
            e["chassis_wxyz"] = [.8, 0., 0., .6]
            e["intake_rad"] = .2
            e["load"], e["shots"] = 27-k, 276+k
            e["pending"], e["released"] = k, 264+slot
            e["fuel"][:, 1] = (t - 1559) / 12
            e["fuel"][0] = [13.75, slot, -2.]  # measured in the HUB routing queue
            rows.append([t, "shoot", -1.7201, -5.76, 27-k, 276+k, goals,
                         .15, .01, 0., -1., 1., -1., -1.])
            states.append([1., 0., 0., 0., 0.])
        rows.append([1599, *rows[-1][1:]])
        states.append(states[-1])
        paths.append(rows)
        motion.append(states)
        episodes.append(dict(slot=slot, layout=layout, verified=282+slot))
    archive = tmp_path/"0131_train.json"
    sidecar = tmp_path/"seed_137300_example.npy"
    archive.write_text(json.dumps(dict(
        summary=dict(label="0131_train", seed=137300, ticks=1599),
        paths=paths, motion=motion, episodes=episodes)))
    np.save(sidecar, ring)
    return archive, sidecar


def test_measured_coordinates_and_match_time_survive_export(pair, tmp_path):
    trace, sidecar = pair
    ring = np.load(sidecar)
    tail = load_tail(trace, sidecar)
    ticks = np.arange(1559, 1599)
    np.testing.assert_array_equal(tail.ticks, ticks)
    assert tail.rows == json.loads(trace.read_text())["paths"][0][1559:1599]
    assert [tail.rows[0][6], tail.rows[-1][6]] == [264, 282]
    original = ring[ticks % 40, 0]
    np.testing.assert_array_equal(tail.xyz[:, :2], original["state"][:, :2]*8)
    np.testing.assert_array_equal(tail.xyz[:, 2], original["height_m"])
    np.testing.assert_array_equal(tail.wxyz, original["chassis_wxyz"])
    np.testing.assert_array_equal(tail.fuel, original["fuel"])
    np.testing.assert_array_equal(tail.intake_rad, original["intake_rad"])
    out = tmp_path/"replay"
    tail.save(out)
    assert json.loads((out/"path.json").read_text()) == tail.rows
    meta = json.loads((out/"original_tail.json").read_text())
    assert (meta["start_tick"], meta["end_tick"], meta["match_ticks"]) == (1559, 1598, 1599)
    assert (meta["start_goals"], meta["end_goals"], meta["original_goals"]) == (264, 282, 282)
    assert meta["hz"] == 10 and meta["layout"] == "official"
    with np.load(out/"original_tail.npz", allow_pickle=False) as arrays:
        for field in ("ticks", "xyz", "wxyz", "fuel", "intake_rad"):
            np.testing.assert_array_equal(arrays[field], getattr(tail, field))
    assert load_tail(trace, sidecar, 1).fuel[0, 0, 1] == 1


@pytest.mark.parametrize("key,value", [
    ("tick", -1), ("tick", 1597), ("height_m", np.nan), ("fuel", np.nan),
    ("chassis_wxyz", 0.), ("phase", "return"), ("load", 0), ("released", 0),
    ("drive", .9), ("state", 0.), ("shots", 5), ("intake_rad", np.inf),
])
def test_wrong_or_incomplete_capture_rejected(pair, key, value):
    trace, sidecar = pair
    ring = np.load(sidecar)
    ring[0, 0][key] = value
    np.save(sidecar, ring)
    with pytest.raises(ValueError):
        load_tail(trace, sidecar)


def test_different_seed_or_nonexistent_slot_rejected(pair):
    trace, sidecar = pair
    with pytest.raises(ValueError):
        load_tail(trace, sidecar, 2)
    wrong = sidecar.with_name("seed_7_other.npy")
    wrong.write_bytes(sidecar.read_bytes())
    with pytest.raises(ValueError, match="seed"):
        load_tail(trace, wrong)
