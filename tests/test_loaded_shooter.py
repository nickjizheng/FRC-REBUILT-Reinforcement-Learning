import pytest

from tools import validate_loaded_shooter as loaded


def test_bridge_replay_distinguishes_a_long_miss_from_a_carpet_breach():
    from tools.validate_shooter import below_carpet

    assert below_carpet((1., -4., -.01))
    assert not below_carpet((1., -4., .075))
    assert not below_carpet((-3.5074, 11.7871, -.4388))
    assert not below_carpet((4.5, 0., -.05))
    assert not below_carpet((0., -9., -.05))


@pytest.mark.parametrize("mode", range(3))
def test_fifty_ball_route_keeps_preloads_and_centres_last_pair(mode):
    x, y, _, positions = loaded.layout(mode, 50)
    assert len(positions) == 50
    coordinate, center = (0, x) if mode == 0 else (1, y)
    assert [p[coordinate] - center for p in positions[-2:]] == pytest.approx([-.085, .085])
    assert positions[:-2] == loaded.layout(mode)[-1][:48]


def test_unload_rate_requires_every_starting_id_and_includes_last_two():
    shots = [{"id": i, "fired_s": t} for i, t in [(2, 1.), (4, 1.2), (2, 1.3), (1, 1.4)]]
    start = {1, 2, 3, 4}
    assert loaded.unload_metrics(start, shots, .5)["full_bps"] is None
    shots.append({"id": 3, "fired_s": 2.5})
    result = loaded.unload_metrics(start, shots, .5)
    assert result["full_bps"] == 2.
    assert result["last_two_s"] == pytest.approx(1.3)
    assert result["feed_to_empty_s"] == 2.
    assert loaded.unload_metrics(start, shots, None)["full_bps"] is None
