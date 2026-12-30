import numpy as np
import pytest

from frc_rebuilt.rl.stall_monitor import StallMonitor


def test_pickup_requires_sustained_command_and_no_new_fuel():
    m = StallMonitor()
    for i in range(24):
        assert m.push("collect", np.array([2., -.9]), 8 + i // 6, [-.2, .4]) is None
    events = [m.push("collect", [2., -.9 + .04 * (-1)**i], 11, [-.2, .4])
              for i in range(15)]
    assert "pickup_stall" in events
    m.clear()
    assert m.push("collect", [2., -.9], 11, [-.2, .4]) is None


@pytest.mark.parametrize("load,drive", [(50, [0., .7]), (8, [0., 0.]), (8, [.05, .08])])
def test_full_idle_and_weak_commands_do_not_trigger(load, drive):
    m = StallMonitor()
    for _ in range(30):
        assert m.push("collect", [0., 0.], load, drive) is None


def test_no_false_trigger_during_direction_changes_or_motion():
    m = StallMonitor()
    for i in range(36):
        assert m.push("collect", [.065 * i, 0.], 8, [.65, 0.]) is None
    m.clear()
    for i in range(36):
        assert m.push("collect", [0., 0.], 8, [.65 * (-1)**(i // 5), 0.]) is None


def test_phase_switch_resets_history_and_return_can_stall_when_loaded():
    m = StallMonitor()
    for _ in range(11):
        assert m.push("collect", [-.8, -1.9], 12, [-.7, 0.]) is None
    reports = [m.push("return", [-.8, -1.9], 51, [-.7, 0.], -1.52)
               for _ in range(16)]
    assert reports[:10] == [None] * 10
    assert "return_stall" in reports


@pytest.mark.parametrize("lane", [-1.52, 1.52])
def test_bump_knockback_under_reverse_command(lane):
    m = StallMonitor()
    for y in np.linspace(-1.95, -3.2, 14):
        assert m.push("return", [lane, y], 49, [0., -.7], lane) is None
    reports = [m.push("return", [lane, y], 49, [0., -.7], lane)
               for y in np.linspace(-3.2, -2.63, 8)]
    assert "bump_retreat" in reports


def test_crossing_and_parking_do_not_trigger():
    m = StallMonitor()
    for y in np.linspace(-1., -5.1, 40):
        assert m.push("return", [1.52, y], 49, [0., -.7], 1.52) is None
    for _ in range(20):
        assert m.push("return", [1.52, -4.96], 49, [0., -.7], 1.52) is None


def test_slow_but_productive_climb_does_not_trigger():
    m = StallMonitor()
    for y in np.linspace(-3., -3.4, 40):
        assert m.push("return", [1.52, y], 50, [0., -.7], 1.52) is None


def test_command_release_cancels_recovery():
    m = StallMonitor()
    for _ in range(12):
        assert m.push("collect", [2., -.9], 8, [.5, 0.]) is None
    assert m.push("collect", [2., -.9], 8, [0., 0.]) is None


def test_inputs_never_silently_corrupt_detection():
    m = StallMonitor()
    with pytest.raises(ValueError):
        m.push("collect", [np.nan, 0], 10, [0., 1.])
    with pytest.raises(ValueError):
        m.push("score", [0., 0.], 10, [0., 1.])
