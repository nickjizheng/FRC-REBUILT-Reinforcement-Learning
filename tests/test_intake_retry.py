"""Automatic pickup retries use only the existing throat and high-level sensors."""

import numpy as np
import pytest

from frc_rebuilt.competition_robot import CompetitionRobotController


def blocked():
    c = CompetitionRobotController()
    c.chassis_velocity = lambda: (np.zeros(3), 0.)
    c.intake_on = True
    c.intake_transit = {1: 1}
    c.magazine = [0]
    c._previous_local = np.array([[0., 0., .62], [.4, 0., .14]])
    return c


@pytest.mark.parametrize("hz", [30, 60])
def test_packed_throat_relaxes_then_retries_before_braking(hz):
    c = blocked()
    states = []
    for _ in range(4 * hz):
        c.step_mechanisms(1/hz)
        states.append(c.intake_retry_phase)
        assert c.intake_running == (states[-1] in ("idle", "retry"))
        assert not c._feed and c._feed_positions() == (0., 0.)
    assert states[:int(.6 * hz) - 1] == ["idle"] * (int(.6 * hz) - 1)
    assert states[int(.6 * hz) - 1] == "relief"
    assert states.count("relief") == 3 * 4 * hz // 30
    assert states.count("retry") == 3 * hz // 2
    assert states[-1] == "blocked"
    assert c.magazine == [0] and c.intake_transit == {1: 1}
    c.reset_match_state()
    assert c.intake_retry_phase == "idle" and not c.intake_running


def test_retry_requires_queued_fuel_and_stops_on_interlock():
    c = blocked()
    for _ in range(23):
        c.step_mechanisms()
    assert c.intake_retry_phase == "retry" and c.intake_running
    c.state_machine.set_emergency_stop(True)
    assert not c.intake_running
    c.state_machine.set_emergency_stop(False)
    c.state_machine.press_hold()
    assert not c.intake_running
    c._feed = True
    assert c.intake_running and c.intake_retry_phase == "idle"
    c._feed = False
    c.state_machine.release_hold()
    c.set_storage_extended(False)
    c.intake_on = True
    assert not c.intake_running
    c.set_storage_extended(True)
    c.intake_on = False
    c.step_mechanisms()
    assert not c.intake_running and c._intake_stall_s == 0.
    c.intake_on = True
    c.intake_transit.clear()
    assert not c.intake_running


def test_disabled_retry_keeps_original_hard_cutoff():
    c = blocked()
    c.intake_retry_enabled = False
    for i in range(120):
        c.step_mechanisms()
        assert c.intake_running == (i < 17)
