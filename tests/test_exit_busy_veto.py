"""A loaded retry must not prefer an occupied crossing over an open one."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from frc_rebuilt.rl.team_recovery import AllianceRecovery, _State


def replay(side, peers, y=-6.315):
    old = side*1.52
    xy = (-2.89*side, y)
    driver = NS(events=[],exit_lane=old)
    state = _State(phase="exit",start=0,target=(old,-5.54),at=0,anchor=xy,progress_at=0)
    pose = np.array([xy[0]/8,y/8,1.,0.,0.,0.,0.])
    cmd = AllianceRecovery._exit(state,driver,pose,xy,[(x*side,y) for x,y in peers],60)
    assert driver.events[-1]["reason"]=="exit_retry" and np.isfinite(cmd).all()
    return state.target[0],tuple(cmd),[e["reason"] for e in driver.events]


@pytest.mark.parametrize("side",[-1,1])
def test_retry_uses_free_lane(monkeypatch,side):
    # R3, 142.3 s. The old nominal cost prefers an occupied ramp.
    peers=[(-1.6133,-5.5998),(-1.5213,-2.6748)]
    monkeypatch.setenv("FRC_EXIT_BUSY_VETO","0")
    assert replay(side,peers)[0]==-side*1.52
    monkeypatch.setenv("FRC_EXIT_BUSY_VETO","1")
    target,_,events=replay(side,peers)
    assert target==side*1.52 and events==["exit_busy_veto","exit_retry"]


@pytest.mark.parametrize("peers,y", [
    ([], -6.315), ([(-1.61,-5.6),(1.61,-4.1)], -6.315),
    ([(-1.61,-1.2)],-6.315), ([(-1.61,-5.6)],-4.15)])
def test_retry_preserves_unaffected_paths(monkeypatch,peers,y):
    monkeypatch.setenv("FRC_EXIT_BUSY_VETO","0")
    old=replay(1,peers,y)
    monkeypatch.setenv("FRC_EXIT_BUSY_VETO","1")
    assert replay(1,peers,y)==old
