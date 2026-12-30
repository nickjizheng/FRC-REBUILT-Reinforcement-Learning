import json
from types import SimpleNamespace as NS
import pytest
from scripts.rl import train_team as training


def test_live_volley_is_opt_in_and_requires_clock_inputs():
    from frc_rebuilt.rl.team_tempo import Profile
    assert "live_volley" not in Profile(139,.7).record()
    with pytest.raises(ValueError):
        Profile(147,.7,live_volley=True)
    profile=Profile(147,.7,window_advice=True,live_volley=True)
    assert profile.record()["live_volley"]
    d=NS(release_clock=None,time_from_launch=False)
    slots=[NS(controller=NS())]
    with pytest.raises(ValueError):
        training.configure_short_volley([d],slots,live_volley=True)
    d.time_from_launch=True
    training.configure_short_volley([d],slots,live_volley=True)
    assert d.live_volley


def test_release_clock_can_start_without_switching_auto(tmp_path):
    old={"version":1}
    assert not training.short_volley(tmp_path,115,old)
    path=tmp_path/"team_short_volley.json"
    path.write_text(json.dumps(dict(first_index=115,version=1)))
    assert not training.short_volley(tmp_path,114,old)
    assert training.short_volley(tmp_path,115,old)
    assert not training.short_volley(tmp_path,115,None)
    path.write_text(json.dumps(dict(first_index=116,version=1)))
    with pytest.raises(ValueError):
        training.short_volley(tmp_path,116,old)
    path.unlink()
    assert training.short_volley(tmp_path,115,{"version":2})


def test_departure_clock_is_per_robot_and_does_not_touch_cargo():
    drivers=[NS(release_clock=None) for _ in range(3)]
    slots=[NS(controller=NS(allow_loaded_clear=False,magazine=[1,2])) for _ in drivers]
    training.configure_short_volley(drivers,slots)
    assert drivers[0].release_clock.update(280,2,4,True) is None
    assert drivers[0].release_clock.update(284,2,4,True)=="tail"
    assert drivers[1].release_clock.update(284,2,4,True) is None
    assert all(s.controller.allow_loaded_clear and s.controller.magazine==[1,2] for s in slots)


def test_incomplete_auto_volley_keeps_its_deadline_through_handoff():
    from frc_rebuilt.rl.volley_release import ReleaseClock
    clock=ReleaseClock()
    assert clock.update(197,2,39,True) is None
    driver=NS(release_clock=clock)
    training.configure_short_volley([driver],[NS(controller=NS())])
    assert driver.release_clock.update(201,1,40,True)=="tail"
