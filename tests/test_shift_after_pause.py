"""The disabled interval ends at 23 s physical time and 20 s active time."""
from types import SimpleNamespace as NS

import numpy as np

from frc_rebuilt.rl.shift_timing import CHANNELS, prep_ticks, window
from frc_rebuilt.rl.team_play import observations
from scripts.rl.shift_play import ShiftPlay


def test_result_is_caused_by_the_completed_pause_and_real_parity():
    old, resumed = ShiftPlay(), ShiftPlay()
    resumed.after_pause = True
    pose = np.zeros(30, np.float32)

    def read(driver, tick, parity):
        driver.parity = parity
        return dict(zip(CHANNELS, driver.features(tick, pose, 0, "leave")))

    # Even a prediction whose arrival time is after the announcement must
    # not leak a fixed-parity curriculum into observations before it.
    assert read(resumed, 199, "red") == read(resumed, 199, "blue")
    for tick in (200, 229):
        assert read(old, tick, "red") == read(old, tick, "blue")
        assert not read(resumed, tick, None)["announced"]
        red = read(resumed, tick, "red")
        blue = read(resumed, tick, "blue")
        assert red["announced"] and blue["announced"]
        assert red["arrival_open"] > blue["arrival_open"]
        assert window(tick, "red", after_pause=True)[1] > window(tick, "blue", after_pause=True)[1]
    for parity in ("red", "blue"):
        assert read(old, 230, parity) == read(resumed, 230, parity)


def test_team_window_uses_per_driver_clock_without_moving_the_ferry_interlock():
    first, second = ShiftPlay(anticipate=True), ShiftPlay(anticipate=True)
    first.after_pause = True
    drivers = [NS(phase="collect", shift=x) for x in (first, second)]
    obs = dict(proprio=np.zeros((2, 30), np.float32),
               surround=np.zeros((2, 5, 160, 160), np.float32))
    assert np.array_equal(*observations(obs, drivers, 199, "red")[:, 35:37])
    span = observations(obs, drivers, 200, "red")[:, 36]
    assert span[0] == 1 and span[1] < .5
    assert np.array_equal(*observations(obs, drivers, 230, "red")[:, 35:37])
    # Earlier knowledge does not mean earlier legal ferry release.
    first.parity = "blue"
    assert not first.offer_ferry(None, None, 200, obs["proprio"][0], None, None)
    assert prep_ticks(200, "blue", 12, after_pause=True) == -1
    assert prep_ticks(300, "blue", 6, after_pause=True) == 31
    assert prep_ticks(330, "blue", 6, after_pause=True) == 1
    assert prep_ticks(331, "blue", 6, after_pause=True) == 0
