"""The timing estimate must affect pre-action logits only on plausible offers."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from frc_rebuilt.rl import team_windows as windows
from frc_rebuilt.rl.shift_timing import Timing
from frc_rebuilt.rl.team_play import Coordination, WIDTH


def offer(tick, kind="leave", *, load=30, gain=2, visible=0., mass=0.,
          distance=1., busy=False, blocked=False, parity="blue"):
    state = np.zeros((3, WIDTH), np.float32)
    state[0, 0] = .2
    state[0, 19] = visible / (visible + 5.)
    if busy:
        state[1, [0, 1, 15]] = [.2, -.2, 1.]
    target = NS(mass=mass, distance=distance, turn=0.)
    f = Timing().observe(tick, parity, 0., load, gain, blocked, target, after_pause=True)
    return windows.trip_adjustment(kind, state, 0, f, tick, parity, True)


def test_preserve_productive_pickup_only_with_time_to_deliver():
    assert -1.5 <= offer(1300) < offer(1300, gain=0) == 0.
    assert offer(1300, visible=8., gain=0) < 0.
    assert offer(1370) < offer(1370, busy=True)
    assert offer(1300, blocked=True) == offer(1480) == 0.
    assert offer(1300, parity=None) == offer(780) == offer(1040) == 0.
    assert offer(1150, parity="red") == offer(1300, "ferry") == 0.


def test_home_advice_needs_visible_fuel_and_time_to_relaunch():
    assert 0 < offer(1450, "home", mass=4, load=0) <= 1.5
    assert offer(1450, "home", mass=4, load=0) > offer(1220, "home", mass=4, load=0)
    assert offer(1450, "home", mass=0, load=0) == 0.
    assert offer(1450, "seek", mass=6, load=0) == 0.
    assert offer(1570, "home", mass=4, distance=3, load=0) == 0.


def test_fit_excludes_an_airborne_score_and_an_exit_before_the_last_opening():
    from scripts.rl.fit_team_timing import exit_examples

    # One late goal in flight, one return without a launch, then one new volley.
    path = [[t, "exit", 0., 0., 0, 10, 8] for t in range(1599)]
    for row in path[1230:]:
        row[6] = 9
    for row in path[1480:]:
        row[5] = 11
    changes = [(750, "exit"), (910, "shoot"), (1200, "exit"), (1320, "shoot"),
               (1340, "exit"), (1470, "shoot")]
    robot = dict(path=path, events=[dict(t=t, phase=phase) for t, phase in changes])
    examples = list(exit_examples(robot, "blue"))
    assert [shot for _, shot in examples] == [False, True]
    assert [budget for budget, _ in examples] == pytest.approx([38.4, 24.4])


def test_log_time_fit_recovers_observed_odds_at_two_budgets():
    from scripts.rl.fit_team_timing import fit

    # At 0 seconds the odds are 1:3 and at 2 seconds 3:1.
    examples = [(0., x) for x in (1, 0, 0, 0)] + [(2., x) for x in (1, 1, 1, 0)]
    assert fit(examples) == pytest.approx((-np.log(3), 2.))


def test_policy_can_reverse_advice_and_ppo_reuses_the_actual_logit():
    import torch
    from frc_rebuilt.rl.team_ppo import TeamPolicy, update

    torch.set_num_threads(1)
    team = TeamPolicy(WIDTH)
    solo = NS(distribution=lambda *_: (NS(logits=torch.tensor(.2)), None))

    def frozen(*args, **kwargs):
        return 0, NS(state=None)

    frozen.strategy = frozen.piles = True
    f = Timing().observe(1300, "blue", 0., 30, 2, False, after_pause=True)

    def choose(*, enabled=False, explore=False):
        coord = Coordination(team, solo, 3, explore)
        coord.state = np.zeros((3, WIDTH), np.float32)
        coord.window_clock = (1300, "blue", True)
        coord.adaptive_cycle = True
        if enabled:
            coord.timing_enabled = True
        act, _ = coord.wrap(frozen, 0)(np.r_[np.zeros(96), f], "leave")
        return act, coord

    assert choose()[0] == 1
    assert choose(enabled=True)[0] == 0
    with torch.no_grad():
        team.options.bias[1] = 2.
    assert choose(enabled=True)[0] == 1
    _, coord = choose(enabled=True, explore=True)
    sample = coord.rows[0][0]
    assert sample.prior_logits[0, 1] < 0.
    assert sample.mask[0].tolist() == [False, False, True, False]
    assert not sample.mask[1:].any()
    assert coord.decisions["leave"]["timing_offers"] == 1
    stats = update(team, torch.optim.Adam(team.parameters()), coord.rows, epochs=1)
    assert stats["ratio"] == pytest.approx(1.)
