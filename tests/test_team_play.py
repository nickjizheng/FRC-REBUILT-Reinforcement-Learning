from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from frc_rebuilt.rl import team_play as play
from frc_rebuilt.rl.cycle_v2 import CyclePhase
from frc_rebuilt.rl.score_ppo import CollectionScorePolicy
from frc_rebuilt.rl.team_ppo import TeamPolicy, update
from scripts.rl.match_diagnostic import actor_for
from scripts.rl.train_team import step_reward, schedule


def test_reflection_only_changes_left_frame_and_lateral_state():
    p = np.arange(90).reshape(3, 30).astype(np.float32)
    frames = np.arange(90).reshape(3, 2, 3, 5)
    obs = dict(proprio=p.copy(), surround=frames.copy())
    reflected = play.left_view(obs)
    np.testing.assert_array_equal(reflected['surround'][1], frames[1, ..., ::-1])
    np.testing.assert_array_equal(reflected['surround'][[0,2]], frames[[0,2]])
    np.testing.assert_array_equal(reflected['proprio'][[0,2]], p[[0,2]])
    assert np.flatnonzero(reflected['proprio'][1] != p[1]).tolist() == [0,3,4,6,15,17]
    for k in obs:
        np.testing.assert_array_equal(play.left_view(reflected)[k], obs[k])
    action = np.arange(1., 8.)
    np.testing.assert_array_equal(play.unmirror(action), [-1,2,-3,4,5,6,7])
    np.testing.assert_array_equal(play.unmirror(play.unmirror(action)), action)


def test_announce_has_no_feedback_loop():
    drivers = [NS(shift=NS(bank=None)) for _ in range(3)]
    bank = ((1., -6.), 12, 360)
    drivers[1].shift.bank = bank
    play.announce_passes(drivers, 360)
    assert [d.shift.bank for d in drivers] == [bank]*3
    drivers[2].shift.bank = None
    play.announce_passes(drivers, 361)
    assert drivers[2].shift.bank is None


@pytest.mark.parametrize("n", [2, 3])
def test_physical_actions_and_frozen_prior(n):
    solo = CollectionScorePolicy(piles=True)
    solo.enable_strategy()
    solo.strategy.enable_anticipation()
    solo.eval().requires_grad_(False)
    frozen = actor_for(solo, False, True)
    team = TeamPolicy(play.WIDTH)
    coord = play.Coordination(team, solo, n, True)
    drivers = [NS(phase="collect"), NS(phase="shoot"), NS(phase="home")][:n]
    obs = dict(proprio=np.zeros((n,30), np.float32),
               surround=np.zeros((n,5,160,160), np.float32))
    coord.state = play.observations(obs, drivers, 420, "blue")
    actor = coord.wrap(frozen, 1)
    for kind in ("leave", "ferry", "seek", "home"):
        result, _ = actor(np.zeros(96+len(play.CHANNELS), np.float32), kind)
        assert result in (0, 1)
        assert coord.rows[-1][0].mask.nonzero().tolist() == [[1, play.OPTIONS[kind]]]
        assert coord.rows[-1][2] == 0
        summary = coord.decisions[kind]
        assert summary["offered"] == 1 and summary["changed"] == 0
        assert summary["executed_yes"] == result
        assert summary["prior_yes"] == summary["team_yes"]
    cmd = np.zeros((n, 7), np.float32)
    decision = coord.drive(cmd, drivers)
    assert decision.mask.nonzero().tolist() == [[0, 0]]
    assert not cmd[:, 3:].any() and not cmd[1:].any()
    coord.rows.append((decision, np.ones(n), 1))
    metrics = update(team, torch.optim.Adam(team.parameters()), coord.rows)
    assert metrics["counts"] == dict(drive=1, leave=1, ferry=1, receive=2)
    assert all(p.grad is None for p in solo.parameters())


def test_rewards_dont_multiply_goals_or_pay_twice_for_spills():
    tracker = NS(observe=lambda slots: np.zeros(len(slots), np.float32))
    slots = [NS(cycle_v2=NS(phase=CyclePhase.COLLECT), controller=NS(magazine=[]),
                match_scored_this_step=[]) for _ in range(3)]
    slots[1].match_scored_this_step = [87]
    slots[2].controller.magazine = [10, 14]
    seen = {10}
    first = [1., 1., 2.]
    reward = step_reward(slots, tracker, first, seen, 100)
    assert reward.sum() == pytest.approx(1.012)
    assert reward[1] > reward[2] > reward[0]
    slots[1].match_scored_this_step = []
    slots[2].controller.magazine = []
    slots[0].controller.magazine = [14]
    assert not step_reward(slots, tracker, first, seen, 110).any()


def test_recent_peer_launch_available_before_return_without_changing_solo_prior():
    from frc_rebuilt.rl.team_receive import TeamRadio
    radio = TeamRadio()
    radio.send(0, (-2., -5.), 32, 400)
    drivers = [NS(phase="collect"), NS(phase="collect")]
    obs = dict(proprio=np.zeros((2, 30), np.float32),
               surround=np.zeros((2, 5, 160, 160), np.float32))
    solo = CollectionScorePolicy(piles=True)
    solo.enable_strategy()
    solo.strategy.enable_anticipation()
    solo.eval().requires_grad_(False)
    coord = play.Coordination(TeamPolicy(play.WIDTH), solo, 2, True, radio=radio)
    coord.state = play.observations(obs, drivers, 420, "blue", radio=radio)
    assert not coord.state[0, play.PASS_FIELDS].any()
    assert not play.observations(obs, drivers, 420, "blue")[:, play.PASS_FIELDS].any()
    inputs = np.zeros(96+len(play.CHANNELS), np.float32)
    actor = coord.wrap(actor_for(solo, False, True), 1)
    actor(inputs, "leave")
    np.testing.assert_allclose(coord.rows[-1][0].state[1, play.PASS_FIELDS], [.5, .04])
    actor(inputs, "ferry")
    assert not coord.rows[-1][0].state[1, play.PASS_FIELDS].any()
    assert not inputs.any()
    assert radio.recent(1, 399) == radio.recent(1, 481) == (0., 0.)


def test_drills_excluded_and_both_layouts_evaluated():
    assert all(schedule(i)[0] != "match" for i in range(3))
    assert {schedule(i)[1:3] for i in range(3, 11)} == {
        (train, varied) for train in (True, False) for varied in (True, False)}
    assert all(schedule(i)[3:] == (0, 1599) for i in range(3, 11))
