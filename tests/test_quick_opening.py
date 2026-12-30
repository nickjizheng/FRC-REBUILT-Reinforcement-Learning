"""The release cap is measured in match ticks and never credits residual cargo."""
import json
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from scripts.rl import team_opening as opening
from frc_rebuilt.rl import alliance_opening
from frc_rebuilt.rl.custody import LaunchLedger
from frc_rebuilt.rl.cycle_v2 import CyclePhase


def test_shot_tail_is_bounded_even_if_another_ball_drops():
    from frc_rebuilt.rl.volley_release import ReleaseClock
    clock = ReleaseClock()
    for tick in (220, 310):
        assert clock.update(tick, 50, 17, False) is None
    assert clock.update(321, 50, 17, True) is None
    assert clock.update(350, 2, 65, True) is None
    assert clock.update(353, 1, 66, True) is None
    assert clock.update(354, 1, 66, True) == "tail"
    clock.reset()
    assert clock.update(444, 0, 68, False) == "empty"
    clock.reset()
    assert clock.update(500, 17, 68, True) is None
    assert clock.update(560, 8, 77, True) == "deadline"


def test_release_keeps_stored_and_airborne_ids():
    from frc_rebuilt.rl.volley_release import release_score
    ledger = LaunchLedger(airborne={5})
    ledger.begin_dump('score', {2, 4})
    c = NS(magazine=[2, 4], state_machine=NS(set_continuous=lambda _:None, finish_single=lambda:None))
    cycle = NS(phase=CyclePhase.SCORE, _score_dump_active=True, _score_dump_ledger=object())
    cycle._set_phase = lambda phase: setattr(cycle, "phase", phase)
    slot = NS(controller=c, cycle_v2=cycle, custody=NS(launches=ledger), dumping=True, dump_mode="score")
    release_score(slot)
    assert c.magazine == [2,4] and ledger.airborne == {5}
    assert not slot.dumping and ledger.dump_mode is None
    assert not cycle._score_dump_active and cycle.phase is CyclePhase.LEAVE


def pose(x, y, load, extension=1):
    p = np.zeros(22)
    p[0], p[1], p[2], p[8], p[10] = x/8, y/8, 1., load/8, extension
    return p


def wing(i=0):
    from frc_rebuilt.rl import alliance_opening_203 as auto
    params = json.loads((Path(opening.__file__).parent/'routes'/'auto203.json').read_bytes())
    d = auto.build(params)[i]
    d.phase = "shoot"
    return d


def test_empty_release_on_first_observation_without_landing_gate():
    d = wing()
    cmd = d.command(143, pose(2.9,-5.75,0))
    assert d.phase == 'exit' and np.linalg.norm(cmd[:3]) > .1
    assert cmd[4] < 0 and cmd[5] < 0


def test_small_tail_can_fold_while_moving_and_blocked_mechanism_bypasses():
    d = wing(1)
    p = pose(-2.9,-5.75,2)
    d.command(140, p)
    d.command(141, p)
    cmd = d.command(144, p)
    assert d.phase == 'exit' and cmd[4] < 0 and cmd[5] < 0
    assert np.linalg.norm(cmd[:3]) > .1
    d.blocked = True
    cmd = d.command(152, pose(-3.31,-5.32,1))
    assert d.bypass and cmd[0] > .1 and cmd[5] < 0


def test_shared_bump_remains_available_to_center_while_wing_clears():
    d = wing()
    d.shared = d.blocked = True
    d.command(130,pose(2.9,-5.7,0))
    cmd = d.command(145,pose(3.31,-5.32,1))
    assert not d.bypass and cmd[4] < 0
    d.shared = d.blocked = False
    # While a stowing carrier is moving, finish the fold rather than
    # declaring a jam on the very tick that the obstruction clears.
    assert d.command(146,pose(3.31,-5.32,1,.45))[4] < 0
    assert d.command(151,pose(3.31,-5.32,1,.01))[1] > .65 and not d.bypass


def test_bump_alignment_error_does_not_command_reversal_on_the_crest():
    d = wing(1)
    d.command(130,pose(-2.9,-5.7,0))
    d.blocked = True
    d.command(139,pose(-3.32,-5.32,1))
    assert d.command(153,pose(-1.54,-5.48,2))[1] > .5
    p = pose(-1.55,-4.28,2)
    p[2:4] = [.9,.43]
    assert d.command(160,p)[1] > .45


def test_opening_prespin_only_powers_an_enabled_deployed_intake():
    from frc_rebuilt.competition_robot import CompetitionRobotController
    c = CompetitionRobotController()
    c.intake_on = True
    assert not c.intake_running
    c.pickup_prespin = True
    assert c.intake_running and not c._feed and c._feed_positions() == (0.,0.)
    c.intake_on = False
    assert not c.intake_running
    c.intake_on = True
    c.set_storage_extended(False)
    assert not c.intake_running
    c.set_storage_extended(True)
    c.intake_extension = .85
    assert not c.intake_running


@pytest.mark.parametrize("i,side",[(0,1),(1,-1)])
def test_wings_track_side_fuel_without_curling_back_to_hub(i,side):
    d = wing(i)
    d.command(143,pose(side*2.91,-5.75,0))
    d.command(168,pose(side*3.33,-2.4,0,0.02))
    for t,y in ((176,-1.),(184,-.1),(189,.15)):
        cmd = d.command(t,pose(side*2.59,y,6))
        assert d.phase == "collect" and abs(cmd[0]) < .12 and cmd[1] > .25
        assert abs(cmd[2]) < .18 and cmd[3] > 0 and cmd[5] < 0
    assert not d.command(200,pose(side*2.59,.4,12))[:3].any()
