import hashlib
import json
from types import SimpleNamespace as NS

import numpy as np
import pytest

from scripts.rl import team_joint, train_team


def profile(tmp_path, rank=0):
    folder=tmp_path/f'field{rank}'
    folder.mkdir()
    latest=folder/'latest_team.pt'
    latest.write_bytes(b'fake-weights')
    spec=dict(version=1,rank=rank,fields=3,first=229,stop=235,seed_offset=50000,
              parent=hashlib.sha256(latest.read_bytes()).hexdigest(),variant='progress')
    (folder/'team_joint.json').write_text(json.dumps(spec))
    return folder,latest,spec


def test_field_seed_and_parent(tmp_path):
    seeds=set()
    for rank in range(3):
        out,f,spec=profile(tmp_path,rank)
        assert team_joint.plan_for(out,229,f,{'index':228},235)==spec
        args=NS(seed=9901,layout_plan=dict(first_index=163,official_only=True),joint=spec)
        training=train_team.match_settings(args,229)
        assert training[:5]==('match',True,False,0,1599)
        seeds.add(training[5])
        assert train_team.match_settings(args,233)[:5]==('match',False,False,0,1599)
        assert team_joint.plan_for(out,230,f,{'index':229,'joint':spec},235)==spec
        with pytest.raises(ValueError):team_joint.plan_for(out,229,f,{'index':228},235,True)
        f.write_bytes(b'wrong')
        with pytest.raises(ValueError):team_joint.plan_for(out,229,f,{'index':228},235)
        (out/'team_joint.json').unlink()
        with pytest.raises(ValueError):team_joint.plan_for(out,230,f,{'index':229,'joint':spec},235)
    assert len(seeds)==3


def test_progress_penalty_excludes_motion_gains_shoot_and_overrides():
    history=team_joint.Progress(3)
    state=np.zeros((3,63),np.float32)
    state[:,8]=17/64
    phases=['collect','return','shoot']
    for tick in range(21):
        state[1,0]=tick/80
        signal=history.observe(tick,state,phases)
        if tick<20: assert not signal.any()
    np.testing.assert_allclose(signal,[1,0,0])
    active=np.ones(3,bool)
    held=[17,17,17]
    assert not history.cost(~active,phases,held).any()
    assert not history.cost(active,phases,[18,17,17]).any()
    assert not history.cost(active,['return','return','shoot'],held).any()
    np.testing.assert_allclose(history.cost(active,phases,held),[.025,0,0])
    state[0,8]=18/64
    assert not history.observe(21,state,phases).any()
    for t in range(22,42):history.observe(t,state,phases)
    assert history.severity[0]==1
    assert not history.observe(44,state,phases).any()
    np.testing.assert_allclose(history.report()['cost'],[.025,0,0])


def test_idle_phases_have_no_cost_or_sensor_mutation():
    state=np.zeros((3,63),np.float32)
    start=state.copy()
    history=team_joint.Progress(3)
    for tick in range(22):
        history.observe(tick,state,['exit','home','ferry'])
        assert not history.cost([True]*3,['exit','home','ferry'],[0]*3).any()
    np.testing.assert_array_equal(state,start)


def test_motor_stall_feedback_only_changes_leave_observation():
    from frc_rebuilt.rl import team_play as play
    from frc_rebuilt.rl.team_ppo import TeamPolicy
    from frc_rebuilt.rl.score_ppo import CollectionScorePolicy
    from scripts.rl.match_diagnostic import actor_for
    solo=CollectionScorePolicy(piles=True)
    solo.enable_strategy()
    solo.strategy.enable_anticipation()
    solo.eval().requires_grad_(False)
    coord=play.Coordination(TeamPolicy(play.WIDTH),solo,3,True)
    coord.state=np.zeros((3,play.WIDTH),np.float32)
    actor=coord.wrap(actor_for(solo,False,True),1)
    features=np.zeros(96+len(play.CHANNELS),np.float32)
    col=45+play.CHANNELS.index('blocked')
    actor(features,'leave')
    old=coord.rows[-1][0]
    coord.blocked_motion=np.array([.25,.75,.5])
    actor(features,'leave')
    changed=coord.rows[-1][0]
    expected=old.state.clone()
    expected[1,col]=.75
    assert changed.state.equal(expected)
    assert changed.prior_logits.equal(old.prior_logits)
    actor(features,'ferry')
    assert not coord.rows[-1][0].state[:,col].any()
    features[96+play.CHANNELS.index('blocked')]=1
    actor(features,'leave')
    assert coord.rows[-1][0].state[1,col].item()==1
    assert not coord.state.any()
