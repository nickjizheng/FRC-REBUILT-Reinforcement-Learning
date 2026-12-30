"""Regression checks for BUMP retry in local159 #250 and plus #237."""
from types import SimpleNamespace as NS
import json

import numpy as np
import pytest

from frc_rebuilt.rl.cycle_v2 import CyclePhase
from frc_rebuilt.rl.ramp_departure import RampDeparture, intervention_plan


def test_block_opt_in_expires_and_detects_invalid_schedule(tmp_path):
    assert intervention_plan(tmp_path,243) is None
    f=tmp_path/'team_intervention_0243.json'
    plan=dict(version=1,first=243,exit=True,returns=True,late=False)
    f.write_text(json.dumps(plan))
    assert intervention_plan(tmp_path,242) is None
    assert all(intervention_plan(tmp_path,i)==plan for i in range(243,251))
    assert intervention_plan(tmp_path,251) is None
    for update in (dict(first=244),dict(exit=1),dict(unknown=True),dict(version=2)):
        f.write_text(json.dumps(dict(plan,**update)))
        with pytest.raises(ValueError):
            intervention_plan(tmp_path,243)


def scenario(side=1,y=-4.42,load=10):
    x=side*1.55
    p=np.zeros((3,12))
    p[:,2]=1.
    p[:,:2]=np.array([(x,y),(-x,-5.),(0.,1.)])/8
    s=NS(controller=NS(magazine=list(range(load)),_feed=False),dumping=False,
         cycle_v2=NS(phase=CyclePhase.LEAVE))
    d=NS(phase='exit',starts=1236,handoffs=1,events=[],exit_lane=side*1.52,
         path=[[t,'exit',x,y,load,0,0,0,.72,0,-1,1,-1,-1] for t in range(1380,1400)])
    blocked=np.zeros(3,bool)
    guard=RampDeparture(3)
    def run(t):
        cmd=np.tile([0.,.72,0.,-1.,1.,-1.,-1.],(3,1))
        mask=guard.apply([s,s,s],[d,NS(phase="return"),NS(phase="collect")],p,cmd,t,blocked)
        assert not mask[1:].any()
        assert np.allclose(cmd[:,3:],[-1,1,-1,-1])
        return mask[0],cmd[0,:3]
    return s,d,p,blocked,run,guard


@pytest.mark.parametrize('side',(-1,1))
@pytest.mark.parametrize('y,load',[(-4.42,10),(-3.50,0),(-4.46,53)])
def test_recoil_then_retry_only_after_reaching_carpet(side,y,load):
    s,d,p,blocked,run,g=scenario(side,y,load)
    held,cmd=run(1400)
    assert held and -.65<=cmd[1]<-.2 and cmd[0]==cmd[2]==0
    p[0,1]=-5.04/8
    assert run(1401)[1][1]<0
    p[0,1]=-5.6/8
    p[0,5]=-.3
    assert run(1402)[1][1]<=.4
    p[0,5]=0.
    assert run(1403)[1][1]>.72
    p[0,1]=-3.1/8
    assert not run(1404)[0]
    assert g.report()['cleared']==1
    p[0,1]=y/8
    for t in range(1405,1440):
        d.path.append([t-1,'exit',side*1.55,y,load,0,0,0,.72,0,-1,1,-1,-1])
        assert not run(t)[0]
    assert g.report()['starts']==1


@pytest.mark.parametrize('case',['moving','turning','wrong_lane','not_exit','dump','feed','yaw',
                                 'new','peer','incoming','guided','idle','brief','gain','trench','away'])
def test_stall_does_not_capture_a_working_or_obstructed_departure(case):
    s,d,p,b,run,g=scenario()
    if case=='moving':p[0,5]=.10
    if case=='turning':p[0,6]=.12
    if case=='wrong_lane':p[0,0]=.6/8
    if case=='not_exit':d.phase='shoot'
    if case=='dump':s.dumping=True
    if case=='feed':s.controller._feed=True
    if case=='yaw':p[0,2:4]=(.75,.66)
    if case=='new':d.handoffs=0
    if case=='peer':p[1,:2]=(1.5/8,-5.7/8)
    if case=='incoming':
        p[1,:2]=(1.5/8,-1.8/8)
        p[1,5]=-.42
    if case=='guided':b[0]=True
    if case=='idle':
        for row in d.path:row[8]=0.
    if case=='brief':d.path=d.path[-8:]
    if case=='gain':d.path[-9][3]-=.27
    if case=='trench':p[0,0]=3.2/8
    if case=='away':p[0,1]=-2.5/8
    held,cmd=run(1400)
    assert not held and np.allclose(cmd,[0,.72,0])
    assert g.report()['starts']==0


def test_aborts_on_new_traffic_and_releases_at_timeout():
    s,d,p,b,run,g=scenario()
    assert run(1400)[0]
    p[1,:2]=np.array([1.52,-5.6])/8
    assert np.allclose(run(1401)[1],[0,0,0])
    assert not run(1402)[0]
    s,d,p,b,run,g=scenario()
    held=[run(t)[0] for t in range(1400,1470)]
    assert 0<sum(held)<=40 and not held[-1]
    assert g.report()['timeouts']==1
