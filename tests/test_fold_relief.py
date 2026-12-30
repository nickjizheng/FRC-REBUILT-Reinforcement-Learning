"""Recover a physically raised pickup using existing roller requests."""
from types import SimpleNamespace as NS
import numpy as np
import pytest
from test_team_slide import setup


def rig(monkeypatch, enabled=True):
    if enabled:
        monkeypatch.setenv("FRC_FOLD_RELIEF","1")
    else:
        monkeypatch.delenv("FRC_FOLD_RELIEF",raising=False)
    g,d,c,slot,q,p,a,step=setup()
    p[:7]=[.08,.04,0.,1.,.18,0.,0.]
    joints=np.array([0.,np.deg2rad(-41.)])
    c._mechanism_indices["intake_fold"]=1
    c.articulation=NS(get_joint_positions=lambda:joints)
    c.magazine=[51,150,287]
    return g,d,c,slot,p,a,joints,step


def test_brief_reverse_with_no_storage_drive_or_cargo_change(monkeypatch):
    g,d,c,slot,p,a,joints,step=rig(monkeypatch)
    ticks=[]
    for t in range(90):
        override,cmd=step(t)
        assert not override
        np.testing.assert_array_equal(cmd,a)
        if c.slide_relief:ticks.append(t)
    assert ticks==[15,16,27,28,39,40]
    assert c.magazine==[51,150,287]
    assert g.report()["fold_pulses"]==3
    assert len([e for e in d.events if e["kind"]=="fold_relief"])==3
    joints[1]=0.
    step(90)
    assert g.report()["fold_reopened"]==1


@pytest.mark.parametrize("case",["disabled","normal","feed","stop","return","trench","interrupted",
                                 "no_beam","shoot","stow","progress","deployed","slide","manual"])
def test_no_false_reversal(monkeypatch,case):
    g,d,c,slot,p,a,joints,step=rig(monkeypatch,case!="disabled")
    if case=="normal":joints[1]=np.deg2rad(-12)
    if case=="feed":c._feed=True
    if case=="stop":c.state_machine.emergency_stop=True
    if case=="return":d.phase="return"
    if case=="trench":p[0:2]=[3.2/8,-3.4/8]
    if case=="no_beam":c.intake_transit={}
    if case=="shoot":a[5]=1.
    if case=="stow":a[4]=-1.
    if case=="slide":joints[0]=-.07
    if case=="manual":c.intake_on=False
    for t in range(32):
        if case=="progress" and t%8==0:c.magazine.append(300+t)
        if case=="deployed" and t==14:joints[1]=0.
        step(t,case=="interrupted" and t%10==0)
        assert not c.slide_relief
    assert not any(e["kind"]=="fold_relief" for e in d.events)
    if case=="disabled":assert "fold_pulses" not in g.report()


def test_drop_command_cancels_the_second_tick(monkeypatch):
    g,d,c,slot,p,a,joints,step=rig(monkeypatch)
    for t in range(16):step(t)
    assert c.slide_relief
    slot.dumping=True
    step(16)
    assert not c.slide_relief
    slot.dumping=False
    step(17)
    assert not c.slide_relief
