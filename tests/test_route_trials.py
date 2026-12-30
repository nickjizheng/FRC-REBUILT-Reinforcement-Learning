import math
from types import SimpleNamespace as NS

import numpy as np
import pytest

from scripts.rl import route_trials as rt


def test_smooth_target_preserves_recording_and_mechanism_commands():
    rows=[[t,"collect",1.1,.2,40,0,0,0.,.7,.2,1.,1.,-1.,-1.] for t in range(1600)]
    original=[r[:] for r in rows]
    moved=[rt.waypoint(r,1) for r in rows]
    diff=np.asarray([r[2:4] for r in moved])-[1.1,.2]
    assert .2 < np.max(np.linalg.norm(diff,axis=1)) < .3
    assert np.max(np.linalg.norm(np.diff(diff,axis=0),axis=1)) < .07
    assert original==rows
    assert all(a[4:]==b[4:] for a,b in zip(original,moved))
    for r in rows:
        assert rt.waypoint(r,0)==r
        r[1]="return"
        assert rt.waypoint(r,1)==r


def test_press_only_after_legal_gate_and_never_credits_pending_balls(monkeypatch):
    monkeypatch.setattr(rt.overnight,"launch_allowed",lambda slot:slot.legal)
    slot=NS(legal=True)
    v=rt.Volley(282)
    cmd=np.array([0.,0.,0.,1.,1.,-1.,-1.])
    v.button(slot,cmd,264,276)
    assert v.first is None and cmd[5]<0
    cmd[5]=1.
    v.button(slot,cmd,264,276)
    assert cmd[5]>0 and v.first==(264,276)
    slot.legal=False
    v.button(slot,cmd,264,282)
    assert cmd[5]<0
    slot.legal=True
    v.button(slot,cmd,265,293)
    assert cmd[5]>0
    v.button(slot,cmd,266,294)
    assert cmd[5]<0 and v.first==(264,276)
    assert vars(slot)==dict(legal=True)


def test_start_turn_only_after_ramp():
    p=np.array([-1.5/8,-3.9/8,1.,0.,0.,0.,0.])
    cmd=np.zeros(7)
    rt.preaim(cmd,1546,p,-2.25)
    assert not cmd.any()
    p[1]=-4.5/8
    rt.preaim(cmd,1546,p,-2.25)
    assert cmd[2]==pytest.approx(1.) and not cmd[3:].any()
    p[2:4]=math.sin(-2.24),math.cos(-2.24)
    rt.preaim(cmd,1556,p,-2.25)
    assert not cmd.any()


def test_coast_leaves_real_exit_in_control(monkeypatch):
    monkeypatch.setattr(rt.overnight,"launch_allowed",lambda slot:True)
    v=rt.Volley(282,coast=1)
    slot=NS(clock_s=156.)
    cmd=np.array([0.,0.,0.,1.,1.,1.,-1.])
    v.button(slot,cmd,269,279)
    assert cmd[5]>0
    slot.clock_s=157.9
    v.button(slot,cmd,269,291)
    assert cmd[5]<0
    slot.clock_s=158.
    v.button(slot,cmd,269,291)
    assert cmd[5]<0
    slot.clock_s=158.1
    v.button(slot,cmd,269,291)
    assert cmd[5]>0
    v.button(slot,cmd,269,292)
    assert cmd[5]<0


def test_wall_clearance_leaves_original_return_unchanged():
    row=[1151,"collect",2.62,-.54,1,2,3,0.,.7,.2,1.,1.,-1.,-1.]
    assert rt.waypoint(row,2.2,.18)[2:4]==pytest.approx([2.84,-.88])
    row[:2]=[1291,"return"]
    assert rt.waypoint(row,2.2,.18)==row
