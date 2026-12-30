import numpy as np
from scripts.rl.optimize_auto import proposals


def test_preload_uses_live_first_cycle_only_before_clock_and_keeps_ids():
    from types import SimpleNamespace as NS
    from frc_rebuilt.rl.cycle_v2 import CyclePhase, CycleV2State
    from frc_rebuilt.rl import preload_opening as routine
    import pytest
    c=NS(magazine=list(range(424,432)),shots_fired=0,
         chassis_pose=lambda:([0.,-5.70,0.],(1,0,0,0)))
    cycle=CycleV2State()
    cycle.reset(c.magazine,phase=CyclePhase.LEAVE)
    s=NS(controller=c,cycle_v2=cycle,clock_s=0.,index=2)
    routine.start_center(s)
    assert cycle.phase is CyclePhase.FIRST_CYCLE
    assert cycle.prev_magazine==set(c.magazine) and not cycle.qualified_ids
    assert cycle.last_score==0 and c.magazine==list(range(424,432))
    s.clock_s=.1
    with pytest.raises(ValueError):
        routine.start_center(s)


def test_preload_releases_immediately_then_collects_without_double_exit():
    from frc_rebuilt.rl import preload_opening as routine
    d=routine.build(proposals([],0)[0])[2]
    p=np.zeros(22)
    p[0],p[1],p[2],p[3],p[8],p[10]=1.12/8,-5.7/8,-.88,.47,1.,1.
    assert d.command(12,p)[5]>0 and d.preloading
    p[8]=0.
    a=d.command(18,p)
    assert d.preload_release==18 and not d.preloading and not d.again
    assert d.phase=="exit" and a[5]<0 and np.linalg.norm(a[:3])>.14
    p[8]=7.
    p[0],p[1],p[2],p[3]=1.12/8,-5.7/8,-.88,.47
    d.phase="shoot"
    assert d.command(140,p)[5]>0
    p[8]=0.
    assert d.command(181,p)[5]<0 and d.again and d.exit_tick==181


def test_preload_cannot_cancel_full_center_trip():
    from frc_rebuilt.rl import preload_opening as routine
    p=np.zeros(22)
    p[1],p[2],p[8],p[10]=-5.70/8,1.,1.,1.
    d=routine.build(proposals([],0)[0])[2]
    for tick in range(30):
        a=d.command(tick,p)
    assert not d.preloading and a[5]<0 and not d.again
    assert all(not wing.preloading for wing in routine.build(proposals([],0)[0])[:2])


def test_preview_models_both_preload_and_full_volley():
    from frc_rebuilt.rl import preload_opening as routine
    from frc_rebuilt.rl.auto_plan import inspect_plan
    plan=inspect_plan(proposals([],0)[0],routine=routine)
    assert plan["passed"]
    assert any(q[2]=="shoot" for q in plan["phases"][:25])
    assert any(q[2]=="collect" for q in plan["phases"][30:100])
    assert any(q[2]=="shoot" for q in plan["phases"][106:190])


def test_center_turns_toward_shooting_bay_despite_reset_noise():
    from frc_rebuilt.rl import preload_opening as routine
    for x in [-1e-6,0.,1e-6]:
        for heading in [-1e-6,0.,1e-6]:
            p=np.zeros(22)
            p[0],p[1],p[2],p[3],p[8],p[10]=x,-5.70/8,1.,heading,1.,1.
            d=routine.build(proposals([],0)[0])[2]
            a=d.command(0,p)
            assert a[0]>0 and a[2]<0 and a[5]<0


def test_interrupted_preloads_release_at_horn_with_no_change_to_other_modes():
    from scripts.rl import train_team as training
    assert training.preload_handoff_time(None)==0.
    assert training.preload_handoff_time({"version":1})==0.
    assert training.preload_handoff_time({"version":2,"params":{}})==0.
    assert training.preload_handoff_time({"version":2,"params":{"center_preload":True}})==20.


def test_large_load_can_resume_after_stall_within_the_auto_deadline():
    from frc_rebuilt.rl import preload_opening as routine
    d=routine.build(proposals([],0)[0])[0]
    d.phase="shoot"
    p=np.zeros(22)
    p[0],p[1],p[2],p[8],p[10]=2.9/8,-5.70/8,1.,60/8,1.
    assert d.command(100,p)[5]>0
    d.shots=22
    p[8]=38/8
    assert d.command(120,p)[5]>0
    assert d.command(135,p)[5]>0 and not d.again
    assert d.command(160,p)[5]<0 and d.again
