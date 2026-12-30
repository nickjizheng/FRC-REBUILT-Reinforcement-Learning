from types import SimpleNamespace as NS

import numpy as np
import pytest
from scripts.rl.overnight import (Points, Tape, Driver, Plan, report, aggregate,
                                  launch_allowed, checks, advance)
from frc_rebuilt.rl.cycle_v2 import CyclePhase


def test_physx_dispatcher_recovery_requires_explicit_run_local_opt_in(tmp_path):
    from scripts.rl.overnight import simulation_args
    from frc_rebuilt.rl.camera import CAMERA_KIT_ARGS
    assert simulation_args(tmp_path) == list(CAMERA_KIT_ARGS)
    (tmp_path / "USE_PHYSX_DISPATCHER").write_text("stalled in fetch_results")
    assert simulation_args(tmp_path) == [*CAMERA_KIT_ARGS, "--/physics/physxDispatcher=true"]
    other = tmp_path / "other"
    other.mkdir()
    assert simulation_args(other) == list(CAMERA_KIT_ARGS)


def test_rejected_step_identifies_failed_fields_and_pre_reset_reason():
    from scripts.rl.overnight import rejected_step

    info = {"unhealthy": [1], "episode_stats": {
        0: {"terminal_reason": "horizon", "terminal_phase": "collect"},
        1: {"terminal_reason": "unhealthy", "terminal_phase": "shoot"}}}
    msg = rejected_step(37251, 986, np.array([np.nan, 0.]), np.array([True, True]), info)
    assert "seed=37251 tick=986" in msg
    assert "unhealthy=[1]" in msg and "nonfinite_rewards=[0]" in msg
    assert "0: ('collect', 'horizon')" in msg and "1: ('shoot', 'unhealthy')" in msg


def test_rejected_step_does_not_require_episode_stats():
    from scripts.rl.overnight import rejected_step

    msg = rejected_step(1, 20, np.array([0., np.inf]), np.array([False, False]),
                        {"unhealthy": []})
    assert "unhealthy=[]" in msg and "nonfinite_rewards=[1]" in msg and "resets={}" in msg


def test_worker_diagnostics_report_before_kit_fast_shutdown(monkeypatch, tmp_path):
    import faulthandler
    from scripts.rl.overnight import worker_diagnostics

    actions = []
    def arm(timeout, *, repeat, file):
        assert 30 < timeout < 360 and repeat and not file.closed
        from scripts.rl.overnight_watch import PHYSICS_IDLE_S, RENDER_IDLE_S, POLL
        assert 2*timeout + 2*POLL <= PHYSICS_IDLE_S
        assert 3*timeout + 2*POLL <= RENDER_IDLE_S
        actions.append("arm")
    monkeypatch.setattr(faulthandler, "dump_traceback_later", arm)
    monkeypatch.setattr(faulthandler, "cancel_dump_traceback_later",
                        lambda: actions.append("cancel"))
    with (tmp_path / "worker.err").open("w+") as stream:
        with pytest.raises(RuntimeError, match="missing view"):
            with worker_diagnostics(stream) as progress:
                progress()
                raise RuntimeError("missing view")
        assert "RuntimeError: missing view" in (tmp_path / "worker.err").read_text()
    assert actions == ["arm", "arm", "cancel"]


def test_worker_diagnostics_cancel_on_clean_stop(monkeypatch, tmp_path):
    import faulthandler
    from scripts.rl.overnight import worker_diagnostics

    actions = []
    monkeypatch.setattr(faulthandler, "dump_traceback_later",
                        lambda *a, **kwargs: actions.append("arm"))
    monkeypatch.setattr(faulthandler, "cancel_dump_traceback_later",
                        lambda: actions.append("cancel"))
    with (tmp_path / "worker.err").open("w+") as stream:
        with worker_diagnostics(stream):
            pass
    assert actions == ["arm", "cancel"]
    assert not (tmp_path / "worker.err").read_text()

def test_real_scoring_dominates_shaping_and_no_drop_farming():
    p = Points(range(8))
    assert p.observe(set(range(9)), 0, 0, 'collect') == pytest.approx(.19)
    assert p.observe(set(range(8)), 0, 0, 'collect') == pytest.approx(-.51)
    assert p.observe(set(range(9)), 0, 0, 'collect') == pytest.approx(-.01)
    assert p.observe(set(range(6)), 3, 0, 'shoot') == pytest.approx(-1.51)
    assert p.observe(set(range(6)), 3, 2, 'shoot') == pytest.approx(20.99)
    assert p.observe(set(range(6)), 3, 2, 'shoot') == pytest.approx(-.01)
    assert p.components['goals']==20 and p.components['miss']==-.5
    with pytest.raises(ValueError):
        p.observe(set(),3,4,'shoot')


def test_all_drives_receive_late_scores_with_real_elapsed_time():
    t = Tape()
    t.add(3, 'collect')
    t.credit(4, .2)
    t.add(6, 'leave')
    t.add(6, 'drive')
    t.add(25,'fire')
    t.credit(50, 10.)
    rows = t.close(55)
    assert [r[2] for r in rows]==[3,0,19,30]
    assert rows[-1][1] == pytest.approx(10 * .9985**25)
    assert rows[0][1] == pytest.approx(.2 * .9985)


def test_official_training_does_not_silently_pay_on_eligibility_failure():
    from frc_rebuilt.isaac_scene import HubRouter
    router=HubRouter.__new__(HubRouter)
    router.sandbox=False
    router.strict_eligibility=True
    router.active={"blue":True}
    router.match_first_inactive="red"
    def broken(*_):
        raise ValueError("missing timing")
    router._fuel_score_is_eligible=broken
    with pytest.raises(ValueError, match="missing timing"):
        router._score_eligible("blue",45.)


def test_fire_requires_ready_pose_and_window():
    c=NS(magazine={2},solve_auto_aim=lambda alliance:dict(valid=True))
    slot=NS(clock_s=22.,controller=c,cycle_v2=NS(phase=CyclePhase.SCORE),
            stage_d_first_inactive=None,dumping=False)
    assert launch_allowed(slot)
    slot.clock_s, slot.stage_d_first_inactive=31.7,'blue'
    assert not launch_allowed(slot)
    slot.clock_s=14.
    slot.dumping=True
    assert not launch_allowed(slot)
    slot.dumping=False
    slot.cycle_v2.phase=CyclePhase.RETURN
    assert not launch_allowed(slot)


def test_no_stall_needed_for_collection_action_and_score_credit():
    s=np.zeros(30,np.float32)
    s[2]=1.
    s[8]=1.
    phase=NS(phase=CyclePhase.COLLECT,qualified_ids=set(),latched=True)
    c=NS(magazine=list(range(8)), shots_fired=0)
    slot=NS(controller=c,cycle_v2=phase,clock_s=0.,dumping=False,stage_d_first_inactive=None,
            custody=NS(fresh_score=0,recycled_score=0,ever_scored=set()),
            router=NS(scored={'blue':0}))
    def actor(x,kind):
        assert x.shape==(32,) and np.isfinite(x).all()
        return (np.zeros(3) if kind=='collect' else 1),kind
    d=Driver(slot,actor,0,'random',False,1)
    base=np.array([.1,.4,.0,1,1,-1,-1],np.float32)
    image=np.zeros((5,160,160),np.float32)
    np.testing.assert_allclose(d.act(slot,s,image,0,base),base)
    d.phase='shoot'
    phase.phase=CyclePhase.SCORE
    c.solve_auto_aim=lambda alliance:dict(valid=True)
    assert d.act(slot,s,image,1,base)[5]==1
    c.magazine.pop()
    c.shots_fired=1
    slot.dumping=True
    d.act(slot,s,image,2,base)
    slot.custody.fresh_score=1
    slot.custody.ever_scored.add(7)
    slot.router.scored['blue']=1
    d.act(slot,s,image,3,base)
    d.finish(slot,3,'test')
    assert d.result['verified']==1 and d.result['new_scores']==0
    assert [x[0] for x in d.rows]==['collect','fire']
    assert d.rows[-1][1]>9 and d.result['components']['goals']==10


def test_summary_includes_failures_and_compares_seeds():
    a=dict(handoffs=1,returns=1,verified=50,shots=54,new_scores=42,cycles=1)
    b=dict(handoffs=0,returns=0,verified=0,shots=0,new_scores=0,cycles=0)
    r=report([a,b])
    assert r['mean_verified']==25 and r['trials']==2 and r['returns']==1
    assert aggregate([r,r])['mean_verified']==25
    for stage in range(4):
        assert len(set(checks(stage)))>=2


def test_curriculum_can_advance_on_controlled_evaluation():
    plan=Plan()
    result=report([dict(handoffs=1,returns=1,verified=47,shots=48,new_scores=40,cycles=1)]*6)
    advance(plan,result,0)
    assert plan.stage==1
    assert Plan(**vars(plan))==plan


def test_worker_resume_matches_uninterrupted_cpu(tmp_path, monkeypatch):
    import torch
    import json
    from scripts.rl import train_recovery, overnight
    torch.set_num_threads(2)
    monkeypatch.setattr(train_recovery,"load_drivers",
                        lambda args:(NS(to=lambda _:None),None,{"seed_driver":5}))
    env=NS(slots=[1,2],fuel_per_env=504,cameras=[None]*8)
    state={"crash":False}
    def play(env, collector,navigator,actor,seed,assisted,stage,out,progress=None):
        if state["crash"] and seed==101:
            raise RuntimeError("simulated failure")
        middle=[]
        for i in range(2):
            x=np.full(32,i+.1,dtype=np.float32)
            _,a=actor(x,"collect")
            _,b=actor(x,"fire")
            rows=[(a,.1,3),(b,100.*i,5)]
            e=dict(handoffs=1,returns=1,cycles=i,verified=i*10,shots=i*10,new_scores=i*9)
            middle.append(NS(path=[],motion=[],result=e,rows=rows))
        return middle,report([a.result for a in middle])
    monkeypatch.setattr(overnight,"batch",play)
    def run(name):
        out=tmp_path/name
        out.mkdir(exist_ok=True)
        args=NS(out=out,blocks=1,train_batches=2,num_envs=2,seed=100)
        overnight.worker(args,env)
        assert (out/"COMPLETE").exists()
        metrics=[json.loads(x) for x in (out/"metrics.jsonl").read_text().splitlines()]
        assert [m["kind"] for m in metrics]==["train","train","control","candidate","control","candidate"]
        assert metrics[-1]["updates"]==2 and metrics[-1]["total_samples"]==8
        return torch.load(out/"latest.pt",weights_only=True)
    ref=run("reference")
    state["crash"]=True
    with pytest.raises(RuntimeError,match="simulated failure"):
        run("retry")
    state["crash"]=False
    recovered=run("retry")
    assert ref["history"]==recovered["history"]
    for key,v in ref["policy"].items():
        torch.testing.assert_close(v,recovered["policy"][key],rtol=0,atol=0)
    # A confirmed repeated native stall only replaces its own training scene.
    stalled = tmp_path / "stalled"
    stalled.mkdir()
    for i in (1, 2):
        (stalled / f"stalled_0001_train_100_{i:03d}.json").write_text("{}")
    retried = run("stalled")
    assert retried["history"][0]["seed"] == 100 + (1 << 24)
    assert retried["history"][0]["replaced_stalled_seed"] == 100
    assert retried["history"][1:] == ref["history"][1:]
    assert retried["plan"] == ref["plan"]


@pytest.mark.parametrize("trips,expected", [(1,"unloaded"),(2,"exit")])
def test_unresolved_airborne_id_does_not_park_empty_robot(trips,expected):
    c=NS(magazine=[],shots_fired=2)
    cycle=NS(phase=CyclePhase.LEAVE)
    duty=NS(fresh_score=1,recycled_score=0,ever_scored={7},launches=NS(airborne={9}))
    slot=NS(controller=c,cycle_v2=cycle,clock_s=17.,dumping=False,stage_d_first_inactive=None,
            custody=duty,router=NS(scored={"blue":1}))
    d=Driver(slot,None,0,"official",False,trips)
    d.phase="shoot"
    d.handoffs=1
    d.trip=NS(lane=1.52)
    s=np.zeros(30,np.float32)
    for t in range(1,31):
        d.act(slot,s,None,t,None)
        if d.result or d.phase=="exit":
            break
    assert 20<=t<=25
    assert d.cycles==1
    assert (d.result["reason"] if d.result else d.phase)==expected
    assert d.points.goals==1 and d.points.components["miss"]==-.5
    assert duty.launches.airborne=={9}
