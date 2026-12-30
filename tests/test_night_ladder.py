import json
from types import SimpleNamespace as NS
import numpy as np
import pytest
from frc_rebuilt.rl import circle_sweep as cs
from frc_rebuilt.rl import night_ladder as ladder


def pose():
    p=np.zeros(35)
    p[3]=1.
    return p


def test_choose_arc_signed_and_straight():
    p=pose()
    assert cs.choose_arc(p,[(1.5,0.,11.)],[]) is None
    assert cs.choose_arc(p,[],[]) is None
    for q in (-1.,1.):
        targets=[(1.,q*.55,10.),(1.12,q*1.1,9.)]
        result=cs.choose_arc(p,targets,[])
        assert result and result[0]*q>0
        assert cs.choose_arc(p,targets,[(1.,q*.65,0.,0.)]) is None
        assert cs.choose_arc(p,targets,[],-q) is None
        p[0]=.405
        assert cs.choose_arc(p,targets,[]) is None
        p[0]=0


def test_circle_records_next_pickup_and_yield(monkeypatch):
    p=pose()
    p[4]=.2
    obs=dict(proprio=[p],surround=[None])
    monkeypatch.setattr(cs,'visible_targets',lambda *args,**kw:[(NS(x=1.,y=.82,mass=12.,distance=1.3,turn=.7),6.)])
    d=NS(phase="collect", retry=0, shift=NS(blocked=False,target=False), clearance_start=None,
         escape_until=0, loads=[12],path=[],motion=[])
    c=NS(magazine=list(range(12)),_feed=False,chassis_pose=lambda:(None,(1.,0.,0.,0.)))
    s=NS(controller=c,dumping=False)
    a=np.array([[.44,0.,.1,1.,1.,-1.,-1.]])
    b=a[:,:3].copy()
    t=NS(xy=np.array([[0.,0.]]),velocity=np.array([[.8,0.]]),nearest=[10.],closest=[10.])
    x=cs.CircleSweep(1,1)
    x.apply([s],[d],obs,a,261,t,[False],b)
    assert x.report()['active_s']==.1 and a[0,2]>.1
    assert np.max(abs(a[0,:3]-b[0]))<.441
    assert a[0,3:].tolist()==[1.,1.,-1.,-1.]
    prev=a.copy()
    c.magazine.append(14)
    x.apply([s],[d],obs,a,262,t,[True],b)
    assert x.report()['pickup']==1 and np.array_equal(prev,a)


def saved(first,variant="baseline",**kw):
    row=dict(first=first,end=first+7,variant=variant,stage=2,speed=0,circle=0,home=False,
             rank=400,train=400,evaluation=400,typical=400,score=580,recovery=44,
             blocked=5,loaded=0,low=340)
    row.update(kw)
    return row


@pytest.mark.parametrize("lane,which",[("local159","arc_original"),("sprint","speed1"),
                      ("extra","arc1"),("plus","home_original")])
def test_independent_exploration(lane,which):
    assert ladder.decide([saved(171)],lane)["variant"]==which


def test_never_advance_speed_on_plateau_or_traffic():
    base=saved(171)
    second=saved(179,"speed1",speed=1)
    new=lambda:ladder.decide([base,second],"sprint")
    assert new()["speed"]==0
    second.update(train=422,evaluation=408,typical=402,score=601,rank=410)
    assert new()["speed"]==2 and new()["restore"] is None
    for key,val in [("blocked",12),("loaded",17),("recovery",56),("evaluation",300)]:
        copy=dict(second)
        copy[key]=val
        d=ladder.decide([base,copy],"sprint")
        assert d["restore"]==178 and not d["speed"]


def test_archive_and_restart(tmp_path,monkeypatch):
    d=tmp_path/"extra"
    d.mkdir()
    cfg=d/"night_plan.json"
    assert ladder.config_for(d,171) is None
    cfg.write_text(json.dumps(dict(first=171,version=1,lane=d.name)))
    monkeypatch.setattr(ladder,"summary",lambda *args:saved(163))
    assert ladder.config_for(d,170) is None
    plan=ladder.config_for(d,171)
    assert plan["variant"]=="arc1"
    assert ladder.config_for(d,171)==plan
    (d/"0171_result.json").write_text(json.dumps(dict(night_trial=plan)))
    assert ladder.config_for(d,172)==plan
    (d/"0171_result.json").write_text("{}")
    with pytest.raises(ValueError):
        ladder.config_for(d,172)


def test_failed_refine_reuses_productive_preceding_block():
    champion=saved(211,train=437,evaluation=455,score=629,rank=430)
    earlier=saved(235,"consolidate",train=433,evaluation=444,score=620,rank=427,
                  eval_total=630,eval_floor=436,low=370,loaded=3.6)
    recent=saved(243,"refine",train=385,evaluation=406,score=578,blocked=13)
    plan=ladder.decide([champion,earlier,recent],"extra")
    assert plan["restore"]==242 and plan["lr"]==.00015 and plan["reference"]==218
    for bad in [dict(eval_floor=325),dict(loaded=18),dict(eval_total=585),dict(blocked=16)]:
        assert ladder.decide([champion,dict(earlier,**bad),recent],"extra")["restore"]==218
    assert ladder.decide([champion,earlier,recent],"sprint")["restore"]==218


def test_repeat_regression_changes_only_learning_rate_for_one_block():
    hist=[saved(171),saved(179,"speed1",speed=1,evaluation=350),
          saved(187,"recover",evaluation=351),saved(195,"arc1",circle=1,train=368)]
    plan=ladder.decide(hist,"sprint")
    assert plan["variant"]=="refine" and plan["lr"]==.00015
    assert plan["restore"]==178 and plan["reference"]==178
    assert (plan["stage"],plan["speed"],plan["circle"],plan["home"])==(2,0,0,False)
    failed=ladder.decide(hist+[saved(203,"refine",train=370)],"sprint")
    assert failed["variant"]=="recover" and failed["lr"]==.0003
    assert failed["restore"]==178
    won=ladder.decide(hist+[saved(203,"refine",train=410,score=590)],"sprint")
    assert won["variant"]=="refine_hold" and won["lr"]==.00015
    assert won["restore"] is None and won["reference"]==210


def test_early_refine_needs_repeat_losses_and_a_reset():
    hist=[saved(171),saved(179,"speed1",train=370),saved(187,"recover")]
    assert ladder.decide(hist+[saved(195,"arc1",train=395)],"sprint")["variant"]=="home"
    hist[2]["evaluation"]=330
    assert ladder.decide(hist+[saved(195,"arc1",train=400)],"sprint")["variant"]=="home"
    p=ladder.decide(hist+[saved(195,"arc1",train=416,circle=1)],"sprint")
    assert p["variant"]=="arc2" and p["restore"] is None


def test_probe_a_strong_evaluation_once_without_promoting_it():
    hist=[saved(163),saved(171,"arc1"),saved(179,"speed1"),saved(187,"home",train=360),
          saved(195,"recover",train=388,evaluation=512,eval_floor=490,eval_traffic=2,eval_recovery=28),
          saved(203,"original",stage=0,train=374)]
    plan=ladder.decide(hist,"extra")
    assert plan["variant"]=="eval_probe" and plan["lr"]==.00015
    assert plan["restore"]==202 and plan["reference"]==170
    assert (plan["stage"],plan["speed"],plan["circle"],plan["home"])==(2,0,0,False)
    assert ladder.decide(hist[:-1]+[saved(203,"original")],"extra")["variant"]=="eval_probe"
    assert ladder.decide(hist[:-1]+[saved(203,"original",train=415)],"extra")["restore"] is None
    for key, value in [("train",370),("eval_floor",412),("eval_traffic",10),
                       ("eval_recovery",48),("loaded",16),("evaluation",459)]:
        bad=hist[:-2]+[dict(hist[-2],**{key:value}),hist[-1]]
        assert ladder.decide(bad,"extra")["variant"]!="eval_probe"
    assert ladder.decide(hist,"sprint")["variant"]!="eval_probe"
    for score in [356,400,414]:
        trial=hist+[saved(211,"eval_probe",train=score)]
        next_plan=ladder.decide(trial,"extra")
        if score<=400:
            assert next_plan["restore"]==170 and next_plan["variant"]=="recover"
        else:
            assert next_plan["restore"] is None and next_plan["reference"]==218
            assert next_plan["lr"]==.00015
        later=[dict(hist[-2],first=219,end=226),dict(hist[-1],first=227,end=234)]
        assert ladder.decide(trial+later,"extra")["variant"]!="eval_probe"


def test_edge_recovery_only_after_failed_plus_recovery():
    hist=[saved(163,stage=0), saved(171,"home_original",stage=0),
          saved(179,"recover",stage=0),saved(187,"base"),
          saved(195,"refine",train=378,stage=0),saved(203,"recover",train=310,stage=0)]
    plan=ladder.decide(hist,"plus")
    assert plan["variant"]=="hub_edge" and plan["reference"]==plan["restore"]==170
    assert (plan["stage"],plan["speed"],plan["circle"],plan["home"])==(0,0,0,False)
    assert ladder.decide(hist,"extra")["variant"]!="hub_edge"
    assert ladder.decide(hist[:-1]+[saved(203,"recover")],"plus")["variant"]!="hub_edge"
    assert ladder.decide(hist+[saved(211,"hub_edge"),saved(219,"recover",train=340)],"plus")["variant"]!="hub_edge"


def test_loaded_return_probe_uses_one_rollback_without_displacing_a_win():
    hist=[saved(171,stage=0),saved(219,"speed1",speed=1,evaluation=340)]
    assert ladder.decide(hist,"local159")["variant"]!="return_reset"
    failed=hist+[saved(227,"recover",train=370,stage=0)]
    probe=ladder.decide(failed,"local159")
    assert probe["variant"]=="return_reset" and probe["restore"]==178
    assert (probe["stage"],probe["speed"],probe["circle"],probe["home"])==(0,0,0,False)
    assert ladder.decide(failed,"extra")["variant"]!="return_reset"
    won=ladder.decide(hist+[saved(227,"recover",train=415,stage=0)],"local159")
    assert won["variant"]!="return_reset" and won["restore"] is None
    trial=failed+[saved(235,"return_reset",train=372,stage=0)]
    assert ladder.decide(trial,"local159")["variant"]!="return_reset"


def test_oncoming_option_only_after_an_unsuccessful_plus_edge_trial():
    base=saved(163,stage=0)
    block=saved(211,"hub_edge",stage=0)
    for gain in [-40,0,20]:
        hist=[base,dict(block,train=400+gain)]
        plan=ladder.decide(hist,"plus")
        assert (plan["variant"]=="oncoming")== (gain<=0)
        assert plan["restore"]==(170 if gain==-40 else None)
        if gain<=0:
            assert (plan["stage"],plan["speed"],plan["circle"],plan["home"])==(0,0,0,False)
        assert ladder.decide(hist,"sprint")["variant"]!="oncoming"
        assert ladder.decide(hist+[saved(219,"oncoming")],"plus")["variant"]!="oncoming"


def test_moderate_trench_trial_follows_a_failed_sprint_recovery_once():
    hist=[saved(171),saved(211,"refine",train=370),saved(219,"recover",train=360)]
    plan=ladder.decide(hist,"sprint")
    assert plan["variant"]=="lip16" and plan["restore"]==plan["reference"]==178
    assert (plan["stage"],plan["speed"],plan["circle"],plan["home"],plan["lr"])==(2,0,0,False,.0003)
    assert ladder.decide(hist,"extra")["variant"]!="lip16"
    assert ladder.decide(hist[:-1]+[saved(219,"recover",train=410)],"sprint")["variant"]!="lip16"
    assert ladder.decide(hist+[saved(227,"lip16",train=372),saved(235,"recover",train=370)],"sprint")["variant"]!="lip16"


def test_plus_exploration_probe_changes_no_driving_or_optimizer_settings():
    first=saved(163,stage=0)
    failed=saved(219,"oncoming",stage=0,train=370)
    chosen=ladder.decide([first,failed],"plus")
    assert chosen["variant"]=="leave_probe" and chosen["restore"]==170
    assert (chosen["stage"],chosen["speed"],chosen["circle"],chosen["home"],chosen["lr"])==(0,0,0,False,.0003)
    assert ladder.decide([first,failed],"extra")["variant"]!="leave_probe"
    assert ladder.decide([first,dict(failed,train=420)],"plus")["variant"]!="leave_probe"
    assert ladder.decide([first,failed,saved(227,"leave_probe",train=340)],"plus")["variant"]!="leave_probe"


def test_camera_wall_trial_leaves_winning_recovery_and_other_learners_alone():
    hist=[saved(171,stage=0),saved(235,"return_reset",stage=0,train=360)]
    plan=ladder.decide(hist,"local159")
    assert plan["variant"]=="wall_sweep" and plan["restore"]==178 and plan["stage"]==0
    assert not (plan["speed"] or plan["circle"] or plan["home"])
    assert ladder.decide(hist,"plus")["variant"]!="wall_sweep"
    assert ladder.decide([hist[0],dict(hist[1],train=420)],"local159")["variant"]!="wall_sweep"
    assert ladder.decide(hist+[saved(243,"wall_sweep",stage=0)],"local159")["variant"]!="wall_sweep"
