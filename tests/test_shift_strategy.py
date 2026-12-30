"""Physics-independent invariants for the learned shift options."""
from copy import deepcopy
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from frc_rebuilt.rl import score_ppo as ppo, stage_d
from frc_rebuilt.rl.cycle_pace import COLLECTION
from frc_rebuilt.rl.cycle_v2 import CyclePhase
from frc_rebuilt.rl.shift_timing import Timing, window, CHANNELS, STRATEGY
from scripts.rl import pile_trial, unified_trial
from scripts.rl.overnight import Driver, PARK, Points
from scripts.rl.shift_play import ShiftStats


def test_announcement_and_arrival_forecast():
    clock = Timing()
    def read(tick, first):
        return dict(zip(CHANNELS, clock.observe(tick, first, 1., 21, 3, False)))
    assert read(229, "blue") == read(229, "red") == read(229, None)
    assert read(230, "blue")["announced"]
    assert read(345, "blue")["arrival_wait"] > .5
    assert read(345, "red")["arrival_wait"] == 0
    assert read(540, "blue")["arrival_open"] == 1
    assert read(1580, "red")["too_late"] == 1
    for parity in ("red", "blue"):
        for t in range(230,1601):
            wait, duration = window(t, parity)
            assert (not wait and duration > 0) == stage_d.blue_score_window_open(t/10, parity)
            if wait:
                assert stage_d.blue_score_window_open(round(t/10 + wait, 1), parity)
    before = clock.estimate(1.)
    clock.completed(1., 94.)
    assert before < clock.estimate(1.) < before + 2.


def _optimizer(net):
    core = [p for k,p in net.named_parameters() if k.startswith(
        ("actor.", "critic.", "encoder.", "log_std."))]
    return torch.optim.Adam([dict(params=core), *ppo.option_groups(net)], lr=.0009)


def test_ppo_strategic_only_round_trip_and_exact_rollback():
    torch.manual_seed(97)
    net = ppo.CollectionScorePolicy(piles=True)
    net.enable_fullness(72)
    opt = _optimizer(net)
    original = deepcopy(dict(policy=net.state_dict(), optimizer=opt.state_dict()))
    x = np.zeros(96, dtype=np.float32)
    x[8] = .8
    x[3] = 1.
    parent = ppo.decide(net,x,"leave",False)[1]
    rng = torch.get_rng_state()
    net.enable_strategy()
    assert torch.equal(torch.get_rng_state(),rng)
    opt.add_param_group(ppo.option_groups(net)[-1])
    clock = Timing()
    def vector(t):
        return np.r_[x, clock.observe(t,"blue",1.,50,0,False)]
    assert torch.equal(parent.logp, ppo.decide(net,vector(337),"leave",False)[1].logp)
    assert ppo.decide(net,vector(337),"ferry",False)[0] == 1
    assert ppo.decide(net,vector(536),"ferry",False)[0] == 0
    rows = [(ppo.decide(net,vector(t),kind,True)[1],float(t % 9)*10,5)
            for t in range(338,428,5) for kind in STRATEGY]
    stats = ppo.update(net,opt,[rows],epochs=1,recovery_credit="trip_v1")
    assert stats["ratio"] == pytest.approx(1.)
    assert all(stats["actor_delta"][k] > 0 for k in STRATEGY)
    for k,p in original["policy"].items():
        assert torch.equal(net.state_dict()[k],p)
    saved = dict(policy=net.state_dict(),optimizer=opt.state_dict())
    restored, opt = unified_trial.restore(saved,restore_rng=False)
    for kind in STRATEGY:
        assert torch.equal(ppo.decide(restored,vector(360),kind,False)[1].logp,
                           ppo.decide(net,vector(360),kind,False)[1].logp)
    restored,opt = pile_trial.restore(restored,opt,original)
    assert restored.strategy is None and "home" not in restored.kinds
    assert all(p.requires_grad for p in restored.parameters())
    assert opt.state_dict()["param_groups"] == original["optimizer"]["param_groups"]


def scenario():
    def actor(x,kind):
        return (1 if kind in ("leave","ferry","home","fire") else
                np.zeros(3) if kind == "collect" else 0),kind
    actor.strategy = actor.piles = True
    s = np.zeros(16,np.float32)
    s[3] = 1.
    s[8] = 2/8
    image = np.zeros((5,160,160),np.float32)
    cycle = NS(phase=CyclePhase.COLLECT,qualified_ids={2,3})
    cycle._set_phase = lambda phase: setattr(cycle,"phase",phase)
    slot = NS(controller=NS(magazine=[2,3],shots_fired=0),clock_s=34.,
              router=NS(scored={"blue":0}),stage_d_first_inactive="blue",
              dumping=False,cycle_v2=cycle,match_ferry_fired_this_step=set(),
              custody=NS(fresh_score=0,recycled_score=0,ever_scored=set()))
    d = Driver(slot,actor,0,"official",False,99,pace=COLLECTION)
    d.enter("collect",340)
    return slot,d,s,image


def test_blackout_pass_resumes_collection_and_active_gate_returns():
    slot,d,s,image = scenario()
    action = d.act(slot,s,image,340,PARK)
    assert action[6] == 1 and action[5] == -1 and d.phase=="ferry" and not d.handoffs
    assert d.tape.rows == [("leave",0.,0)]
    slot.controller.magazine=[]
    slot.controller.shots_fired=2
    slot.match_ferry_fired_this_step={2,3}
    s[8]=0
    d.act(slot,s,image,341,PARK)
    assert d.phase=="collect" and not d.points.shots and not d.points.components["miss"]
    assert d.tape.last=="ferry"
    slot.match_ferry_fired_this_step=set()
    d.path.append([341, "collect", 0., 0.])
    slot.controller.magazine=[4]
    slot.cycle_v2.qualified_ids.add(4)
    slot.clock_s=55.
    s[8]=1/8
    d.return_command=lambda *a,**kw:PARK.copy()
    cmd=d.act(slot,s,image,550,PARK)
    assert cmd[6]<0 and d.phase=="return" and d.handoffs==1


def test_pass_timeout_and_end_of_inactive_hub_release_feeder():
    for tick in (364,550):
        slot,d,s,image = scenario()
        d.act(slot,s,image,340,PARK)
        slot.clock_s=tick/10
        d.return_command=lambda *a,**kw:PARK.copy()
        assert d.act(slot,s,image,tick,PARK)[6] < 0
        assert d.phase=="return"


def test_resupply_only_after_empty_and_uses_ordinary_fire_gate(monkeypatch):
    from frc_rebuilt.rl import home_fuel
    slot,d,s,image = scenario()
    d.enter("shoot",546)
    slot.controller.magazine=[]
    slot.clock_s=56.
    slot.cycle_v2.phase=CyclePhase.LEAVE
    d.empty=d.empty_ticks=5
    s[8]=0
    s[1]=-5.5/8
    target=home_fuel.HomeTarget(1.5,-5.5,5.,1.5,0.)
    monkeypatch.setattr(home_fuel,"home_target",lambda *_:target)
    d.act(slot,s,image,560,PARK)
    assert d.phase=="home"
    cmd=d.act(slot,s,image,561,PARK)
    assert cmd[3]==1 and max(cmd[5:])<0 and cmd[0]>0
    slot.controller.magazine=[56]
    s[8]=1/8
    s[0]=1.4/8
    monkeypatch.setattr(home_fuel,"home_target",lambda *_:None)
    d.act(slot,s,image,566,PARK)
    assert d.phase=="shoot" and d.returns==0 and not d.points.components["home"]
    assert slot.cycle_v2.phase is CyclePhase.SCORE
    slot.controller.solve_auto_aim=lambda side: dict(valid=True)
    assert d.act(slot,s,image,567,PARK)[5]==1
    slot.clock_s=85.
    assert d.act(slot,s,image,850,PARK)[5]<0


def test_id_ledger_counts_only_delivered_recovered_and_verified():
    slot,_,_,_ = scenario()
    stats=ShiftStats()
    stats.observe(slot,"collect",0)
    slot.match_ferry_fired_this_step={2,3}
    slot.controller.magazine=[]
    stats.observe(slot,"ferry",341)
    slot.match_ferry_fired_this_step=set()
    slot.match_ferry_landed_this_step={2}
    stats.observe(slot,"collect",350)
    slot.match_ferry_landed_this_step=set()
    slot.controller.magazine=[2,3,4]
    stats.observe(slot,"home",570)
    slot.controller.magazine=[]
    slot.match_scored_this_step=[2,4]
    stats.observe(slot,"shoot",590)
    assert stats.fired==2 and stats.converted=={2} and stats.home_scores=={2,4}
    p=Points([2,3])
    assert p.observe([],2,0,"ferry",passes=2)==pytest.approx(-.01)
    assert p.observe([],3,1,"shoot",passes=2)==pytest.approx(9.99)
    with pytest.raises(ValueError):
        p.observe([],3,2,"shoot",passes=2)


def test_lob_screens_are_external_and_keep_the_original_tray():
    from frc_rebuilt.rl.match_contacts import tray_boxes, lob_screens
    boxes = list(lob_screens(24.))
    assert len(boxes)==4 and len(list(tray_boxes(24.)))==5
    for _, center, half in boxes:
        assert max(abs(center[k])-half[k] for k in (0,1)) > 11.
        assert max(abs(center[k])+half[k] for k in (0,1)) < 12.
        assert center[2]-half[2] == pytest.approx(-.02)
        assert center[2]+half[2] > 6.


def test_lob_screens_do_not_change_the_pending_validation(tmp_path):
    from scripts.rl.leave_trial import catch_lobs
    (tmp_path/"leave_trial.json").write_text('{"version":1,"serial":92,"block":8}')
    assert not catch_lobs(tmp_path)
    (tmp_path/"0092_candidate.pt").touch()
    assert catch_lobs(tmp_path)


def test_pass_committed_on_previous_tick_is_not_a_spill():
    points = Points([7])
    assert points.observe([],1,0,"collect",passes=1) == pytest.approx(-.01)
    assert points.shots == 0 and not points.components["lost"]


def test_command_memory_is_one_look_and_never_assumes_a_landing(monkeypatch):
    from frc_rebuilt.rl import home_fuel
    slot,d,s,image = scenario()
    d.act(slot,s,image,340,PARK)
    slot.controller.last_aim_solution=dict(mode="ferry",target_xy=(-2.3,-5.5))
    slot.controller.magazine=[]
    slot.controller.shots_fired=2
    slot.match_ferry_fired_this_step={2,3}
    slot.match_ferry_landed_this_step=set()
    s[8]=0
    d.act(slot,s,image,341,PARK)
    assert d.shift.bank == ((-2.3,-5.5),2,341)
    assert not d.shift_stats.delivered
    slot.match_ferry_fired_this_step=set()
    slot.clock_s=57.
    s[:2]=[1.5/8,-5.6/8]
    slot.cycle_v2.phase=CyclePhase.LEAVE
    d.actor=lambda x,kind: (int(kind=="seek"),kind)
    d.actor.piles = d.actor.strategy = True
    monkeypatch.setattr(home_fuel,"home_target",lambda *_:None)
    assert d.shift.offer_home(d,slot,570,s,image)
    assert d.shift.seeking and d.shift.bank is None
    event=next(e for e in d.events if e.get("kind")=="seek")
    assert event["timing"][CHANNELS.index("sent")] == 2/64
    s[:2]=[-2.3/8,-6.1/8]
    d.shift.sweep(d,slot,596,s,image)
    assert d.phase=="exit" and not d.shift.seeking
    assert not d.points.goals and not d.shift_stats.converted


def test_stale_pass_cannot_pull_robot_through_tower():
    from frc_rebuilt.rl.home_fuel import pass_view
    s=np.zeros(16)
    s[3]=1.
    s[:2]=[.2/8,-7./8]
    assert pass_view(s,(-2.3,-5.5),None) is None


def test_sweep_exit_resets_blocked_heading_only_for_new_actor():
    from scripts.rl.shift_play import ShiftPlay, sweep_guard
    play=ShiftPlay()
    assert play.exit_x(.8051) == .8051
    play.swept=True
    for x in (.8051,2.4714,-.8051,-2.4714):
        assert play.exit_x(x) == np.copysign(1.52,x)
        s=np.zeros(16)
        s[:2]=[x/8,-5.3/8]
        cmd=np.array([.6,.7,0.])
        assert play.protect_exit(cmd,s,play.exit_x(x)-x)[1]==0
    rows=[dict(label="0093_train"),dict(label="0100_train",sweep_exit=True)]
    pair=dict(reference=dict(source="0093_train"),candidate=dict(source="0100_train"))
    assert not sweep_guard(rows,"control",pair)
    assert sweep_guard(rows,"candidate",pair) and sweep_guard([],"train",None)


def test_refill_sweep_uses_neutral_camera_patch_and_respects_leave(monkeypatch):
    from frc_rebuilt.rl import home_fuel
    slot,d,s,image = scenario()
    d.shift.refill = True
    d.actor = lambda x,kind: (int(kind=="refill"),kind)
    def target(state, frame, *, neutral):
        assert neutral and frame is image
        return home_fuel.HomeTarget(1.5,0.,6.,1.5,0.)
    monkeypatch.setattr(home_fuel,"home_target",target)
    slot.controller.magazine=[]
    s[8]=0
    cmd=d.act(slot,s,image,340,PARK)
    assert cmd[0]>0 and cmd[3]==1 and d.tape.last=="refill"
    slot.controller.magazine=[3]
    s[8]=1/8
    slot.clock_s=55.
    d.actor = lambda x,kind: (1,kind)
    d.path.append([340,"collect",0.,0.])
    d.return_command=lambda *a,**kw:PARK.copy()
    d.act(slot,s,image,550,PARK)
    assert d.phase=="return" and d.shift.target is None


def test_plan_available_only_for_announced_missed_windows():
    from frc_rebuilt.rl.shift_timing import prep_ticks
    assert prep_ticks(229, "blue", 12) == -1
    assert prep_ticks(300, None, 6) == -1
    assert prep_ticks(230, "blue", 6) == -1
    assert prep_ticks(300, "blue", 6) == 31  # grace at exactly 33.0
    assert prep_ticks(300, "red", 6) == -1
    assert prep_ticks(550, "red", 6) == 31
    assert prep_ticks(388, "blue", 6) == 0
    assert prep_ticks(751, "blue", 6) == 80
    assert prep_ticks(751, "blue", 4) == -1
    assert prep_ticks(1520, "blue", 8) == -1


def planned():
    slot,d,s,image = scenario()
    d.shift.anticipate = True
    slot.controller.solve_ferry = lambda side: dict(valid=True, yaw_error_deg=35.)
    d.enter("collect", 300)
    slot.clock_s = 30.
    return slot,d,s,image


def test_preparation_aims_without_feeding_and_clears_wall():
    slot,d,s,image = planned()
    s[0] = -3.33/8
    cmd=d.act(slot,s,image,300,PARK)
    assert d.phase=="ferry" and cmd[0]>0 and max(cmd[5:])<0
    s[0] = -2.8/8
    for t in range(301,331):
        slot.clock_s=t/10
        cmd=d.act(slot,s,image,t,PARK)
        assert max(cmd[5:]) < 0 and cmd[2] > 0
    slot.clock_s=33.1
    assert d.act(slot,s,image,331,PARK)[6] == 1.
    assert [e["status"] for e in d.events if e.get("kind")=="pass_gate"] == [
        "clearance","pre_aim","turning"]
    assert len([e for e in d.events if e.get("kind")=="ferry"])==1
    slot.clock_s=55.
    d.return_command=lambda *a,**kw:PARK.copy()
    assert d.act(slot,s,image,550,PARK)[6] < 0
    assert d.phase=="return"


def test_ferry_review_can_stop_and_carry_remainder():
    slot,d,s,image = planned()
    slot.controller.magazine=list(range(2,32))
    s[8]=30/8
    slot.clock_s=34.
    assert d.act(slot,s,image,340,PARK)[6] == 1
    d.actor=lambda x,kind:(int(kind=="leave"),kind)
    d.actor.piles = d.actor.strategy = True
    slot.match_ferry_fired_this_step=set(range(12,32))
    slot.controller.shots_fired=20
    slot.controller.magazine=list(range(2,12))
    s[8]=10/8
    slot.clock_s=35.4
    d.return_command=lambda *a,**kw:PARK.copy()
    assert d.act(slot,s,image,354,PARK)[6] < 0
    assert d.phase=="return" and d.shift_stats.fired==20 and not d.points.shots
    offers=[e for e in d.events if e.get("kind")=="ferry"]
    assert [e["action"] for e in offers] == [1,0]
    assert offers[-1]["review"] and offers[-1]["timing"][CHANNELS.index("sent")]==20/64
    assert any(e.get("partial") for e in d.events)


def test_v2_skill_is_trainable_and_old_actor_survives_rollback():
    net = ppo.CollectionScorePolicy(piles=True)
    net.enable_strategy()
    opt = _optimizer(net)
    old = deepcopy(dict(policy=net.state_dict(),optimizer=opt.state_dict()))
    net.strategy.enable_anticipation()
    f = np.zeros(96+len(CHANNELS),np.float32)
    f[96+CHANNELS.index("sweep_slack")]=1
    sample = ppo.decide(net, f, "ferry", True)[1]
    stats = ppo.update(net,opt,[[(sample,100.,12)]],epochs=1)
    assert stats["actor_delta"]["ferry"] > 0
    choice=stats["ferry_choices"][0]
    assert choice["field"]==0 and not choice["review"] and 0 < choice["probability"] < 1
    before = deepcopy(net.state_dict())
    net.strategy.enable_anticipation()
    assert all(torch.equal(v,before[k]) for k,v in net.state_dict().items())
    net,opt = unified_trial.restore(dict(policy=before,optimizer=opt.state_dict()),restore_rng=False)
    assert net.strategy.anticipate
    net,opt=pile_trial.restore(net,opt,old)
    assert not hasattr(net.strategy,"anticipate")
    assert all(torch.equal(v,old["policy"][k]) for k,v in net.state_dict().items())


@pytest.mark.parametrize("training", [True,False])
def test_only_scored_unique_conversions_get_the_training_bonus(training):
    slot,d,s,image = planned()
    d.actor.train_conversions=training
    d.observe_points(slot,300,0)
    slot.controller.magazine=[]
    slot.controller.shots_fired=2
    slot.match_ferry_fired_this_step={2,3}
    d.enter("ferry",340)
    d.observe_points(slot,341,0)
    slot.match_ferry_fired_this_step=set()
    slot.match_ferry_landed_this_step={2}
    d.observe_points(slot,352,0)
    d.enter("home",572)
    slot.match_ferry_landed_this_step=set()
    slot.controller.magazine=[2,3]
    d.observe_points(slot,580,0)
    assert d.points.components["conversion"]==0
    d.enter("shoot",590)
    slot.controller.magazine=[]
    slot.controller.shots_fired=4
    slot.match_scored_this_step=[2,3]
    d.observe_points(slot,610,2)
    assert d.points.goals==2 and d.points.shots==2
    assert d.points.components["conversion"]==int(training)
    assert d.points.components["goals"]==20
    assert d.shift_stats.converted=={2}
    slot.match_scored_this_step=[]
    d.observe_points(slot,611,2)
    assert d.points.components["conversion"]==int(training)


def test_only_visible_followup_receives_decaying_pass_context(monkeypatch):
    from frc_rebuilt.rl import home_fuel
    slot,d,s,image=planned()
    slot.controller.magazine=[]
    slot.cycle_v2.phase=CyclePhase.LEAVE
    slot.clock_s=60.
    s[8]=0
    s[0:2]=[1.5/8,-5.6/8]
    d.shift.bank=((-2.3,-5.5),48,350)
    d.enter("shoot",565)
    d.shift.sensors(slot)
    monkeypatch.setattr(home_fuel, "home_target",lambda *_:home_fuel.HomeTarget(2.,-6.5,5.,1.,.1))
    d.actor=lambda x,k:(int(k=="seek"),k)
    d.actor.piles=d.actor.strategy=True
    assert d.shift.offer_home(d,slot,600,s,image)
    assert d.shift.bank is None
    assert not d.shift.offer_home(d,slot,625,s,image)
    assert d.events[-1]["kind"]=="home"
    assert 0 < d.events[-1]["timing"][CHANNELS.index("sent")] < 1
    d.enter("shoot",700)
    assert not d.shift.offer_home(d,slot,750,s,image)
    assert d.events[-1]["timing"][CHANNELS.index("sent")]==0


def test_trial_preview_and_full_block_only_from_restored_match_winner(tmp_path,monkeypatch):
    from scripts.rl import leave_trial,neural_selection
    (tmp_path/"ferry_plan.json").write_text('{"version":1,"serial":2,"block":8}')
    net=ppo.CollectionScorePolicy(piles=True)
    opt=_optimizer(net)
    original=deepcopy(dict(policy=net.state_dict(),optimizer=opt.state_dict()))
    monkeypatch.setattr(unified_trial,"_winner",lambda *_:dict(source="reference"))
    monkeypatch.setattr(neural_selection,"frozen",lambda *_:original)
    history=[{},{}]
    plan=NS(stage=3,block=8,cursor=1,serial=2,eval_fields=0)
    def activate():
        return leave_trial.anticipate(tmp_path,plan,history,{},net,opt)
    assert activate() is None
    net.enable_strategy()
    opt.add_param_group(ppo.option_groups(net)[-1])
    assert activate()["preview"] and activate() is None
    assert opt.param_groups[-1]["lr"]==.006
    net,opt=pile_trial.restore(net,opt,original)
    history.extend([dict(block=8,kind="train",anticipate=True),dict(comparison=dict(accepted=False))])
    plan.block,plan.cursor,plan.serial=9,0,4
    assert not activate()["preview"]
    assert activate() is None
    net,opt=pile_trial.restore(net,opt,original)
    plan.block=10
    assert activate() is None and net.strategy is None


def test_stray_en_route_does_not_abort_distant_pass_view(monkeypatch):
    from frc_rebuilt.rl import home_fuel
    slot,d,s,image=planned()
    slot.controller.magazine=[]
    slot.cycle_v2.phase=CyclePhase.LEAVE
    slot.clock_s=60.
    s[8]=0
    s[0:2]=[1.5/8,-5.6/8]
    d.shift.bank=((-2.3,-5.5),48,350)
    d.enter("shoot",565)
    d.shift.sensors(slot)
    monkeypatch.setattr(home_fuel, "home_target",lambda *_:None)
    d.actor=lambda x,k:(int(k=="seek"),k)
    d.actor.piles=d.actor.strategy=True
    assert d.shift.offer_home(d,slot,600,s,image)
    slot.controller.magazine=[9]
    s[0],s[3],s[8]=0.,-1.,1/8
    d.shift.sweep(d,slot,609,s,image)
    cmd=d.shift.sweep(d,slot,619,s,image)
    assert d.phase=="home" and cmd[0]<0 and cmd[3]==1
    d.shift.sweep(d,slot,640,s,image)
    assert d.phase=="shoot"


def test_perched_shooter_repositions_once_without_feeding():
    slot,d,s,image=planned()
    slot.controller.solve_ferry=lambda _:dict(valid=False,yaw_error_deg=0.,
                                              blocked_reason="chassis tilted - move to level carpet")
    s[:2]=[-2.2/8,.15/8]
    for t in range(300,321):
        slot.clock_s=t/10
        cmd=d.act(slot,s,image,t,PARK)
        assert max(cmd[5:])<0
        assert (cmd[1]<0)==(304<=t<311)
    assert sum(e.get("status")=="level_chassis" for e in d.events)==1
