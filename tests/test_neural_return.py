"""Direct neural return, unrestricted collection and old-checkpoint compatibility."""
import copy
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from scripts.rl import overnight as run
from frc_rebuilt.rl import score_ppo as ppo
from frc_rebuilt.rl.cycle_v2 import CyclePhase
from frc_rebuilt.rl.cycle_pace import BASE, LEARNED, Experiment, paired_win


def setup_trip(count, actor, pace=LEARNED):
    cycle = NS(phase=CyclePhase.COLLECT, qualified_ids=set(range(count)))
    cycle._set_phase = lambda p: setattr(cycle, "phase", p)
    c = NS(magazine=list(range(count)), shots_fired=0)
    slot = NS(controller=c, cycle_v2=cycle, custody=NS(fresh_score=0, recycled_score=0),
              router=NS(scored={"blue": 0}), dumping=False)
    driver = run.Driver(slot, actor, 0, "official", False, 99, pace=pace)
    driver.enter("collect", 0)
    s = np.zeros(32, np.float32)
    s[0], s[2], s[8] = -.125, 1., count / 8.
    view = np.zeros((5, 160, 160), np.float32)
    return driver, slot, s, view


@pytest.mark.parametrize("load,age", [(1,1), (12,190), (39,4), (60,35), (73,400)])
@pytest.mark.parametrize("choice", [0, 1])
def test_only_policy_decides_to_go_home(load, age, choice, monkeypatch):
    requests = []
    def actor(vector, kind):
        requests.append((kind, vector))
        return (choice if kind == "leave" else np.array([.23, -.51, -.32])), kind

    d, slot, s, view = setup_trip(load, actor)
    def forbidden(*args):
        raise AssertionError("Scripted steering was called")
    monkeypatch.setattr(run, "ReturnTrip", forbidden)
    monkeypatch.setattr(run, "features", forbidden)
    monkeypatch.setattr(run, "maneuver", forbidden)
    action = d.act(slot, s, view, age, run.PARK.copy(), forbidden)
    assert requests[0][0] == "leave" and requests[0][1][8] == load / 64.
    if choice:
        assert d.phase == "return" and d.trip is None
        assert requests[1][0] == "return"
        assert requests[1][1][12] == s[0]  # measured position, not lane
        np.testing.assert_array_equal(requests[1][1][9:12], 0.)
        np.testing.assert_allclose(action[:3], [.23, -.51, -.32])
        s[0] += .1
        for tick in range(age+1, age+16):
            d.act(slot, s, view, tick, run.PARK.copy(), forbidden)
        assert len(requests) == 17 and requests[-1][1][12] == -.125
    else:
        assert d.phase == "collect" and requests[1][0] == "collect"


@pytest.mark.parametrize("previous", [50, 59, 60])
def test_departure_records_signed_recent_gain_before_reset(previous):
    def actor(vector, kind):
        return (1 if kind == "leave" else np.zeros(3)), kind

    d, slot, s, view = setup_trip(59, actor)
    d.loads = [previous] * 5
    d.act(slot, s, view, 5, run.PARK.copy())
    departure, = [e for e in d.events if e.get("phase") == "return" and "onboard" in e]
    assert departure["gain_05s"] == 59 - previous
    assert d.phase == "return" and d.gain == 0 and not d.loads


def test_second_failed_pickup_backs_out_without_policy_call_or_feeder_change():
    from frc_rebuilt.rl.cycle_pace import COLLECTION
    calls=[]
    def actor(x, kind):
        calls.append(kind)
        return (2 if kind == 'pickup_retry' else np.zeros(3)), kind
    d, slot, s, view = setup_trip(15, actor, COLLECTION)
    d.pickup_clearance = True
    d.monitor.push = lambda *args: "pickup_stall"
    base = np.array([.4, .1, .3, 1, 1, -1, -1],np.float32)
    d.loads = [15]*26
    d.drive('collect',s,base,view,12)
    assert calls == ['pickup_retry']
    cmd = d.drive('collect',s,base,view,36)
    np.testing.assert_allclose(cmd, [0.,-.60,0.,1,1,-1,-1])
    assert calls == ['pickup_retry']
    assert d.events[-1]['kind']=='pickup_clearance'
    np.testing.assert_array_equal(d.drive('collect',s,base,view,42),cmd)
    s[8]=16/8.
    np.testing.assert_array_equal(d.drive('collect',s,base,view,43),base)
    assert calls[-1]=='collect'
    d.enter('return',44)
    assert d.clearance_start is None and d.pickup_stall is None


def test_control_retains_old_route_and_threshold():
    def actor(x, k):
        assert k != "leave"
        return np.zeros(3), k
    d, slot, s, view = setup_trip(60, actor, BASE)
    slot.controller.chassis_pose = lambda: ((0,0,.01),None)
    d.act(slot, s, view, 20, run.PARK.copy(), lambda x: np.zeros(3))
    assert d.phase == "return" and isinstance(d.trip, run.ReturnTrip)


def test_neural_policy_can_finish_return_without_teacher():
    d, slot, s, view = setup_trip(17, lambda v,k: (1 if k=="leave" else np.zeros(3), k))
    d.act(slot, s, view, 0, run.PARK.copy())
    s[1] = -5.2/8
    slot.cycle_v2.phase = CyclePhase.SCORE
    slot.clock_s = 40.
    slot.stage_d_first_inactive = "blue"
    for tick in range(1, 6):
        d.act(slot, s, view, tick, run.PARK.copy())
    assert d.phase == "shoot" and d.returns == 1
    assert d.events[-1]["measured_bump"] is None


def test_new_actor_and_adam_keep_the_old_control_intact():
    torch.manual_seed(42)
    old = ppo.ScorePolicy()
    optimizer = torch.optim.Adam(old.parameters(), lr=.0009)
    x = np.linspace(-1,1,32,dtype=np.float32)
    ppo.update(old, optimizer, [[(ppo.decide(old,x,k)[1], 25., 1) for k in ppo.KINDS]])
    ck = dict(policy=old.state_dict(), optimizer=optimizer.state_dict(),
              champion=copy.deepcopy(old.state_dict()),
              champion_opt=copy.deepcopy(optimizer.state_dict()))
    model = ppo.NeuralScorePolicy()
    ppo.extend_checkpoint(ck, model.direct.state_dict(), model.leave_prior.state_dict())
    model.load_state_dict(ck["policy"])
    params = [p for k,p in model.named_parameters() if k in old.state_dict()]
    opt = torch.optim.Adam([dict(params=params), *ppo.option_groups(model)], lr=.0009)
    opt.load_state_dict(ck["optimizer"])
    assert [id(p) for g in opt.param_groups for p in g["params"]] == [id(p) for p in model.parameters()]
    model.learned_return = False
    for k in ppo.KINDS:
        np.testing.assert_array_equal(ppo.decide(old,x,k,False)[0], ppo.decide(model,x,k,False)[0])
    model.learned_return = True
    before = [p.detach().clone() for p in model.direct.parameters()]
    leave = model.leave_prior.weight.detach().clone()
    traj = [(ppo.decide(model,x,k)[1], 42.*i, 1) for i,k in enumerate(model.kinds)]
    stats = ppo.update(model, opt, [traj])
    assert stats["actor_delta"]["turn_early"] > 0
    assert not torch.equal(leave,model.leave_prior.weight)
    assert all(not torch.equal(v,p) for v,p in zip(before,model.direct.parameters()))
    assert ppo.extend_checkpoint(ck, None, None) is ck


def test_experiment_and_promotion_checks(tmp_path):
    assert Experiment.read(tmp_path).challenger == BASE
    cfg = tmp_path / "cycle_plan.json"
    cfg.write_text('{"challenger":"neural_return_v1","physics_threads":4}')
    assert "--/persistent/physics/numThreads=4" in run.simulation_args(tmp_path)
    cfg.write_text('{"challenger":"bogus"}')
    with pytest.raises(ValueError):
        Experiment.read(tmp_path)
    control = dict(scored_trips=4, verified=400, shots=405, mean_verified=100)
    candidate = dict(control, verified=420, shots=430, mean_verified=105)
    assert paired_win(control,candidate,guarded=True)
    assert not paired_win(control,dict(candidate,shots=450),guarded=True)
    assert not paired_win(control,dict(candidate,scored_trips=3),guarded=True)


def test_exit_can_reverse_with_policy_control_only_when_blocked():
    from frc_rebuilt.rl.cycle_pace import FLEX
    fired = []
    def actor(obs, kind):
        fired.append((kind, obs))
        return np.array([.2, -.6, .05]), kind
    d, slot, s, image = setup_trip(8,actor,FLEX)
    d.enter("exit",0)
    slot.cycle_v2.phase = CyclePhase.LEAVE
    s[1] = -3.3/8.
    d.path = [[t,"exit", -1., -3.3] for t in range(12)]
    base = np.array([-.2,.8,.05,-1,-1,-1,-1],np.float32)
    result = d.act(slot,s,image,12,base)
    assert result[1] < 0 and fired[0][0] == "outbound"
    np.testing.assert_array_equal(result[3:],base[3:])
    np.testing.assert_array_equal(fired[0][1][9:12],0)
    np.testing.assert_allclose(d.act(slot,s,image,13,base),result)
    assert d.events[-1]["cause"]=="blocked" and base[1] > 0


def test_exploration_can_change_mind_without_any_load_target():
    from frc_rebuilt.rl.cycle_pace import FLEX
    log = []
    def actor(obs, kind):
        log.append((kind,obs.copy()))
        if kind=="intent":
            return -.9,kind
        if kind=="leave":
            return int(sum(k=="leave" for k,_ in log)>1),kind
        return np.zeros(3),kind
    d,slot,s,im = setup_trip(72,actor,FLEX)
    for t in range(6):
        d.act(slot,s,im,t,run.PARK.copy())
        assert d.phase == ("collect" if t<5 else "return")
    assert sum(k=="intent" for k,_ in log)==1
    assert all(x[0]==pytest.approx(-.9) for k,x in log if k=="leave")


def test_intent_update_and_optimizer_migration():
    m = ppo.ScorePolicy()
    old = torch.optim.Adam(m.parameters())
    ck = dict(policy=m.state_dict(),champion=m.state_dict(),optimizer=old.state_dict(),
              champion_opt=old.state_dict())
    full = ppo.FlexibleScorePolicy()
    ppo.extend_checkpoint(ck,full.direct.state_dict(),full.leave_prior.state_dict())
    ppo.add_intent(ck)
    assert ppo.add_intent(ck) is ck
    full.load_state_dict(ck["policy"])
    params = [p for k,p in full.named_parameters() if k in m.state_dict()]
    opt = torch.optim.Adam([dict(params=params), *ppo.option_groups(full)])
    opt.load_state_dict(ck['optimizer'])
    assert [id(p) for g in opt.param_groups for p in g["params"]] == [id(p) for p in full.parameters()]
    x = np.zeros(32,np.float32)
    assert ppo.decide(full,x,"intent",False)[0]==0.
    action,sample=ppo.decide(full,x,"intent")
    x[0]=action
    _,sample2=ppo.decide(full,x,"leave")
    assert -1<=action<=1
    stats=ppo.update(full,opt,[[(sample,0.,0),(sample2,70.,100)]],epochs=1)
    assert stats["ratio"] == pytest.approx(1.)
    assert stats["actor_delta"]["intent"]>0 and stats["actor_delta"]["leave"]>0


def test_pickup_retry_remains_available_with_high_load():
    from frc_rebuilt.rl.cycle_pace import FLEX
    d, *_ = setup_trip(69, None, FLEX)
    assert "pickup_stall" in [d.monitor.push("collect", (0.,0.), 69, (.4,.8)) for _ in range(14)]


@pytest.mark.parametrize("challenger", ["neural_return_v2", "neural_return_v4", "neural_return_v5"])
def test_old_checkpoint_to_direct_ppo_and_full_restart(tmp_path, monkeypatch, challenger):
    import json
    from scripts.rl import train_recovery
    from frc_rebuilt.rl.cycle_pace import COLLECTION, RECOVERY_MODES
    torch.set_num_threads(2)
    out = tmp_path/"job"
    out.mkdir()
    args=NS(out=out,blocks=1,train_batches=1,num_envs=2,seed=100,physics_threads=4)
    monkeypatch.setattr(train_recovery,"load_drivers",
                        lambda args:(NS(to=lambda _:None),None,{"seed_driver":5}))
    calls = []
    x = np.linspace(-1.,1.,32,dtype=np.float32)
    def play(env, collector,navigator,actor,seed,assisted,stage,out,progress=None):
        calls.append(actor.pace)
        fields=[]
        for i in range(2):
            kinds = ["intent","return","turn_early","leave"] if actor.pace==challenger else ["collect","return"]
            if actor.pace in RECOVERY_MODES:
                kinds += ["opening","escape"]
            rows=[(actor(x,k)[1], 50.*j, 1) for j,k in enumerate(kinds)]
            goals = 100 if actor.pace == challenger else 90
            e=dict(handoffs=3,returns=3,cycles=3,verified=goals,shots=goals,new_scores=goals)
            fields.append(NS(path=[[t,"shoot",0.,0.,0,goals,goals] for t in range(201)],
                             motion=[[0.,1.,0.,0.,0.]]*201,result=e,rows=rows))
        return fields,run.report([a.result for a in fields])
    monkeypatch.setattr(run,"batch",play)
    env=NS(slots=[1,2],fuel_per_env=504,cameras=[None]*8)
    run.worker(args,env)
    latest=out/"latest.pt"
    ck=torch.load(latest,weights_only=True)
    ck["plan"].update(stage=3,learned_reference=True)
    torch.save(ck,latest)
    audit=tmp_path/"job-audit"
    audit.mkdir()
    m=ppo.NeuralScorePolicy()
    torch.save(m.direct.state_dict(),audit/"return_drive_v1.pt")
    torch.save(m.leave_prior.state_dict(),audit/"leave_v1.pt")
    if challenger in RECOVERY_MODES:
        torch.save(ppo.OpeningScorePolicy().opener.state_dict(),audit/"exit_drive_v3.pt")
        torch.save(torch.nn.Linear(5,1).state_dict(),audit/"pickup_value_v4.pt")
    if challenger == COLLECTION:
        torch.save(dict(timing=torch.nn.Linear(7,1).state_dict(),
                        forecast=torch.nn.Linear(5,1).state_dict()),audit/"collection_v5.pt")
    (out/"cycle_plan.json").write_text(json.dumps({"challenger":challenger,"physics_threads":4}))
    calls.clear()
    args.blocks=2
    run.worker(args,env)
    assert calls == [challenger,BASE,challenger,BASE,challenger]
    ck=torch.load(latest,weights_only=True)
    assert ck["history"][-1]["comparison"]["accepted"] and ck["champion_pace"]==challenger
    assert ck["history"][-5]["ppo"]["actor_delta"]["intent"]>0.
    if challenger in RECOVERY_MODES:
        assert ck["history"][-5]["ppo"]["actor_delta"]["escape"]>0.
    calls.clear()
    args.blocks=3
    run.worker(args,env)
    assert calls == [challenger]*5
    assert torch.load(latest,weights_only=True)["plan"]["updates"]==3


def test_new_opening_only_controls_the_initial_exit():
    from frc_rebuilt.rl.cycle_pace import OPEN
    calls = []
    def actor(obs, kind):
        calls.append(kind)
        return np.array([.13,.75,-.11]),kind
    d,slot,s,im=setup_trip(8,actor,OPEN)
    d.enter("exit",0)
    slot.cycle_v2.phase=CyclePhase.LEAVE
    base=np.array([-.6,.1,.6,-1.,1.,-1.,-1.],np.float32)
    for tick in range(3):
        cmd=d.act(slot,s,im,tick,base)
        np.testing.assert_allclose(cmd[:3],[.13,.75,-.11])
        np.testing.assert_array_equal(cmd[3:],base[3:])
    assert calls==["opening"]*3
    d.handoffs=1
    d.exit_lane=0.
    d.enter("exit",30)
    d.act(slot,s,im,30,base)
    assert calls[-1]=="outbound"


def test_neural_release_takes_full_authority_only_when_blocked(monkeypatch):
    from frc_rebuilt.rl.cycle_pace import RECOVER
    calls = []
    def actor(x, k):
        calls.append((x.copy(),k))
        return {"intent": .2, "leave": 1, "return": np.array([.31,-.83,.11]),
                "escape": np.array([.35,.47,-.62])}[k], k
    def forbidden(*args):
        raise AssertionError("No scripted route or retry")
    for name in ("ReturnTrip", "maneuver", "features"):
        monkeypatch.setattr(run,name,forbidden)
    d,slot,s,im=setup_trip(1,actor,RECOVER)
    def step(t):
        a=d.act(slot,s,im,t,run.PARK.copy(),forbidden)
        d.path.append([t,d.phase,*list(s[:2]*8),1,0,0,*a])
        d.motion.append(list(s[2:7]))
        return a
    for t in range(12):
        np.testing.assert_allclose(step(t)[:3],[.31,-.83,.11])
    assert [k for x,k in calls[:2]]==["intent","leave"]
    for t in range(12,18):
        a=step(t)
        np.testing.assert_allclose(a[:3],[.35,.47,-.62])
        np.testing.assert_array_equal(a[3:],run.PARK[3:])
    assert sum(k=="escape" for _,k in calls)==1
    x=calls[-1][0]
    np.testing.assert_allclose(x[9:12],[.31,-.83,.11])
    assert x[12]==s[0] and x[26]==0. and d.trip is None
    np.testing.assert_allclose(step(18)[:3],[.31,-.83,.11])
    assert any(e.get("kind")=="escape" for e in d.events)


def test_recovery_after_touching_home_then_sliding_back_never_interrupts_parking():
    from frc_rebuilt.rl.cycle_pace import RECOVER
    def actor(x, kind):
        return {"intent": 0., "leave": 1, "return": np.array([.3,-.7,0.]),
                "escape": np.array([-.4,.5,.6])}[kind], kind
    d, slot, s, image = setup_trip(54, actor, RECOVER)
    def step(t, y):
        s[1] = y/8.
        cmd = d.act(slot, s, image, t, run.PARK.copy())
        d.path.append([t,d.phase,*list(s[:2]*8),54,0,0,*cmd])
        d.motion.append(list(s[2:7]))
        np.testing.assert_array_equal(cmd[3:], run.PARK[3:])
        return cmd[:3]

    step(0, -2.8)
    # The field ledger latches on a brief crossing, even after a knockback.
    slot.cycle_v2.phase = CyclePhase.SCORE
    step(1, -3.09)
    for t in range(2, 14):
        np.testing.assert_allclose(step(t, -1.17), [.3,-.7,0.])
    np.testing.assert_allclose(step(14, -1.17), [-.4,.5,.6])
    assert d.phase == "return" and not d.returns
    assert slot.cycle_v2.phase is CyclePhase.SCORE
    # Reaching the existing parking zone immediately cuts off the action.
    np.testing.assert_allclose(step(15, -5.2), [.3,-.7,0.])
    np.testing.assert_allclose(step(16, -4.8), [.3,-.7,0.])


@pytest.mark.parametrize("mode",["translation","rotation","park","old"])
def test_release_never_interrupts_motion_parking_or_old_driver(mode):
    from frc_rebuilt.rl.cycle_pace import RECOVER, OPEN
    def actor(x,k):
        assert k != "escape"
        if k=="intent": return 0.,k
        if k=="leave": return 1,k
        return np.array([0.,0. if mode=="park" else -.8,0.]),k
    d,slot,s,im=setup_trip(53,actor,OPEN if mode=="old" else RECOVER)
    for t in range(30):
        if mode=="translation": s[1]+=.04/8
        if mode=="rotation": s[2:4]=[np.cos(.05*t),np.sin(.05*t)]
        a=d.act(slot,s,im,t,run.PARK.copy())
        d.path.append([t,d.phase,*list(s[:2]*8),53,0,0,*a])
        d.motion.append(list(s[2:7]))
    assert d.handoffs==1


def test_recovery_checkpoint_migration_and_unmodified_greedy_actions():
    torch.manual_seed(701)
    base = ppo.ScorePolicy().state_dict()
    def optimizer(m):
        params=[p for k,p in m.named_parameters() if k in base]
        return torch.optim.Adam([dict(params=params),*ppo.option_groups(m)],lr=.0009)
    original=ppo.OpeningScorePolicy()
    old_opt=optimizer(original)
    x=np.linspace(-.7,.7,32,dtype=np.float32)
    rows=[(ppo.decide(original,x,k)[1],(i+1.)*20,1) for i,k in enumerate(original.kinds)]
    ppo.update(original,old_opt,[rows])
    ck=dict(architecture="neural_return_v3",policy=original.state_dict(),champion=original.state_dict(),
            optimizer=old_opt.state_dict(),champion_opt=old_opt.state_dict())
    prior=torch.nn.Linear(5,1).state_dict()
    rng=torch.get_rng_state()
    assert ppo.add_recovery(ck,prior) is ck and ppo.add_recovery(ck,None) is ck
    torch.testing.assert_close(torch.get_rng_state(),rng)
    m=ppo.RecoveryScorePolicy()
    m.load_state_dict(ck["champion"])
    m.use_pickup_value=False
    torch.testing.assert_close(m.pickup_value.weight,prior["weight"])
    assert m.distribution(torch.from_numpy(x),"intent")[0].stddev.item()==pytest.approx(1.)
    opt=optimizer(m)
    opt.load_state_dict(ck["champion_opt"])
    for param,state in opt.state.items():
        assert param.shape==state["exp_avg"].shape
    for flag in (True,False):
        original.learned_return=m.learned_return=flag
        for k in original.kinds:
            np.testing.assert_array_equal(ppo.decide(original,x,k,False)[0],ppo.decide(m,x,k,False)[0])
    m.learned_return=True
    m.use_pickup_value=True
    m.load_state_dict(ck["policy"])
    opt.load_state_dict(ck["optimizer"])
    assert m.distribution(torch.from_numpy(x),"intent")[0].stddev.item()==pytest.approx(.5)
    rows=[(ppo.decide(m,x,k)[1],(i+1.)*20,1) for i,k in enumerate(m.kinds)]
    sample=rows[-1][0]
    dist,_=m.distribution(sample.state,"escape")
    torch.testing.assert_close(sample.logp,dist.log_prob(sample.raw))
    stats=ppo.update(m,opt,[rows],epochs=1)
    assert stats["ratio"]==pytest.approx(1.,abs=1.e-5)
    assert stats["actor_delta"]["escape"]>0 and stats["actor_delta"]["intent"]>0
    assert stats["counts"]["escape"]==1
    assert not torch.equal(m.pickup_value.weight,prior["weight"])


def test_pickup_windows_are_causal_and_censor_unobserved_outcomes():
    from scripts.rl.fit_pickup_value import windows
    from frc_rebuilt.rl.pickup_history import pickup_features
    rows=[[t,"collect",.04*t,0.,int(t>=1)+int(t>=19)] for t in range(30)]
    rows[26][1]="return"
    for r in rows[27:]:
        r[1]="shoot"
        r[4]=0
    samples=list(windows(rows))
    assert len(samples)==2  # observe handoff at 26, never use the unload
    assert samples[0][1]==1 and samples[1][1]==1
    x=pickup_features([r[4] for r in rows[:7]],rows[:6],.24,0.)
    np.testing.assert_allclose(samples[1][0],x)
    assert x==pytest.approx((1/64.,1/32.,5/15.,.12,0.))
    rows[19][4]=37
    assert list(windows(rows))[1][0]==x
    assert not list(windows(rows[:21]))


def test_pickup_prior_excludes_eval_and_assisted_rollouts(tmp_path):
    import json
    from scripts.rl.fit_pickup_value import training_data
    rows=[[t,"collect",0.,0.,int(t>=1)] for t in range(24)]
    def save(name,assisted=False,goals=11):
        doc=dict(summary=dict(label=name,kind="train",assisted=assisted,stage="match"),
                 paths=[rows],episodes=[dict(verified=goals,duration=10.)])
        (tmp_path/(name+".json")).write_text(json.dumps(doc))
    save("0039_train")
    save("0001_train",True,900)
    save("0044_train",False,800)
    for name in ("0038_candidate","0037_control","0045_train"):
        (tmp_path/(name+".json")).write_text("must not read")
    train,held,rate,ids=training_data(tmp_path)
    assert ids==["0039_train"] and len(train)==len(held)==1
    assert rate==pytest.approx(1.1)
    assert train[0][1]==0  # failed, stalled collections remain in the fit


@pytest.mark.parametrize("choice",[0,1])
@pytest.mark.parametrize("pace",["neural_return_v4","neural_return_v5"])
def test_pickup_stagnation_is_an_input_and_never_forces_departure(choice,pace):
    seen=[]
    def actor(x,k):
        if k=="leave":
            seen.append(x)
            return choice if len(seen)==41 else 0,k
        return (0. if k=="intent" else np.zeros(3)),k
    d,slot,s,im=setup_trip(5,actor,pace)
    for tick in range(201):
        # The visible load and pose remain fixed for 20 s.
        d.act(slot,s,im,tick,run.PARK.copy())
        d.path.append([tick,d.phase,s[0]*8,s[1]*8,5,0,0,*run.PARK])
        d.motion.append(s[2:7])
    assert d.handoffs==choice and len(seen)==41
    np.testing.assert_allclose(seen[0][8:13],[5/64,0.,0.,0.,0.])
    np.testing.assert_allclose(seen[-1][8:13],[5/64,0.,200./210,0.,0.])


@pytest.mark.parametrize("release",["movement","parking","full"])
def test_collection_escape_releases_on_translation_or_parking(release,monkeypatch):
    from frc_rebuilt.rl.cycle_pace import COLLECTION
    def actor(x,k):
        assert x[26] == 0.
        return {"intent":0., "leave":1, "return":np.array([.3,-.7,0.]),
                "escape":np.array([-.4,.5,.6])}[k], k
    def forbidden(*args):
        raise AssertionError("No route or retry")
    for name in ("ReturnTrip","maneuver","features"):
        monkeypatch.setattr(run,name,forbidden)
    d,slot,s,image=setup_trip(1,actor,COLLECTION)
    c=slot.controller
    c._drive_indices={"left":1,"right":0}
    c._np=np.asarray
    c.articulation=NS(get_joint_velocities=lambda: [2.,3.])
    c.chassis_pose=lambda: ([0.,0.,.2],[1.,0.,0.,0.])
    for t in range(28):
        if t==20:
            if release=="movement":
                s[0]+=.32/8.
            elif release=="parking":
                s[1]=-5.1/8.
        if t==21 and release=="parking":
            s[1]=0.
        cmd=d.act(slot,s,image,t,run.PARK.copy(),forbidden)
        d.path.append([t,d.phase,*list(s[:2]*8),1,0,0,*cmd])
        d.motion.append(list(s[2:7]))
        hold=12<=t<(27 if release=="full" else 20)
        np.testing.assert_allclose(cmd[:3],[-.4,.5,.6] if hold else [.3,-.7,0.])
        np.testing.assert_array_equal(cmd[3:],run.PARK[3:])
    event,=[e for e in d.events if e.get("kind")=="escape"]
    assert event["height_m"]==.2 and event["up_cos"]==1.
    assert event["wheels_rad_s"]=={"left":3.,"right":2.}
    assert d.handoffs==1 and d.trip is None


def test_shot_gate_diagnostics_do_not_bypass_window_or_bad_pose():
    from frc_rebuilt.rl.cycle_pace import COLLECTION
    def actor(x,k):
        assert k=="fire"
        return 1,k
    d,slot,s,im=setup_trip(37,actor,COLLECTION)
    d.enter("shoot",10)
    s[1]=-5.3/8.
    slot.cycle_v2.phase=CyclePhase.SCORE
    slot.stage_d_first_inactive="blue"
    slot.clock_s=40.
    assert d.act(slot,s,im,10,run.PARK.copy())[5]<0
    slot.clock_s=60.
    slot.controller.solve_auto_aim=lambda _:dict(valid=False,blocked_reason="tilt")
    for t in (11,12,13):
        assert d.act(slot,s,im,t,run.PARK.copy())[5]<0
    slot.controller.solve_auto_aim=lambda _:dict(valid=True)
    assert d.act(slot,s,im,14,run.PARK.copy())[5]>0
    assert [e["status"] for e in d.events if e.get("kind")=="shot_gate"]==[
        "window","aim: tilt","ready"]


@pytest.mark.parametrize("pace",["neural_return_v4","neural_return_v5"])
def test_repark_only_after_losing_home_pose_without_a_launch(pace):
    from frc_rebuilt.rl.cycle_pace import COLLECTION
    requests=[]
    def actor(x,k):
        requests.append(k)
        return (np.array([.13,-.45,.3]) if k=="return" else 1),k
    d,slot,s,im=setup_trip(50,actor,pace)
    d.handoff_x=float(s[0])  # The fixture starts after the physical handoff.
    d.enter("shoot",0)
    d.handoffs=d.returns=1
    d.points.components["home"]=2.
    slot.cycle_v2.phase=CyclePhase.SCORE
    slot.controller.solve_auto_aim=lambda _:dict(valid=True)
    slot.clock_s=15.
    slot.stage_d_first_inactive=None
    def press(t,y):
        s[1]=y/8.
        return d.act(slot,s,im,t,run.PARK.copy())
    assert press(0,-5.3)[5]>0
    slot.dumping=True
    np.testing.assert_array_equal(press(5,-4.55),run.PARK)
    slot.dumping=False
    slot.custody.launches=NS(airborne={2})
    cmd=press(6,-4.55)
    if pace==COLLECTION:
        np.testing.assert_array_equal(cmd,run.PARK)
    assert "return" not in requests
    slot.custody.launches.airborne.clear()
    cmd=press(10,-4.55)
    if pace!=COLLECTION:
        assert cmd[5]>0 and "return" not in requests
        return
    np.testing.assert_allclose(cmd[:3],[.13,-.45,.3])
    np.testing.assert_array_equal(cmd[3:],run.PARK[3:])
    assert d.reparking and d.phase=="shoot"
    for tick in range(11,15):
        assert press(tick,-5.1)[5]<0
    assert press(15,-5.1)[5]>0
    assert d.returns==d.handoffs==1 and d.cycles==0
    assert d.points.components["home"]==2.
    assert [e["active"] for e in d.events if e.get("kind")=="repark"]==[True,False]
    slot.controller.shots_fired=1
    slot.controller.magazine.pop()
    before=requests.count("return")
    press(19,-4.55)
    assert requests.count("return")==before and not d.reparking


def test_pickup_value_head_responds_to_progress_and_is_trainable():
    model=ppo.RecoveryScorePolicy()
    state=torch.zeros(2,32)
    state[:,8]=.3
    state[0,10]=.95
    state[1,11]=.85
    with torch.no_grad():
        model.pickup_value.weight.copy_(torch.tensor([[0.,0.,3.,-3.,0.]]))
        model.pickup_value.bias.zero_()
    distribution,_=model.distribution(state,"leave")
    assert distribution.probs[0]>.9 and distribution.probs[1]<.1
    distribution.logits.sum().backward()
    assert model.pickup_value.weight.grad.abs().sum()>0
    assert model.pickup_mix.grad.abs().sum()>0


def test_opening_migration_gradients_and_control_equivalence():
    v2=ppo.FlexibleScorePolicy()
    names=ppo.ScorePolicy().state_dict().keys()
    def optimizer(m):
        params=[p for k,p in m.named_parameters() if k in names]
        return torch.optim.Adam([dict(params=params),*ppo.option_groups(m)],lr=.0009)
    opt=optimizer(v2)
    x=np.linspace(-.5,.5,32,dtype=np.float32)
    rows=[(ppo.decide(v2,x,k)[1],(i+1.)*20,1) for i,k in enumerate(v2.kinds)]
    ppo.update(v2,opt,[rows])
    ck=dict(architecture="neural_return_v2",policy=v2.state_dict(),champion=v2.state_dict(),
            optimizer=opt.state_dict(),champion_opt=opt.state_dict())
    v3=ppo.OpeningScorePolicy()
    ppo.add_opener(ck,v3.opener.state_dict())
    assert ppo.add_opener(ck,None) is ck
    v3.load_state_dict(ck["policy"])
    opt3=optimizer(v3)
    opt3.load_state_dict(ck["optimizer"])
    for learn in (False,True):
        v3.learned_return=v2.learned_return=learn
        for k in v2.kinds:
            np.testing.assert_array_equal(ppo.decide(v2,x,k,False)[0],ppo.decide(v3,x,k,False)[0])
    act,sample=ppo.decide(v3,x,"opening")
    assert act.shape==(3,) and np.isfinite(act).all()
    rows=[(sample,0.,1),(ppo.decide(v3,x,"return")[1],50.,15)]
    stats=ppo.update(v3,opt3,[rows],epochs=1)
    assert stats["actor_delta"]["opening"]>0 and stats["ratio"]==pytest.approx(1.)
    for p,s in opt3.state.items():
        assert p.shape==s["exp_avg"].shape


def test_opening_rejects_nonfinite_weights():
    model=ppo.OpeningScorePolicy()
    weights=model.opener.state_dict()
    weights["0.bias"][0]=torch.inf
    with pytest.raises(ValueError,match="Invalid opening"):
        ppo.add_opener(dict(architecture="neural_return_v2"),weights)
