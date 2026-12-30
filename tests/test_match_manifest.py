"""CPU tests for the isolated match diagnostic. No simulation required."""
from pathlib import Path
from types import SimpleNamespace as NS
import json
import numpy as np
import pytest
import torch

from scripts.rl.match_manifest import (
    check_digest, classify_attempt, make_tasks, allowed_start, verify_result,
    choose_task, validate_splits,
)
from scripts.rl.match_diagnostic import ObservationTape, compare_return
from scripts.rl.overnight import Tape
from frc_rebuilt.rl.score_ppo import Sample, CollectionScorePolicy


def test_sources_seed_partition_and_retry():
    tasks = make_tasks()
    assert len(tasks)==len({t['label'] for t in tasks})
    validate_splits(tasks, {271630,271631})
    for seed in {t['seed'] for t in tasks}:
        rows=[t for t in tasks if t["seed"]==seed]
        assert sorted(r["source"] for r in rows)==["0068_train","0080_train","0087_train"]
        assert len({(r["action_mode"], r["split"]) for r in rows})==1
    with pytest.raises(ValueError):
        validate_splits(tasks,{tasks[0]['seed']})
    with pytest.raises(ValueError):
        validate_splits(tasks+[dict(tasks[0],split='dev')],set())
    assert choose_task(tasks,set(),{})==tasks[0]
    assert choose_task(tasks,set(),{tasks[0]['label']:1})==tasks[0]
    assert choose_task(tasks,set(),{tasks[0]['label']:2})==tasks[1]
    assert choose_task(tasks,{tasks[0]['label']},{})==tasks[1]
    assert choose_task(tasks,{t["label"] for t in tasks},{}) is None


def test_stop_and_digest_and_failures(tmp_path):
    end=10000
    assert allowed_start(tmp_path,end-1500,end)
    assert not allowed_start(tmp_path,end-10,end)
    f=tmp_path/'STOP'
    f.write_text("requested")
    assert not allowed_start(tmp_path,end-1500,end)
    with pytest.raises(ValueError):
        check_digest(f,"incorrect")
    assert classify_attempt("","",True)=="completed"
    assert classify_attempt("","BlackRGBFrameError",False)=="sensor_fault"
    assert classify_attempt("","physics_context.py\", line 565 in _step",False)=="physics_stall"
    assert classify_attempt("","simulation_context.py\", line 710 in step",False)=="render_stall"
    assert classify_attempt("OVERNIGHT_TICK 171 37/37","",False)=="interrupted"


def test_result_requires_complete_verified_physical_pair():
    job=make_tasks()[0]
    def ep(i):
        return dict(slot=i,layout=("official","random")[i],reason="horizon",
                    shots=0,verified=0,blue=0,samples=1,components={"goals":0},
                    path=[[k,"exit",0,0,0,0,0] for k in range(1600)],
                    decisions=[dict(tick=0,kind="opening",value=0.,logp=0.,dt=1599,reward=0.,
                                    state=[0.]*32,public=[0.]*30)])
    data={**job,"episodes":[ep(0),ep(1)]}
    verify_result(data,job)
    for bad in [dict(reason='timeout'),dict(verified=1),dict(layout='random'),
                dict(path=[]),dict(decisions=[]),dict(verified=37,shots=37,blue=37,
                     components={'goals':370},path=ep(0)['path'][:160])]:
        with pytest.raises(ValueError):
            verify_result({**data,"episodes":[{**ep(0),**bad},ep(1)]},job)


def sample(kind):
    return Sample(torch.zeros(32),kind,torch.tensor(0.),torch.tensor(-1.),torch.tensor(.2))


def test_tape_preserves_same_tick_held_and_public_state():
    f=NS(tape=Tape(),phase="collect",trip=None,last_retry=0)
    trace=ObservationTape(None,None,1)
    p=np.arange(30,dtype=np.float32)[None]
    f.tape.add(0,sample("intent"))
    f.tape.add(0,sample("leave"))
    trace.record(0,[f],p)
    f.tape.credit(1,1.)
    trace.record(1,[f],p)
    f.tape.add(2,sample("collect"))
    trace.record(2,[f],p)
    f.rows=f.tape.close(9)
    rec=trace.finish(0,f)
    assert [r["kind"] for r in rec]==["intent","leave","collect"]
    assert [r["dt"] for r in rec]==[0,2,7]
    assert [r["tick"] for r in rec]==[0,0,2]
    assert rec[1]["reward"]==pytest.approx(.9985)
    assert rec[1]['public'][27:29]==[0,0] and list(p[0,27:29])==[27,28]


def test_same_pose_counterfactual_never_samples_or_mutates():
    m=CollectionScorePolicy().eval()
    s=sample("escape")
    s.state[0]=.1
    s.state[9:12]=.4
    s.state[15]=.2
    before=s.state.clone()
    rng=torch.get_rng_state()
    out=compare_return(m,None,0,s,NS(trip=None,last_retry=0))
    assert torch.equal(torch.get_rng_state(),rng) and torch.equal(s.state,before)
    alt=s.state.clone()
    alt[0]=alt[15]=0.
    alt[9:12]=0.
    assert out["other_value"]==pytest.approx(float(m.distribution(alt,"return")[1].detach()),abs=1e-6)
    assert out["other_value_same_vector"]==pytest.approx(float(m.distribution(s.state,"return")[1].detach()),abs=1e-6)


def test_probe_only_can_change_template_and_measurement():
    from scripts.rl.drive_probe import wheel_bottom
    from scripts.rl.match_diagnostic_watch import probe_file, owns, WORKER
    root=Path.cwd()
    assert probe_file(root,'probe_v7')==root/'probe'/'summary_v7.json'
    assert probe_file(root,'probe')==root/'probe'/'summary.json'
    assert probe_file(root,'00_0087_sample') is None
    tilt=np.eye(3)
    tilt[2,0]=.1
    a=wheel_bottom(.1,tilt,np.zeros(4))
    b=wheel_bottom(.1,tilt,np.zeros(4),offset=-.142)
    np.testing.assert_allclose(b-a,-.0142)
    argv=['python','-u',str(WORKER),'--out',str(root)]
    assert owns(argv,root)
    assert not owns(argv,root/'different')
    assert not owns(['python','overnight.py','--out',str(root)],root)
