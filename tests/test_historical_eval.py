import copy
import hashlib
import json
import random
import time
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from frc_rebuilt.rl.cycle_pace import COLLECTION
from frc_rebuilt.rl.score_ppo import CollectionScorePolicy, decide
from scripts.rl.historical_eval import run_one
from scripts.rl.overnight import write_json


@pytest.fixture
def case(tmp_path):
    directory=tmp_path/"run-audit"/"historical_eval"
    directory.mkdir(parents=True)
    out=tmp_path/"run"
    out.mkdir()
    model=CollectionScorePolicy()
    history=[dict(label="0001_train", block=0, kind="train", seed=1)]
    source=out/"0001_train.pt"
    torch.save(dict(architecture=COLLECTION, history=history, origin={}, policy=model.state_dict()),source)
    (directory/"compare.json").write_text(json.dumps(dict(source=source.stem,block=0,
                                          sha256=hashlib.sha256(source.read_bytes()).hexdigest())))
    for i in range(4):
        kind="candidate" if i%2 else "control"
        history.append(dict(block=0,label=f"{i+2:04d}_{kind}",stage="match",assisted=False,kind=kind,
                            trials=2,physics_threads=4,physx_dispatcher=True,seed=100+i//2,
                            pace=COLLECTION if i%2 else "baseline"))
    history[-1]["comparison"]={"accepted":False}
    calls=[]
    def batch(env,c,n,actor,seed,assisted,stage,out,progress):
        calls.append(seed)
        assert not assisted and stage==3 and actor.pace==COLLECTION
        obs=np.full(32,.4,dtype=np.float32)
        for kind in ("return","intent","escape","leave"):
            expected=decide(model,obs,kind,explore=False)[0]
            np.testing.assert_equal(actor(obs,kind)[0],expected)
        torch.rand(1)
        np.random.rand()
        random.random()
        return [NS(result={},path=[],motion=[]) for _ in range(2)],dict(verified=50,shots=51)
    args=dict(out=out,history=history,origin={},env=NS(slots=[0,1]),collector=None,navigator=None,
              dispatcher=True,threads=4,deadline=time.time()+600,batch=batch,write_json=write_json,progress=None)
    return directory, calls, args


def test_replay_uses_matched_seeds_once_and_never_updates_ppo(case):
    folder, calls, args=case
    state=copy.deepcopy(args["history"])
    rng=torch.get_rng_state()
    py=random.getstate()
    num=np.random.get_state()
    assert run_one(**args) and run_one(**args)
    assert not run_one(**args)
    assert calls==[100,101] and args["history"]==state
    assert torch.equal(rng,torch.get_rng_state())
    assert random.getstate()==py
    np.testing.assert_equal(np.random.get_state(),num)
    assert [p.name for p in args["out"].iterdir()]==["0001_train.pt"]
    for row in state[2::2]:
        rec=json.loads((folder/(row["label"]+".json")).read_text())["summary"]
        assert rec["kind"]=="historical_eval" and rec["seed"]==row["seed"]


@pytest.mark.parametrize("reason",["no_marker","unfinished","seeds","deadline","control","fields",
                                    "dispatcher","threads","training_seed","STOP","origin","digest"])
def test_guarded_replay(case,reason):
    folder,calls,args=case
    h=args["history"]
    if reason=="no_marker":(folder/"compare.json").unlink()
    if reason=="unfinished":h[-1].pop("comparison")
    if reason=="seeds":h[1]["seed"]+=1
    if reason=="deadline":args["deadline"]=1
    if reason=="control":h[2]["pace"]="baseline"
    if reason=="fields":args["env"].slots=[0,1,2,3]
    if reason=="dispatcher":args["dispatcher"]=False
    if reason=="threads":args["threads"]=2
    if reason=="training_seed":h.append(dict(seed=100,kind="train",block=1))
    if reason=="STOP":(args["out"]/"STOP").touch()
    if reason=="origin":args["origin"]={"test":1}
    if reason=="digest":(args["out"]/"0001_train.pt").write_bytes(b"bad")
    assert not run_one(**args) and not calls
    assert not list(folder.glob("*.attempt"))


def test_bound_failed_diagnostics(case):
    folder,calls,args=case
    def fail(*a,**kw):
        raise RuntimeError("simulated stall")
    args["batch"]=fail
    for _ in range(2):
        with pytest.raises(RuntimeError,match="simulated stall"):
            run_one(**args)
    assert not run_one(**args)
    assert len(list(folder.glob("*.attempt")))==2


def test_selection_retries_stalled_seed_without_skipping_or_replaying_successes(case):
    folder, calls, args = case
    (folder.parent/"neural_selection.json").write_text(json.dumps({"after_block": 0}))
    for k in range(2):
        (folder/f"0003_candidate.{k}.attempt").touch()
    assert run_one(**args)
    assert calls == [100]
    assert run_one(**args)
    assert calls == [100, 101]
    assert not run_one(**args)
    assert len(list(folder.glob("*.attempt"))) == 4


def test_replay_v4_uses_original_driver_on_v5_seeds_and_isolated_files(case):
    from frc_rebuilt.rl.cycle_pace import RECOVER
    from frc_rebuilt.rl.score_ppo import RecoveryScorePolicy
    folder, calls, args=case
    out=args["out"]
    earlier=RecoveryScorePolicy().eval()
    row=dict(label="0000_train",block=-1,kind="train",pace=RECOVER,seed=0)
    args["history"].insert(0,row)
    # Rebuild the two immutable sources with a common training ancestry.
    old=out/"0000_train.pt"
    torch.save(dict(architecture=RECOVER,history=[row],origin={},policy=earlier.state_dict()),old)
    source=out/"0001_train.pt"
    ck=torch.load(source,weights_only=True)
    ck["history"].insert(0,row)
    torch.save(ck,source)
    (folder/"compare.json").write_text(json.dumps(dict(source=source.stem,block=0,
                                          sha256=hashlib.sha256(source.read_bytes()).hexdigest())))
    extra=folder.parent/"historical_eval_v4"
    extra.mkdir()
    spec=dict(source=old.stem,block=0,sha256=hashlib.sha256(old.read_bytes()).hexdigest())
    (extra/"compare.json").write_text(json.dumps(spec))
    assert run_one(**args) and run_one(**args)
    assert calls==[100,101]
    original={p.name:p.read_bytes() for p in folder.iterdir()}

    def replay(env,collector,navigator,actor,seed,assisted,stage,out,progress):
        assert not assisted and stage==3 and actor.pace==RECOVER
        obs=np.linspace(-1,1,32,dtype=np.float32)
        for kind in ("return","intent","escape","leave","opening"):
            np.testing.assert_equal(actor(obs,kind)[0],decide(earlier,obs,kind,explore=False)[0])
        calls.append(seed)
        return [NS(result={},path=[],motion=[]) for _ in range(2)],dict(verified=47,shots=49)
    args["batch"]=replay
    before=torch.get_rng_state()
    assert run_one(**args) and run_one(**args)
    assert not run_one(**args)
    assert torch.equal(torch.get_rng_state(),before)
    assert calls==[100,101,100,101]
    assert {p.name:p.read_bytes() for p in folder.iterdir()}==original
    for label, seed in [("0003_candidate",100),("0005_candidate",101)]:
        s=json.loads((extra/(label+".json")).read_text())["summary"]
        assert s["pace"]==RECOVER and s["seed"]==seed and s["source"]==old.stem
        assert s["paired_with"]==label and s["sha256"]==spec["sha256"]


def test_reserved_replay_is_skipped_by_trainer_and_exclusive_to_evaluator(case):
    folder,calls,args=case
    (folder/"PARALLEL").touch()
    assert not run_one(**args)
    assert not calls
    assert run_one(**args,parallel=True)
    assert not run_one(**args)
    assert run_one(**args,parallel=True)
    assert calls == [100,101]
    assert not run_one(**args,parallel=True)


def test_side_evaluator_uses_its_own_directory_and_stop(case):
    folder,calls,args=case
    extra=folder.parent/"historical_eval_0001"
    extra.mkdir()
    (extra/"compare.json").write_bytes((folder/"compare.json").read_bytes())
    (extra/"PARALLEL").touch()
    assert run_one(**args,parallel=True)
    assert (extra/"0003_candidate.json").is_file() and not (folder/"0003_candidate.json").exists()
    (args["out"]/"STOP").touch()
    assert not run_one(**args,parallel=True)
    assert calls==[100]


def test_evaluation_only_entrypoint_stops_on_low_memory_or_training_stop(case,monkeypatch):
    from scripts.rl import parallel_eval
    out=case[2]["out"]
    monkeypatch.setattr(parallel_eval,"available_commit_mib",lambda: 3500)
    with pytest.raises(RuntimeError,match="headroom"):
        parallel_eval.check_headroom()
    monkeypatch.setattr(parallel_eval,"available_commit_mib",lambda: 15000)
    parallel_eval.check_headroom()
    assert not parallel_eval.stopped(out,time.time()+60)
    assert parallel_eval.stopped(out,time.time()-60)
    (out/"STOP").touch()
    assert parallel_eval.stopped(out,time.time()+60)
