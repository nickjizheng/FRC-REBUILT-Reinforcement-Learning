"""One optional two-field evaluator, isolated from training and checkpoint writes."""
from pathlib import Path
import argparse
import json
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/"src"))

from scripts.rl import historical_eval, overnight
from scripts.rl.overnight_watch import exclusive
from frc_rebuilt.rl.auxiliary_memory import available_commit_mib, check_commit
from frc_rebuilt.rl.cycle_pace import Experiment


def stopped(out, deadline):
    return (bool(deadline and time.time() >= deadline)
            or any((out/name).exists() for name in ("STOP","COMPLETE","DAY_COMPLETE")))


def check_headroom():
    free = available_commit_mib()
    if free is not None and free < 4096:
        raise RuntimeError(f"Low memory headroom for optional evaluation ({free} MiB)")


def evaluate(args, env, progress):
    import torch
    from scripts.rl.train_recovery import load_drivers
    torch.manual_seed(args.seed)
    torch.set_num_threads(3)
    collector,navigator,origin = load_drivers(args)
    collector.to("cuda")
    origin.pop("recovery_version",None)
    origin.update(version="score_v1",seed=args.seed,train_batches=args.train_batches)

    def pulse():
        check_headroom()
        progress()

    print("EVALUATION_ONLY", env.fuel_per_env, len(env.cameras), flush=True)
    while not stopped(args.out,args.deadline):
        check_headroom()
        history=list(map(json.loads,(args.out/"metrics.jsonl").read_text(encoding="utf8").splitlines()))
        ran = historical_eval.run_one(args.out, history, origin, env, collector, navigator,
                                      args.physx_dispatcher, args.physics_threads, args.deadline,
                                      overnight.batch, overnight.write_json, pulse, parallel=True)
        if not ran:
            break
    print("EVALUATION_FINISHED",flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    args.out=args.out.resolve(strict=True)
    args.deadline=Experiment.read(args.out).end_epoch
    if stopped(args.out,args.deadline):
        return
    config=json.loads((args.out/"config.json").read_text(encoding="utf8"))
    args.collector=Path(config["collector"])
    args.navigator=Path(config["navigator"])
    args.seed=config["seed"]
    args.train_batches=config["train_batches"]
    args.num_envs=2
    lock_dir=args.out.with_name(args.out.name+"-audit")/"parallel_eval"
    lock_dir.mkdir(exist_ok=True)
    with exclusive(lock_dir):
        check_commit(starting=True,assessment_fields=args.num_envs)
        if not stopped(args.out,args.deadline):
            overnight.simulate(args,evaluate)


if __name__=="__main__":
    main()
