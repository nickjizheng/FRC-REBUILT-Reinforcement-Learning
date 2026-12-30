"""Prepare a new overlay run from the published v8 learner at 88.

Use the immutable training snapshot. The live parent's latest.pt may already
contain part or all of the v8 comparison, which must never count toward this run.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]

from scripts.rl import neural_selection, overnight, resume_match as rm, unified_trial

SOURCE = ROOT / "runs/match_guard"


def _settings(folder, contract, origin):
    config, argv = rm.launch_settings(folder, origin, 12)
    args = SimpleNamespace(**config, contact_contract=contract, physics_threads=4, physx_dispatcher=True)
    args.out = folder
    return config, argv, args


def _parent(source):
    import torch

    file = source/"0088_train.pt"
    rm.manifest.check_digest(file, rm.ROLLOVER_SHA256)
    ck = torch.load(file, map_location="cpu", weights_only=True)
    plan, history, origin = ck["plan"], ck["history"], ck["origin"]
    if (plan["serial"] != 88 or plan["block"] != 7 or plan["cursor"] != 8 or plan["eval_fields"]
            or origin["train_batches"] != 8 or history[-1]["label"] != "0088_train"
            or history[-1]["kind"] != "train"):
        raise ValueError("Expected the pre-validation v8 snapshot at 88")
    contract = rm.configure(source, SimpleNamespace(template_usd=str(rm.TEMPLATE)))
    config, argv, args = _settings(source, contract, origin)
    experiment = rm.Experiment.read(source)
    def read(name):
        return json.loads((source/name).read_bytes())
    if (contract != dict(version=1, template="v8", sha256=rm.GUARDED_TEMPLATE[1])
            or read("config.json") != config or read("supervisor_args.json") != argv
            or read("branch.json")["contact_contract"] != contract
            or not (source/"USE_PHYSX_DISPATCHER").is_file()
            or experiment != rm.Experiment(rm.COLLECTION, 4, 0)):
        raise ValueError("Unexpected source configuration")
    credit = overnight.recovery_credit_mode(source, history)
    rm.validate_resume(args, ck, credit, experiment)
    metrics = (source/"metrics.jsonl").read_bytes().splitlines()
    if [json.loads(line) for line in metrics[:88]] != history:
        raise ValueError("The 88-row source ledger has not been committed")
    return ck


def rollover(source, out, *, template="v9"):
    """Verify the ledger, original Adam groups and both frozen sides before publication."""
    import torch

    source, out = source.resolve(), out.resolve()
    if template not in rm.OVERLAYS:
        raise ValueError("Unsupported overlay template")
    if (out.exists() or source in out.parents or out.with_name(out.name+"-audit").exists()):
        raise ValueError("Use a new, isolated output directory outside the original run")
    ck = _parent(source)
    origin, history, plan = ck["origin"], ck["history"], ck["plan"]
    model, _ = unified_trial.restore(ck, restore_rng=False)
    branch = rm.rollover_branch()
    out.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(prefix="rollover-", dir=out.parent) as temp:
        stage = Path(temp)/out.name
        stage.mkdir()
        for i, row in enumerate(history, 1):
            label = row["label"]
            replay = source/(label+".json")
            if i > 80 or replay.is_file():
                if json.loads(replay.read_bytes())["summary"] != row:
                    raise ValueError(f"Replay summary mismatch for {label}")
                shutil.copyfile(replay, stage/replay.name)
            if i in (68, 80) or i > 80:
                shutil.copyfile(source/(label+".pt"), stage/(label+".pt"))
        write = rm.manifest.write_json
        write(stage/"match_repairs.json", dict(version=1, template=template))
        contract = rm.configure(stage, SimpleNamespace(template_usd=str(rm.TEMPLATE)))
        if contract.get("template") != template:
            raise ValueError("Overlay template mismatch")
        ck.update(contact_contract=contract, match_branch=branch)
        for name in ("cycle_plan.json", "recovery_credit.txt", "USE_PHYSX_DISPATCHER"):
            shutil.copyfile(source/name, stage/name)
        config, argv, args = _settings(out, contract, origin)
        write(stage/"config.json", config)
        write(stage/"supervisor_args.json", argv)
        write(stage/"branch.json", dict(**branch, source_run=str(source), pending_validation=True,
              first_seed=overnight.checks(plan["stage"], plan["block"])[0],
              first_train_seed=origin["seed"]+branch["seed_offset"]+plan["updates"],
              contact_contract=contract, dependencies=rm.manifest.DEPENDENCIES))
        (stage/"metrics.jsonl").write_text("".join(json.dumps(row, allow_nan=False)+"\n"
                                                   for row in history), encoding="utf8")
        args.out = stage
        rm.validate_resume(args, ck, overnight.recovery_credit_mode(stage, history), rm.Experiment.read(stage))
        pair, _ = neural_selection.evaluation_pair(stage, history, 0, origin, model)
        if pair != dict(reference=rm.reference(), candidate=branch["reference"]):
            raise ValueError("Expected the matched comparison of 80 and 88")
        torch.save(ck, stage/"bootstrap.pt")
        shutil.copyfile(stage/"bootstrap.pt", stage/"latest.pt")
        (stage/"tmp").mkdir()
        stage.rename(out)
    return argv


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--template", choices=tuple(rm.OVERLAYS), default="v9")
    args = parser.parse_args()
    print(json.dumps(rollover(args.source, args.out, template=args.template)))
