"""Prepare an isolated, CPU-only continuation from the preserved V5 checkpoint 80."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from frc_rebuilt.rl.cycle_pace import COLLECTION, Experiment
from frc_rebuilt.rl.match_contacts import GUARDED_TEMPLATE, configure
from scripts.rl import match_manifest as manifest
from scripts.rl.train_spatial import TEMPLATE

SOURCE = ROOT / "runs/overnight"
REFERENCE = "0080_train"
BASELINE = "0068_train"
SEED_OFFSET = 100000
# This is the completed v8 learner, before either side of its comparison.
# Its original 88 rows must remain byte-for-byte attributable to that snapshot.
ROLLOVER_SHA256 = "34dc34b4d9c4505deaaabbcff5b76176f6fe1294216024498d52e0d536981a28"
OVERLAYS = {"v9": "fuel_skirt_retry_v1", "v10": "fuel_skirt_retry_clearance_v1"}


def reference():
    return dict(source=REFERENCE, sha256=manifest.SOURCES[REFERENCE])


def rollover_branch():
    return dict(reference=dict(source="0088_train", sha256=ROLLOVER_SHA256),
                seed_offset=SEED_OFFSET, serial=88)


def _validate_overlay(args, ck, contract):
    from scripts.rl import neural_selection, overnight

    expected = rollover_branch()
    history = ck["history"]
    template = contract["template"]
    if (contract != dict(version=1, template=template, sha256=GUARDED_TEMPLATE[1],
                         overlay=OVERLAYS[template])
            or ck["match_branch"] != expected or len(history) < 88
            or args.seed != ck["origin"]["seed"] or args.train_batches != 8):
        raise ValueError("Invalid overlay handoff")
    # This checks the immutable checkpoint digest and the entire inherited
    # prefix, even when resuming after one or more overlay updates.
    parent = neural_selection.frozen(args.out, expected["reference"], history, ck["origin"])
    if (parent["contact_contract"] != dict(version=1, template="v8", sha256=GUARDED_TEMPLATE[1])
            or len(parent["history"]) != 88
            or any(row.get("contact_contract") != contract for row in history[88:])):
        raise ValueError("Overlay checkpoint ancestry changed")
    # Before the verdict, only evaluation bookkeeping may advance. A reset
    # cursor here would silently train over the selected comparison.
    completed = len(history) - 88
    if completed < 4:
        expected_plan = dict(parent["plan"], serial=len(history), cursor=8+completed,
                             eval_fields=2 if completed else 0)
        if ck["plan"] != expected_plan:
            raise ValueError("Unexpected overlay comparison position")
    pair = dict(reference=reference(), candidate=expected["reference"])
    for i, row in enumerate(history[88:92]):
        if (row.get("neural_pair") != pair or row.get("kind") != ("control", "candidate")[i%2]
                or row.get("seed") != overnight.checks(3, 7)[i//2]):
            raise ValueError("Invalid overlay validation pair")


def _check_settings(origin, blocks, num_envs, threads, dispatcher, credit, experiment):
    if (num_envs != 2 or threads != 4 or not dispatcher or credit != "trip_v1"
            or experiment.challenger != COLLECTION or experiment.physics_threads != 4
            or origin["seed"] + SEED_OFFSET + blocks * origin["train_batches"] >= 271000):
        raise ValueError("Unexpected repaired match settings or overlapping validation seeds")
    for name, digest in manifest.DEPENDENCIES.items():
        manifest.check_digest(Path(origin[name]), digest)


def validate_resume(args, ck, credit, experiment):
    """Reject a changed scene, old snapshot, missing pin or altered reference."""
    contract = getattr(args, "contact_contract", None)
    branch = ck.get("match_branch")
    if contract != ck.get("contact_contract") or not contract or not branch:
        raise ValueError("Missing or changed repaired match contract")
    if (ck["architecture"] != COLLECTION or ck["plan"]["stage"] != 3
            or ck["plan"]["serial"] != len(ck["history"]) or len(ck["history"]) < 80
            or ck["history"][79]["label"] != REFERENCE):
        raise ValueError("Repaired match checkpoint ancestry changed")
    if contract.get("template") in OVERLAYS:
        _validate_overlay(args, ck, contract)
    elif (branch != dict(reference=reference(), seed_offset=SEED_OFFSET, serial=80)
          or any(row.get("contact_contract") != contract for row in ck["history"][80:])):
        raise ValueError("Repaired match checkpoint ancestry changed")
    _check_settings(ck["origin"], args.blocks, args.num_envs, args.physics_threads,
                    args.physx_dispatcher, credit, experiment)
    for label in (BASELINE, REFERENCE):
        manifest.check_digest(args.out / (label + ".pt"), manifest.SOURCES[label])
    return branch


def launch_settings(out, origin, blocks):
    config = dict(out=str(out), collector=origin["collector"], navigator=origin["navigator"],
                  num_envs=2, seed=origin["seed"], blocks=blocks, train_batches=origin["train_batches"])
    args = ["--out", str(out), "--num-envs", "2", "--"]
    for name in ("collector", "navigator", "seed", "blocks", "train_batches"):
        args.extend(["--" + name.replace("_", "-"), str(config[name])])
    return config, args


def bootstrap(source, out, template, *, blocks=12, end_epoch=0):
    """Copy only verified source files. Never launch Kit or modify the original run."""
    import torch
    from scripts.rl import neural_selection, unified_trial

    source, out = source.resolve(), out.resolve()
    if (out == source or source in out.parents or out.exists()
            or out.with_name(out.name + "-audit").exists()):
        raise ValueError("Use a new, isolated output directory outside the original run")
    if template not in ("v6", "v7", "v8") or blocks <= 7 or end_epoch < 0:
        raise ValueError("Invalid template, block limit or deadline")
    data = (source / (REFERENCE + ".pt")).read_bytes()
    if hashlib.sha256(data).hexdigest() != reference()["sha256"]:
        raise ValueError("Unexpected source checkpoint")
    ck = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    origin, plan, history = ck["origin"], ck["plan"], ck["history"]
    if (ck["architecture"] != COLLECTION or unified_trial.has_unified(ck["policy"])
            or plan["stage"] != 3 or plan["block"] != 6 or plan["eval_fields"]
            or plan["cursor"] != origin["train_batches"] or plan["serial"] != 80
            or len(history) != 80 or history[-1]["label"] != REFERENCE):
        raise ValueError("Expected the preserved end of the V5 training block")
    unified_trial.restore(ck, restore_rng=False)  # Strict model and Adam validation only.
    neural_selection.frozen(source, dict(source=BASELINE, sha256=manifest.SOURCES[BASELINE]),
                            history, origin)
    experiment = Experiment(COLLECTION, 4, end_epoch)
    _check_settings(origin, blocks, 2, 4, True, "trip_v1", experiment)
    out.mkdir(parents=True, exist_ok=False)
    write = manifest.write_json
    for label in (BASELINE, REFERENCE):
        file = label + ".pt"
        shutil.copyfile(source / file, out / file)
        manifest.check_digest(out / file, manifest.SOURCES[label])
    write(out / "match_repairs.json", dict(version=1, template=template))
    ck["contact_contract"] = configure(out, SimpleNamespace(template_usd=str(TEMPLATE)))
    ck["match_branch"] = dict(reference=reference(), seed_offset=SEED_OFFSET, serial=80)
    # Keep the exact 80-row prefix for frozen() and preserve optimizer, RNG and
    # release champion. Skip the old validation, without fabricating a verdict.
    plan.update(block=7, cursor=0, eval_fields=0)
    write(out / "cycle_plan.json", vars(experiment))
    (out / "USE_PHYSX_DISPATCHER").touch()
    (out / "recovery_credit.txt").write_text("trip_v1\n", encoding="utf8")
    config, args = launch_settings(out, origin, blocks)
    write(out / "config.json", config)
    write(out / "supervisor_args.json", args)
    write(out / "branch.json", dict(**ck["match_branch"], source_run=str(source),
          first_seed=origin["seed"] + SEED_OFFSET + plan["updates"],
          contact_contract=ck["contact_contract"], dependencies=manifest.DEPENDENCIES))
    (out / "metrics.jsonl").write_text("".join(json.dumps(r, allow_nan=False) + "\n"
                                              for r in history), encoding="utf8")
    torch.save(ck, out / "bootstrap.pt")
    shutil.copyfile(out / "bootstrap.pt", out / "latest.pt")
    return args


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--template", required=True, choices=("v6", "v7", "v8"))
    parser.add_argument("--blocks", type=int, default=12, help="Absolute block limit, starting at 7")
    parser.add_argument("--end-epoch", type=int, default=0)
    args = parser.parse_args()
    print(json.dumps(bootstrap(args.source, args.out, args.template, blocks=args.blocks,
                               end_epoch=args.end_epoch)))


if __name__ == "__main__":
    main()
