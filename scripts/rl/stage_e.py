"""Portable Stage E inference. Scores come from live HUB triggers, never a target.

    python scripts/rl/stage_e.py check --models stage-e-models.npz
    python scripts/rl/stage_e.py play --models stage-e-models.npz --out runs/stage-e-demo

Use the release replay for the exact recorded match. A new simulation may
diverge even if it starts from the same seed. This entry point never updates
the published networks and has no access to recorded trajectories.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
PROFILE = ROOT / "examples/stage_e"
MANIFEST = ROOT / "results/stage_e/models.json"


def verify_file(path, expected):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"Unexpected SHA-256 for {path.name}")


def load_models(path, info):
    import torch
    from scripts.rl.unified_trial import inference
    from frc_rebuilt.rl import team_play
    from frc_rebuilt.rl.return_ppo import ReturnPolicy
    from frc_rebuilt.rl.spatial_model import SpatialPolicy
    from frc_rebuilt.rl.team_ppo import TeamPolicy

    verify_file(path, info["sha256"])
    if info["team_width"] != team_play.WIDTH:
        raise ValueError("The coordinator input contract has changed")
    weights = {name: {} for name in info["models"]}
    with np.load(path, allow_pickle=False) as archive:
        for name in archive.files:
            role, key = name.split(".", 1)
            tensor = torch.from_numpy(archive[name])
            if not torch.isfinite(tensor).all():
                raise ValueError(f"Non-finite tensor {name}")
            weights[role][key] = tensor
    models = dict(collector=SpatialPolicy(), navigator=ReturnPolicy(),
                  solo=inference(weights["solo"]), harvestfast=TeamPolicy(team_play.WIDTH))
    for role, model in models.items():
        model.load_state_dict(weights[role], strict=True)
        model.eval().requires_grad_(False)
    return models


def check(models):
    import torch
    from frc_rebuilt.rl import team_play

    with torch.inference_mode():
        collector = models["collector"]
        p = torch.zeros(3, 30)
        p[:, 3] = 1.
        frames = torch.zeros(3, 5, 160, 160, dtype=torch.uint8)
        memory = collector.initial_memory(3, "cpu")
        outputs = collector(frames, p, memory)
        state = np.zeros((3, team_play.WIDTH), np.float32)
        state[:, 0] = [.41, -.41, 0.]
        sample = models["harvestfast"].act(state, explore=False, mask=np.ones((3, 4), bool))
        if (not all(torch.isfinite(t).all() for t in outputs)
                or sample.drive.shape != (3, 3) or not np.isfinite(sample.drive).all()):
            raise ValueError("Inference check failed")
    return {role: sum(p.numel() for p in model.parameters()) for role, model in models.items()}


def prepare(out, profile=PROFILE):
    """Create a fresh match with the archived AUTO route and mechanical settings."""
    from scripts.rl import team_opening
    config = json.loads((profile / "match.json").read_bytes())
    audit = out.with_name(out.name + "-audit")
    if out.exists() or audit.exists():
        raise FileExistsError("Choose a new output directory and audit directory")
    out.mkdir(parents=True)
    (audit / "full_physics").mkdir(parents=True)
    for name, record in config.items():
        if not name.isidentifier():
            raise ValueError("Invalid setting name")
        (out / (name + ".json")).write_text(json.dumps(record), encoding="utf-8")
    shutil.copyfile(profile / "validated_auto.json", out / "validated_auto.json")
    (out / "USE_PHYSX_DISPATCHER").touch()
    opening = team_opening.profile_for(out, 229)
    team_opening.preflight(opening)
    return config


def play(args, env, progress):
    import torch
    from scripts.rl import train_team, team_opening, match_diagnostic
    from frc_rebuilt.competition_robot import KEYBOARD_TRANSLATION_SCALE
    from frc_rebuilt.rl import team_tempo

    torch.set_num_threads(2)
    models = load_models(args.models, args.manifest)
    solo = models["solo"]
    prior = match_diagnostic.actor_for(solo, False, args.manifest["turn_recovery"])
    prior.sweep_exit = args.manifest["sweep_exit"]
    contact = args.contact_contract
    if contact != args.manifest["contact_contract"]:
        raise ValueError("The release requires the verified v15 contact setup")
    index = args.manifest["evaluation_index"]
    args.layout_plan = train_team.layout_plan(args.out, index)
    args.tempo = team_tempo.profile_for(args.out, index)
    args.opening = team_opening.profile_for(args.out, index)
    args.rollout_only = True
    args.value_fit = True
    args.weight_edit = {"arm": "harvestfast228", "bundle_sha256": args.manifest["sha256"]}
    # Apply the same profile validators as the training worker. These are
    # fixed settings for the published checkpoint, independent of the seed.
    sender = args.config["team_sender_0227"]
    params = args.config["team_collection"]
    saved = dict(contact_contract=contact, sender=sender, collection_plan=params)
    args.hopper_record = train_team.hopper_record(None, contact, index, saved, solo)
    args.hopper_record.update(train_team.apply_sender(sender, contact, index, saved, env))
    plan = train_team.collection_plan(args.out, contact, index, saved, solo)
    args.hopper_record.update(collection_plan=plan, fullness_capacity=float(solo.fullness.capacity))
    for slot in env.slots:
        slot.controller.keyboard_translation_scale = KEYBOARD_TRANSLATION_SCALE
    result, _ = train_team.rollout(args, env, index, models["harvestfast"], solo, prior,
                                   models["collector"].to("cuda"), models["navigator"], progress)
    if result["team_score"] != result["sensor"] or result["team_score"] != sum(result["verified"]):
        raise RuntimeError("Scoring ledgers disagree")
    train_team.save_frozen_match(args.out, result)
    print("STAGE_E_MATCH_OK", result["team_score"], result["verified"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("check", "play"):
        parser = sub.add_parser(name)
        parser.add_argument("--models", type=Path, required=True)
        if name == "play":
            parser.add_argument("--out", type=Path, required=True)
            parser.add_argument("--seed", type=int, default=10346)
    args = p.parse_args()
    args.manifest = json.loads(MANIFEST.read_bytes())
    args.models = args.models.resolve()
    if args.command == "check":
        print("STAGE_E_MODELS_OK", check(load_models(args.models, args.manifest)))
        return

    from scripts.rl import overnight
    from frc_rebuilt.rl import match_guards
    from frc_rebuilt.rl.auxiliary_memory import check_commit

    if args.seed < 0:
        p.error("The match seed must be nonnegative")
    verify_file(args.models, args.manifest["sha256"])
    args.evaluation_seed = args.seed
    args.out = args.out.resolve()
    args.num_envs = 3
    check_commit(starting=True, assessment_fields=3)
    args.config = prepare(args.out)
    with match_guards.team_session():
        overnight.simulate(args, play, shared_field=True)


if __name__ == "__main__":
    main()
