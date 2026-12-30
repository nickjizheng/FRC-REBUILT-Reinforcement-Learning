"""Construct and check three independent CPU policies without starting a match.

Run from the repo root with Python and CPU PyTorch. The selected checkpoint
bank is only read. The CLI emits a JSON report and writes no model files.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from frc_rebuilt.competition_robot import CAMERA_RIG_REVISION, PHYSICS_CONTRACT
from frc_rebuilt.rl.checkpoint_v2 import initialize_policy_only
from frc_rebuilt.rl.drqv2 import DrQConfig, DrQV2Agent
from frc_rebuilt.rl.policy_v2 import (
    LEGACY_PROPRIO_DIM, V2_PROPRIO_DIM, check_camera_transfer, validate_composite_metadata,
)


PREFIX = "stageC_highest_1163753_96dffb4.pt"
SUFFIX = "stageD_fsg9_3230_promoted_62bef28.pt"
ROLES = ("left", "middle", "right")


@dataclass(frozen=True)
class RolePolicy:
    agent: DrQV2Agent
    generator: torch.Generator
    mirror_x: bool


def _verified_load(path: Path, expected: str) -> dict:
    with path.open("rb") as handle:
        actual = hashlib.file_digest(handle, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch for {path.name}")
        handle.seek(0)
        return torch.load(handle, map_location="cpu", weights_only=True)


def initialize_alliance(
    model_dir: Path = PROJECT_ROOT / "models", seed: int = 2026,
    *, allow_camera_rig_migration: bool = False,
) -> tuple[DrQV2Agent, dict[str, RolePolicy], dict]:
    """Return a fixed opener and role-specific suffix agents for canonical inputs.

    The simulator must supply each robot's own sensor data. The left role's
    mirror_x describes its environment adapter, not a second reflection here.
    """
    with (model_dir / "SELECTED_MODELS.tsv").open(encoding="utf-8") as handle:
        hashes = {row["filename"]: row["sha256"] for row in csv.DictReader(handle, delimiter="\t")}
    suffix = _verified_load(model_dir / "selected" / SUFFIX, hashes[SUFFIX])
    metadata = validate_composite_metadata(suffix["stagec_v2"], hashes[PREFIX])
    source_rig = check_camera_transfer(
        metadata, CAMERA_RIG_REVISION, allow_migration=allow_camera_rig_migration
    )
    opener = _verified_load(model_dir / "selected" / PREFIX, hashes[PREFIX])
    roles = {}
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        prefix = DrQV2Agent(DrQConfig(device="cpu", proprio_dim=LEGACY_PROPRIO_DIM))
        initialize_policy_only(prefix, opener, source_proprio_dim=LEGACY_PROPRIO_DIM)
        prefix.encoder.eval().requires_grad_(False)
        prefix.actor.eval().requires_grad_(False)
        for index, role in enumerate(ROLES):
            # Independent initial critic and exploration streams. Identical
            # actor weights preserve the source on identical canonical input.
            torch.random.default_generator.manual_seed(seed + 2 * index + 1)
            agent = DrQV2Agent(DrQConfig(
                device="cpu", proprio_dim=V2_PROPRIO_DIM,
                stddev_start=float(metadata["stddev_end"]),
            ))
            initialize_policy_only(agent, suffix, source_proprio_dim=V2_PROPRIO_DIM)
            generator = torch.Generator().manual_seed(seed + 2 * index + 2)
            roles[role] = RolePolicy(agent, generator, mirror_x=role == "left")
    report = {
        "prefix_sha256": hashes[PREFIX], "suffix_sha256": hashes[SUFFIX],
        "source_physics": metadata.get("physics_contract", "unversioned"),
        "target_physics": PHYSICS_CONTRACT,
        "source_camera_rig": source_rig, "camera_rig": CAMERA_RIG_REVISION, "seed": seed,
        "roles": {
            name: {"mirror_x": role.mirror_x, "exploration_seed": role.generator.initial_seed()}
            for name, role in roles.items()
        },
    }
    return prefix, roles, report


def check_initialization(prefix: DrQV2Agent, roles: dict[str, RolePolicy]) -> None:
    """Test canonical observations, per-role ownership and fresh optimizer state."""
    if set(roles) != set(ROLES) or not roles["left"].mirror_x or any(
        roles[k].mirror_x for k in ("middle", "right")
    ):
        raise ValueError("unexpected roles or mirror settings")
    if len({role.generator.initial_seed() for role in roles.values()}) != len(ROLES):
        raise ValueError("role exploration seeds must be independent")
    frames = np.random.default_rng(0).integers(0, 256, (1, 9, 90, 160), dtype=np.uint8)
    pro = np.zeros((1, V2_PROPRIO_DIM), np.float32)
    pro[0, 12] = pro[0, 23] = 1.0
    prefix.act(frames, pro[:, :LEGACY_PROPRIO_DIM], explore=False)
    parameters = set()
    reference = None
    for role in roles.values():
        agent = role.agent
        for module in (agent.encoder, agent.actor, agent.critic, agent.critic_target):
            for param in module.parameters():
                if param.data_ptr() in parameters:
                    raise ValueError("roles share writable parameters")
                parameters.add(param.data_ptr())
        if agent.train_steps or any(
            opt.state for opt in (agent.actor_opt, agent.encoder_opt, agent.critic_opt)
        ):
            raise ValueError("inherited optimizer state or schedule")
        if not agent.weights_finite():
            raise ValueError("non-finite initial weights")
        mean = agent.act(frames, pro, explore=False)
        if reference is None:
            reference = mean
        np.testing.assert_array_equal(mean, reference)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--allow-camera-rig-migration", action="store_true")
    args = parser.parse_args()
    prefix, roles, report = initialize_alliance(
        seed=args.seed, allow_camera_rig_migration=args.allow_camera_rig_migration
    )
    check_initialization(prefix, roles)
    print(json.dumps({**report, "cpu_checks": "passed"}, indent=2))


if __name__ == "__main__":
    main()
