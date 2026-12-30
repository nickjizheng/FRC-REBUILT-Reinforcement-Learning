"""Compare shooter settings in one shared, official-layout Isaac AUTO field.

Run from the simulator project with the Isaac Python and a fresh output folder.
Profiles are a JSON array of ShotProfile argument objects. Use null as a
control retaining the standard shooter on the selected material. Each seed
runs all profiles in rotating order, with an independent three-robot reset.
For a route comparison, supply a single motor profile and --routes with a
JSON object mapping names to waypoint changes, including one empty control.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from frc_rebuilt.rl.auxiliary_memory import check_commit
from frc_rebuilt.rl.match_contacts import PRESS_STIFFNESS
from scripts.rl import overnight, team_opening, test_alliance_opening, verify_alliance_opening

REFERENCE = ROOT / "runs/team_reference"


def parse_profiles(value):
    text = value if value.lstrip().startswith("[") else Path(value).read_text(encoding="utf-8-sig")
    profiles = json.loads(text)
    if (not isinstance(profiles, list) or not profiles or
            any(p is not None and not isinstance(p, dict) for p in profiles)):
        raise ValueError("Use a nonempty JSON list of shot profile dictionaries or null")
    json.dumps(profiles, allow_nan=False)
    return profiles


def schedule(seeds, profiles):
    for offset, seed in enumerate(seeds):
        for i in range(len(profiles)):
            yield seed, (i + offset) % len(profiles)


def route_variants(opening, overrides):
    """Vary existing path numbers only, keeping the controller and rules pinned."""
    base = opening["params"]
    if (not isinstance(overrides, dict) or len(overrides) < 2
            or sum(delta == {} for delta in overrides.values()) != 1):
        raise ValueError("Supply a control and at least one alternative route")
    result = {}
    for name, delta in overrides.items():
        if (not name.strip() or not isinstance(delta, dict)
                or any(type(base.get(k)) not in (int, float)
                       or type(v) not in (int, float) or not np.isfinite(v)
                       for k, v in delta.items())):
            raise ValueError("Expected named changes to numeric route parameters")
        params = {**base, **delta}
        if params in result.values():
            raise ValueError("Duplicate route")
        team_opening.preflight(dict(opening, params=params))
        result[name] = params
    return result


def prepare(args):
    ref, out = args.reference.resolve(), args.out.resolve()
    audit = out.with_name(out.name + "-audit")
    if out == ref or ref in out.parents or out.exists() or audit.exists():
        raise ValueError("Use fresh AUTO and audit paths outside the training folder")
    if json.loads((ref/"match_repairs.json").read_bytes()) != {"version": 1, "template": "v10"}:
        raise ValueError("Expected original v10 geometry in the reference")
    args.opening = team_opening.profile_for(ref, 99)
    if args.opening is None:
        raise ValueError("Missing pinned training opening")
    team_opening.preflight(args.opening)
    if getattr(args, "routes", None) is not None:
        if len(args.profiles) != 1:
            raise ValueError("Use one fixed shooter profile for all routes")
        args.variants = route_variants(args.opening, json.loads(args.routes.read_bytes()))
    args.out, args.num_envs = out, 3
    out.mkdir(parents=True)
    (audit/"full_physics").mkdir(parents=True)
    for name in ("cycle_plan.json", "USE_PHYSX_DISPATCHER"):
        if (ref/name).is_file():
            shutil.copyfile(ref/name, out/name)
    overnight.write_json(out/"match_repairs.json", {"version": 1, "template": args.version})
    overnight.write_json(out/"fixture.json", dict(reference=str(ref), opening=args.opening,
                                                 seeds=args.seeds, profiles=args.profiles,
                                                 routes=getattr(args, "variants", None)))


def bursts(frames):
    """10 Hz active launch windows, including internal gaps, plus credited goals through grace."""
    result = []
    for robot in range(3):
        f = frames[:231, robot]
        requests = np.flatnonzero(f["action"][:200, 5] > .25)
        launches = np.flatnonzero(np.diff(f["shots"]) > 0) + 1
        arrivals = np.flatnonzero(np.diff(f["goals"]) > 0) + 1
        if launches.size and (not requests.size or launches[0] <= requests[0]):
            raise ValueError("Uncommanded early launch")
        shots, goals = int(f["shots"][200]), int(f["goals"][230])
        last = int(launches[-1]) if launches.size else None
        first = int(launches[0]) if launches.size else None
        duration = (last-first+1)/10 if launches.size else None
        result.append(dict(
            peak=int(f["load"][:201].max()), at20=int(f["load"][200]),
            net_pickup=shots+int(f["load"][200])-int(f["load"][0]),
            shots=shots, goals=goals, accuracy=goals/shots if shots else None,
            first_shot_s=first/10 if launches.size else None,
            last_shot_s=last/10 if launches.size else None,
            last_goal_s=int(arrivals[-1])/10 if arrivals.size else None,
            request_to_last_s=(last-int(requests[0]))/10 if launches.size else None,
            burst_shots_s=shots/duration if duration else None,
            burst_goals_s=goals/duration if duration else None,
        ))
    return result


def run(args, env, progress):
    from frc_rebuilt.compressed_shot import ShotProfile

    material = env.stage.GetPrimAtPath("/World/envs/env_0/PhysicsMaterials/FuelFoam")
    expected = 40000. if args.version == "v10" else args.contact_contract.get("foam_n_per_m", PRESS_STIFFNESS)
    if (not env.shared_field or env.cfg.press_foam != (args.version != "v10") or env.cfg.large_hopper
            or args.contact_contract["template"] != args.version
            or material.GetAttribute("physxMaterial:compliantContactStiffness").Get() != expected
            or ("foam_damping" in args.contact_contract and
                material.GetAttribute("physxMaterial:compliantContactDamping").Get() != args.contact_contract["foam_damping"])
            or args.physx_dispatcher != (args.out/"USE_PHYSX_DISPATCHER").is_file()
            or len(env.slots) != 3 or len(env.cameras) != 12 or env.fuel_per_env != 504):
        raise RuntimeError("Wrong compression, geometry, dispatcher or shared field")

    summaries = []
    routes = getattr(args, "variants", {})
    for number, (seed, candidate) in enumerate(schedule(args.seeds, routes or args.profiles), 1):
        profile_id = 0 if routes else candidate
        route = tuple(routes)[candidate] if routes else None
        profile = args.profiles[profile_id]
        for slot in env.slots:
            c = slot.controller
            if c.large_hopper or c.score_roller_scale != 1. or not hasattr(c, "compressed_shot"):
                raise RuntimeError("Unexpected shooter or hopper configuration")
            c.compressed_shot = ShotProfile(**profile) if profile is not None else None

        def checked_progress():
            progress()
            for s in env.slots:
                current = s.controller.compressed_shot
                if (asdict(current) if current is not None else None) != profile:
                    raise RuntimeError("Shot profile changed after reset")

        job = dict(seed=seed, params=routes[route] if routes else args.opening["params"], profile_id=profile_id,
                   profile=profile, contact_contract=args.contact_contract)
        if routes:
            job["route"] = route
        test_alliance_opening.trial(args, env, number, job, checked_progress)
        proof = verify_alliance_opening.verify(args.out, number)
        if proof["controller"] != args.opening["controller_sha256"] or not proof["planned"]:
            raise RuntimeError("AUTO controller or plan changed")
        cap = json.loads((args.out/f"{number:04}_capture.json").read_bytes())
        frames = np.load(cap["archive"], mmap_mode="r", allow_pickle=False)
        bots = bursts(frames)
        shots, goals = proof["sent"], proof["score23"]
        row = dict(index=number, seed=seed, profile_id=profile_id, profile=profile,
                   shots=shots, score20=proof["score20"], score23=goals,
                   accuracy=goals/shots if shots else None, robots=bots,
                   gap_m=proof["clearance"]["gap_m"], contact_contract=args.contact_contract)
        if routes:
            if proof["params"] != routes[route] or proof["seed"] != seed:
                raise RuntimeError("Route or seed changed during trial")
            row.update(route=route, by_robot=proof["robot"], milestones=proof["route"],
                       field_gap_m=proof["field_gap_m"])
        overnight.write_json(args.out/f"{number:04}_proof.json", proof)
        summaries.append(row)
        overnight.write_json(args.out/"results.json", summaries)
        print("COMPRESSION_VERIFIED", json.dumps(row), flush=True)
    print("COMPRESSION_COMPLETE", len(summaries), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--version", choices=("v10","v12","v13","v14","v15"), default="v12")
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--profiles", required=True, help="JSON array or path to a JSON file")
    parser.add_argument("--routes", type=Path, help="Named route overrides for a fixed profile")
    parser.add_argument("--seeds", type=int, nargs="+", default=[10000])
    args = parser.parse_args()
    if min(args.seeds) < 0:
        parser.error("Seeds must be nonnegative")
    from frc_rebuilt.compressed_shot import ShotProfile
    args.profiles = [asdict(ShotProfile(**p)) if p is not None else None
                     for p in parse_profiles(args.profiles)]
    check_commit(starting=True, assessment_fields=3)
    prepare(args)
    overnight.simulate(args, run, shared_field=True)


if __name__ == "__main__":
    main()
