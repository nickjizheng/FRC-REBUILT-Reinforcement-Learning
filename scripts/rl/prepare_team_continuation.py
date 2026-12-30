"""Stage a bounded, official-field continuation from a verified local evaluation.

Run with python -m scripts.rl.prepare_team_continuation. Training is separate.
The simulator must start a new worker at each eight-game sender boundary.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

from scripts.rl import team_fallback


def _save(path, obj):
    with path.open("x", encoding="utf8") as stream:
        json.dump(obj, stream, indent=2, allow_nan=False)
        stream.write("\n")


def prepare(parent, out, index, sha, blocks):
    if type(blocks) is not int or blocks < 1 or index < 10 or (index-2) % 8:
        raise ValueError("Use the final frozen evaluation of a complete block")
    audit = out.with_name(out.name+"-audit")
    if out.exists() or audit.exists():
        raise FileExistsError("Give the continuation and its recordings clean directories")
    contract = json.loads((parent/"team_config.json").read_bytes())
    ck = team_fallback._read(parent, index, contract, sha)
    game = ck["result"]
    team_fallback._verified(game, index)
    if (not game["layout_plan"].get("official_only") or game["sender"]["template"] != "v15"
            or not game["tempo"].get("adaptive_cycle") or not game["tempo"].get("side_pickup")
            or contract.get("receive_v2")):
        raise ValueError("Expected an official v15 team with calibrated collection and AUTO")
    group, = ck["optimizer"]["param_groups"]
    if group["lr"] not in (.00015, .0003):
        raise ValueError("Unsupported inherited learning rate")
    # Whitelist persistent settings. Neither fallback markers, run state, nor
    # old trial decisions may follow the model into its isolated directory.
    files = ["team_config", "team_layout_official", "team_collection", "team_opening",
             "team_opening_203", "validated_auto", "team_ramp_yield", "team_launch_clock",
             "team_short_volley", f"{index:04}_result"]
    files += [name for name in ("team_crossing_grace", "team_corner_brake", "team_throat_retry")
              if (parent/f"{name}.json").is_file()]
    for name in files:
        if not (parent/f"{name}.json").is_file():
            raise ValueError(f"Missing {name} configuration")
    out.mkdir(parents=True)
    for name in files:
        shutil.copyfile(parent/f"{name}.json", out/f"{name}.json")
    seed = out/"latest_team.pt"
    shutil.copyfile(parent/f"{index:04}_team.pt", seed)
    if hashlib.sha256(seed.read_bytes()).hexdigest() != sha:
        raise ValueError("Checkpoint digest changed while copying")
    first = index+1
    for i in range(first, first+8*blocks, 8):
        for key, name in (("tempo","tempo"), ("sender","sender"), ("motion_plan","push")):
            _save(out/f"team_{name}_{i:04}.json", dict(game[key], first_index=i))
        _save(out/f"team_intervention_{i:04}.json",
              dict(version=2, first=i, exit=True, returns=True, late=True,
                   reservation=True, timing=True))
    (audit/"full_physics").mkdir(parents=True)
    (audit/"policy_samples").mkdir()
    plan = dict(version=1, first_index=first, parent_sha256=sha, blocks=blocks, lr=group["lr"])
    _save(out/"team_continuation.json", plan)
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--index", type=int, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--blocks", type=int, default=1)
    args = parser.parse_args()
    print(json.dumps(prepare(args.parent.resolve(), args.out.resolve(), args.index,
                             args.sha256.lower(), args.blocks)))


if __name__ == "__main__":
    main()
