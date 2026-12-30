"""Optional one-block decision about the parent for a team PPO update."""
from __future__ import annotations

import copy
import hashlib
import io
import json
from statistics import mean


def _verified(g, index):
    train = (index-3) % 8 < 6
    plan = g.get("layout_plan") or {}
    official_only = plan.get("official_only") is True
    if official_only or plan.get("version")==2:
        first = plan.get("first_index")
        if (type(first) is not int or first<3 or first>index or (first-3)%8 or not official_only
                or plan != dict(first_index=first,version=2,official_train=6,official_only=True)):
            raise ValueError("Invalid official-only schedule")
    layout = "random" if not official_only and (index-3) % 8 in (3, 7) else "official"
    if not (g["index"] == index and g["stage"] == "match" and g["explore"] is train
            and g["layout"] == layout and g["elapsed_s"] == 159.9 and g["pause_ticks"] == 30
            and g["robots"] == 3 and g["cameras"] == 12 and g["teleop_ticks"] == 1399
            and g["ppo_ticks"] == (1399 if train else 0) and not g.get("rollout_only")
            and g["team_score"] == g["sensor"] == sum(g["verified"]) == g["auto_score"] + g["teleop_score"]):
        raise ValueError(f"Unverified training block at game {index}")


def assess(rows, first):
    """Require all eight results and assess official games only."""
    if len(rows) != 8 or (first-3) % 8:
        raise ValueError("Expected one complete preceding block")
    fixed = ("tempo", "opening", "sender", "contact_contract", "collection_plan", "launch_clock",
             "corner_brake", "ramp_yield", "short_volley", "throat_retry", "layout_plan")
    for index, g in enumerate(rows, first-8):
        _verified(g, index)
        if any(g.get(k) != rows[-1].get(k) for k in fixed):
            raise ValueError("Inconsistent block settings")
    train = [r for r in rows if r["explore"] and r["layout"] == "official"]
    scores = [r["team_score"] for r in train]
    tele = [r["teleop_score"] for r in train]
    evaluation = mean(r["team_score"] for r in rows[6:] if r["layout"] == "official")
    # Credit's last two official training means were 525 and 488.4,
    # with 359 and 325 teleop. Exclude isolated losses and recent rebounds.
    weak = (sum(s < 500 for s in scores) >= 4 and mean(scores) < 480 and mean(tele) < 325
            and mean(scores[-2:]) < 500 and evaluation < 500)
    return dict(weak=weak, official=scores, teleop=tele, evaluation=evaluation)


def _read(run, i, contract, sha=None):
    import torch
    data = (run/f"{i:04}_team.pt").read_bytes()
    if sha is not None and hashlib.sha256(data).hexdigest() != sha:
        raise ValueError("Checkpoint digest mismatch")
    ck = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    g = json.loads((run/f"{i:04}_result.json").read_bytes())
    if (ck["contract"] != contract or ck["next"] != i+1 or g["seed"] != contract["seed"]+i
            or json.loads(json.dumps(ck["result"], allow_nan=False)) != g):
        raise ValueError(f"Checkpoint or score mismatch at {i}")
    return ck


def _same_setup(a, b):
    # The sender file is reissued for every block with a new start index.
    def sender(g):
        return {k:v for k,v in (g.get("sender") or {}).items() if k!="first_index"}
    return (sender(a)==sender(b) and all(a.get(k)==b.get(k) for k in
            ("opening","contact_contract","collection_plan","layout_plan")))


def _record_parent(run, first, contract, plan, info):
    """Opt-in trial of the policy that drove a verified official PPO high score.

    The result belongs to the sampled match. Its own archive contains the
    update *after* that match. Verify both files and restore its actual parent.
    """
    source, idx = plan["source_index"], plan["record_index"]
    if (set(plan) != {"version","first_index","source_index","sha256","record_index","record_sha256"}
            or plan["first_index"] != first or type(source) is not int or type(idx) is not int
            or not 3 <= source == idx-1 < first-8 or (idx-3)%8 not in (1,2,3,4,5)
            or any(not isinstance(plan[k], str) or len(plan[k]) != 64
                   for k in ("sha256","record_sha256"))):
        raise ValueError("Invalid official record plan")
    start = idx - (idx-3)%8
    if start+8 > first-8:
        raise ValueError("Need a subsequent comparison block")
    ck = _read(run, source, contract, plan["sha256"])
    game = _read(run, idx, contract, plan["record_sha256"])["result"]
    if game.get("layout") != "official":
        raise ValueError("A record parent requires an official match")
    if (game.get("checkpoint_choice") or {}).get("applied"):
        raise ValueError("Unexpected record parent")
    def block(i):
        rows = [_read(run, j, contract)["result"] for j in range(i,i+8)]
        return rows, assess(rows, i+8)
    history, previous = block(start)
    rows, current = block(first-8)
    if (game != history[idx-start] or game["team_score"] != max(previous["official"])
            or not _same_setup(game, rows[-1])):
        raise ValueError("Incompatible record or field")
    info.update(current, record_index=idx, record_score=game["team_score"],
                record_sha256=plan["record_sha256"], record_block=previous)
    if max(current["official"] + [current["evaluation"]]) >= game["team_score"]:
        info["reason"]="record_matched"
        return None
    if (mean(current["official"]) >= mean(previous["official"])
            and current["evaluation"] >= previous["evaluation"]):
        info["reason"]="stronger_block"
        return None
    info["reason"]="record_parent_trial"
    return ck


def select(run, first, team, opt, contract):
    """A plan applies to one block boundary only. Do not mutate the existing model or files."""
    marker = run/f"team_fallback_{first:04}.json"
    if (first-3) % 8 or not marker.is_file():
        return team, opt, None
    info = dict(applied=False, first_index=first)
    try:
        plan = json.loads(marker.read_bytes())
        source = plan["source_index"]
        sha = plan["sha256"]
        if plan.get("version")==2:
            ck = _record_parent(run, first, contract, plan, info)
            if ck is None:
                return team, opt, info
            donor = ck["result"]
        else:
            if (plan != dict(version=1, first_index=first, source_index=source, sha256=sha)
                or type(source) is not int or not 3 <= source < first-8
                or (source-3) % 8 not in (6, 7) or not isinstance(sha, str)):
                raise ValueError("Expected an earlier frozen official evaluation")
            rows = [_read(run, i, contract)["result"] for i in range(first-8,first)]
            info.update(assess(rows, first))
            if not info["weak"]:
                return team, opt, info
            ck = _read(run, source, contract, sha)
            donor = ck["result"]
            _verified(donor, source)
            if donor["layout"] != "official":
                raise ValueError("A frozen donor must be an official match")
            if (any(donor[k] != rows[-1][k] for k in ("contact_contract", "collection_plan"))
                    or donor["team_score"] <= max(info["official"] + [info["evaluation"]])
                    or donor["teleop_score"] <= mean(info["teleop"])):
                raise ValueError("Donor is incompatible or no longer stronger")
        # Copy both together so Adam references precisely the new parameters.
        candidate, optimizer = copy.deepcopy((team, opt))
        candidate.load_state_dict(ck["policy"], strict=True)
        optimizer.load_state_dict(ck["optimizer"])
        info.update(applied=True, source_index=source, sha256=sha, donor_score=donor["team_score"])
        return candidate, optimizer, info
    except Exception as exc:
        # A missing archive or invalid optional plan must not stop normal PPO.
        info["error"] = f"{type(exc).__name__}: {exc}"
        return team, opt, info
