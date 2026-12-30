"""Select only future, opt-in drive settings. Never change policy weights here."""
from __future__ import annotations

import json
from pathlib import Path
from statistics import mean

from frc_rebuilt.rl.team_tempo import Profile
from scripts.rl.team_highlights import load, publish
from scripts.rl.train_team import layout_plan, schedule


def _recorded_plan(plan, index, target):
    """Allow the compact mixed-layout record in older archives."""
    if plan == {"official_train":5}:
        start = target["first_index"] if target and target["version"] == 1 else 3
        plan = dict(first_index=start,version=1,official_train=5)
    start = plan.get("first_index") if isinstance(plan, dict) else None
    if type(start) is not int or not 3 <= start <= index or (start-3)%8:
        return None
    if (plan == dict(first_index=start,version=1,official_train=5)
            or (plan == dict(first_index=start,version=2,official_train=6,official_only=True)
                and plan["official_only"] is True)):
        return plan
    return None


def variants(records, run, first, index, *, target=None):
    """Use complete, verified blocks under the target or latest archived plan."""
    if first < 3 or (first-3)%8:
        return {}
    games = {}
    latest, latest_plan = -1, None
    for r in records:
        i = r["index"]
        if (r["branch"] != "main" or not first <= i < index
                or r.get("pause_ticks") != 30 or Path(r["run"]).resolve() != run):
            continue
        result = load(run/f"{i:04}_result.json")
        plan = _recorded_plan(result.get("layout_plan"), i, target)
        if plan is None:
            continue
        if target is None and i > latest:
            latest, latest_plan = i, plan
        _, training, random, _, _ = schedule(i,layout=plan)
        config = result.get("tempo") or {}
        if (r["layout"] != ("random" if random else "official")
                or r["mode"] != ("PPO" if training else "Eval")
                or config.get("peak_translation") != .7 or not config.get("trench_escape")
                or r["score"] != result["sensor"] or r["score"] != sum(result["verified"])
                or result.get("ppo_ticks") != (1399 if training else 0)):
            continue
        settings = tuple(bool(config.get(k)) for k in ("yield_crossing","closed_topup","clear_home"))
        category = "random" if random else "official" if training else "evaluation"
        games[i] = (settings,plan,category,r["score"])
    if target is None:
        target = latest_plan
    stats = {}
    for block in range(first,index,8):
        if any(i not in games for i in range(block,block+8)):
            continue
        rows = [games[i] for i in range(block,block+8)]
        if any(plan != target or settings != rows[0][0] for settings,plan,_,_ in rows):
            continue
        key = rows[0][0]
        group = stats.setdefault(key,dict(blocks=[],official=[],evaluation=[],random=[]))
        group["blocks"].append(block)
        for _,_,category,score in rows:
            group[category].append(score)
    return stats


def choose(stats, offset):
    """Give official evaluations extra weight per match."""
    if offset == 0:
        return (True,False,False), "crossing and trench recovery"
    if offset == 8:
        return (True,True,False), "test camera pickup during inactive HUB"
    if not stats:
        return (True,False,False), "insufficient complete blocks"
    def quality(k):
        s = stats[k]
        # Use complete games, no bonuses for AUTO, pickup, or guard activity.
        official = .60*mean(s["official"]) + .30*mean(s["evaluation"])
        # Preserve the 2:1 ratio and the ten-FUEL tolerance without random games.
        return official + .10*mean(s["random"]) if s["random"] else official/.90
    best = max(stats,key=quality)
    if offset == 16:
        return (True,best[1],True), "test inactive shooter clearing the home BUMP exit"
    if offset == 24:
        return (False,best[1],best[2]), "test best home settings without crossing intervention"
    # Prefer the simpler option within ten FUEL of the leading average.
    close = [k for k in stats if quality(k) >= quality(best)-10]
    return min(close,key=lambda k:(sum(k),-quality(k))), "repeat best supported settings"


def stage(base, run, index, records, first):
    """Called once before launch at a block boundary under the supervisor lock."""
    if first < 3 or index < first or (index-first)%8 or (first-3)%8:
        return
    dest = run/f"team_tempo_{index:04}.json"
    if dest.exists() or (run/f"{index:04}_result.json").exists():
        return
    stats = variants(records, run, first, index, target=layout_plan(run,index))
    flags, reason = choose(stats,index-first)
    profile = Profile(index,.70,yield_crossing=flags[0],trench_escape=True,
                      closed_topup=flags[1],window_advice=True,spacing=True,trench_option=True,
                      camera_pickup=True,check_mouth=index>first,clear_home=flags[2],
                      keep_crossing=index>=first+16,inner_bump=index>=first+16,
                      post_clearance=index>=first+24,check_fold=index>=first+24,
                      ramp_queue=index>=first+24).record()
    decision = dict(index=index,reason=reason,profile=profile,
                    evidence=[dict(yield_crossing=k[0],closed_topup=k[1],clear_home=k[2],**v)
                              for k,v in stats.items()])
    publish(base/f"main_decision_{index:04}.json",decision)
    # The trainer has not been launched yet. Never overwrite a manually
    # prepared experiment or a profile that already ran.
    with dest.open("x",encoding="utf8") as f:
        f.write(json.dumps(profile,indent=2))
    return decision
