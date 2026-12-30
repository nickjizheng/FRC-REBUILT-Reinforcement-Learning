"""Read-only verification and TELEOP metrics for one isolated rollout arm."""
from collections import Counter
import json
from pathlib import Path

import numpy as np


# TeamCapture records action boundaries at 10 Hz and one terminal state.
_HZ = 10
_AUTO = 20 * _HZ
_PAUSE = 3 * _HZ
_HANDOFF = _AUTO + _PAUSE
_LAST_30 = 130 * _HZ + _PAUSE
_FRAMES = 160 * _HZ + _PAUSE
_ACTIONS = _FRAMES - _PAUSE - 1


def _verify_goals(capture, result, frames):
    # A recycled FUEL can score again on a later tick. Compare (tick, ID)
    # pairs, not just overall counts or the set of unique FUEL IDs.
    triggers = Counter()
    for tick, fuel in capture["sensor_events"]:
        if not (0 < tick < _FRAMES and 0 <= fuel < result["fuel"]):
            raise ValueError("Invalid HUB trigger")
        triggers[tick, fuel] += 1
    owned = Counter()
    counts = np.zeros((_FRAMES, 3), dtype=int)
    for event in capture["events"]:
        tick, robot = event["tick"], event["robot"]
        if not (0 < tick < _FRAMES and 0 <= robot < 3):
            raise ValueError("Invalid robot custody event")
        for fuel in event["goal"]:
            owned[tick, fuel] += 1
            counts[tick, robot] += 1
    if (triggers != owned or any(n != 1 for n in triggers.values())
            or not np.array_equal(counts.cumsum(axis=0), frames["goals"])):
        raise ValueError("HUB triggers, robot custody or recorded goals disagree")
    score = len(triggers)
    auto = frames["goals"][_HANDOFF].tolist()
    last = score - int(frames["goals"][_LAST_30].sum())
    if (not score == capture["sensor"] == result["sensor"] == result["team_score"]
            or result["verified"] != frames["goals"][-1].tolist()
            or auto != result["auto_goals"] or sum(auto) != result["auto_score"]
            or score - sum(auto) != result["teleop_score"]
            or result.get("tempo_metrics", {}).get("last_30", last) != last):
        raise ValueError("Inconsistent verified score or scoring window")
    return dict(score=score, auto_score=sum(auto), teleop_score=score-sum(auto), last_30=last)


def _metrics(folder, index, result):
    """The same physical checks also work on historical training recordings."""
    capture = json.loads((folder/f"{index:04}_capture.json").read_bytes())
    robots = json.loads((folder/f"{index:04}_paths.json").read_bytes())
    if (result["index"] != index or result["stage"] != "match" or result["layout"] != "official"
            or (result["robots"], result["cameras"], result["fuel"]) != (3, 12, 504)
            or result["elapsed_s"] != _ACTIONS/_HZ or result["physical_s"] != (_FRAMES-1)/_HZ
            or result["teleop_ticks"] != _ACTIONS-_AUTO or len(robots) != 3
            or capture["frames"] != _FRAMES or not result["pause_ticks"] == capture["pause_ticks"] == _PAUSE):
        raise ValueError("Expected a complete official match with a three-second pause")
    archive = Path(capture["archive"])
    if not archive.is_absolute():
        archive = folder/archive
    if not archive.is_file():
        # A copied replay can carry the same trace alongside the JSON files.
        archive = folder/archive.name
    frames = np.load(archive, mmap_mode="r", allow_pickle=False)
    if (frames.shape != (_FRAMES, 3) or not np.all(frames["tick"] == np.arange(_FRAMES)[:, None])
            or not np.all(frames["phase"][_AUTO:_HANDOFF] == "disabled")
            or frames["load"][-1].tolist() != result["load"]):
        raise ValueError("Incomplete physical trace, pause or terminal cargo")
    scores = _verify_goals(capture, result, frames)

    # Paths omit the disabled period and the terminal sample. Cross-check
    # active states without copying the large physical FUEL arrays.
    for robot, data in enumerate(robots):
        path = data["path"]
        if len(path) != _ACTIONS:
            raise ValueError("Incomplete active path")
        for t, row in enumerate(path):
            frame = frames[t if t < _AUTO else t+_PAUSE, robot]
            if (row[0] != t or row[1] != frame["phase"] or row[4] != frame["load"]
                    or row[6] != frame["goals"]):
                raise ValueError(f"Robot {robot} path disagrees with physical frame at tick {t}")

    # Attribute the load change from t to t+1 to the phase commanded at t.
    # Include the final action and never count a command at the terminal pose.
    phase = frames["phase"][_HANDOFF:-1]
    load = frames["load"][_HANDOFF:].astype(int)
    collect = phase == "collect"
    gain = int(np.diff(load, axis=0)[collect].sum())
    seconds = int(collect.sum()) / _HZ
    outbound = int((phase == "exit").sum())
    inbound = int((phase == "return").sum())
    # Use observed hopper counts at first arrival. A local sweep followed by
    # another shot is not a second completed trip from neutral.
    arrived = (phase[:-1] == "return") & (phase[1:] == "shoot")
    deliveries = load[1:-1][arrived]
    return dict(**scores, net_pickup=gain, collect_robot_s=seconds,
                fuel_per_collect_s=gain/seconds if seconds else 0.,
                deliveries=int(deliveries.size), delivered_fuel=int(deliveries.sum()),
                mean_delivered_load=float(deliveries.mean()) if deliveries.size else 0.,
                exit_robot_s=outbound/_HZ, return_robot_s=inbound/_HZ,
                transit_robot_s=(outbound+inbound)/_HZ, stranded=int(load[-1].sum()))


def summarize(folder, index):
    """Measure one official-layout rollout with weights frozen during the match.

    AUTO includes grace through physical frame 230. The trainer's final 30 s
    count starts after frame 1330. Pickup, deliveries and transit are TELEOP
    totals across three robots. Stranded FUEL is measured at the terminal pose.
    """
    folder = Path(folder)
    result = json.loads((folder/f"{index:04}_result.json").read_bytes())
    if (result.get("rollout_only") is not True or result["ppo_ticks"] != 0
            or result["actor_delta"] != 0.
            or result["sampled_ticks"] != (_ACTIONS-_AUTO if result["explore"] else 0)):
        raise ValueError("Expected an isolated rollout without a PPO update")
    return _metrics(folder, index, result)
