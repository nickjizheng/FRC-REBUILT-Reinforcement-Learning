"""The paired report uses physical goal events and post-action load deltas."""
import json

import numpy as np
import pytest


@pytest.fixture
def arm(tmp_path):
    trace = np.zeros((1630, 3), dtype=[
        ("tick", "i4"), ("phase", "U12"), ("load", "i4"), ("goals", "i4")])
    trace["tick"] = np.arange(1630)[:, None]
    trace["phase"] = "shoot"
    trace["phase"][200:230] = "disabled"
    # AUTO pickup and grace-period motion must not enter TELEOP gain.
    trace["phase"][199, 0] = "collect"
    trace["load"][200:230, 0] = 8
    trace["phase"][230:235, 0] = ["collect", "collect", "return", "shoot", "exit"]
    trace["load"][230:234, 0] = [3, 5, 4, 7]
    # Local sweeps do not count as away deliveries.
    trace["phase"][250, 1] = "home"
    trace["load"][251, 1] = 3
    trace["phase"][1628:, 2] = "collect"
    trace["load"][1629, 2] = 3
    # A recycled piece may score again at a different tick.
    events = [(199, 0, 9), (230, 1, 4), (231, 1, 5), (1330, 2, 8),
              (1331, 2, 9), (1629, 0, 1)]
    for tick, robot, _ in events:
        trace["goals"][tick:, robot] += 1
    capture = dict(archive=str(tmp_path/"seed_42.npy"), frames=1630, pause_ticks=30,
                   sensor=6, sensor_events=[[t, g] for t, _, g in events],
                   events=[dict(tick=t, robot=i, goal=[g]) for t, i, g in events])
    result = dict(index=227, stage="match", layout="official", robots=3, cameras=12, fuel=504,
                  rollout_only=True, actor_delta=0., ppo_ticks=0, elapsed_s=159.9,
                  pause_ticks=30, physical_s=162.9, teleop_ticks=1399, explore=True,
                  sampled_ticks=1399, auto_goals=[1, 1, 0], verified=[2, 2, 2], load=[0, 0, 3],
                  auto_score=2, teleop_score=4, sensor=6, team_score=6)

    def save():
        np.save(tmp_path/"seed_42.npy", trace)
        active = np.concatenate((trace[:200], trace[230:-1]))
        paths = [dict(path=[[t, str(row["phase"]), 0., 0., int(row["load"]),
                            0, int(row["goals"])] for t, row in enumerate(robot)])
                 for robot in active.T]
        for name, value in (("result", result), ("paths", paths), ("capture", capture)):
            (tmp_path/f"0227_{name}.json").write_text(json.dumps(value))
        return tmp_path

    return save, trace, capture, result


def test_physical_clock_net_pickup_and_last_post_step(arm):
    from scripts.rl.paired_fuel_report import summarize

    save, *_ = arm
    result = summarize(save(), 227)
    assert (result["score"], result["auto_score"], result["teleop_score"], result["last_30"]) == (6, 2, 4, 2)
    assert result["net_pickup"] == 4  # +2, -1 and terminal +3
    assert result["collect_robot_s"] == .3
    assert result["fuel_per_collect_s"] == pytest.approx(4 / .3)
    assert (result["deliveries"], result["delivered_fuel"], result["mean_delivered_load"]) == (1, 7, 7.)
    assert result["exit_robot_s"] == result["return_robot_s"] == .1
    assert result["transit_robot_s"] == .2
    assert result["stranded"] == 3
    assert all(type(v) in (int, float) for v in result.values())
    json.dumps(result, allow_nan=False)


def test_no_collection_or_deliveries(arm):
    from scripts.rl.paired_fuel_report import summarize

    save, trace, *_ = arm
    trace["phase"][230:] = "shoot"
    result = summarize(save(), 227)
    assert result["fuel_per_collect_s"] == result["mean_delivered_load"] == 0.


@pytest.mark.parametrize("corruption", ["update", "mode", "sensor", "owner", "pause",
                                        "terminal", "missing", "swapped_paths"])
def test_reject_unverified_or_mixed_arm_data(arm, corruption):
    from scripts.rl.paired_fuel_report import summarize

    save, trace, capture, result = arm
    if corruption == "update":
        result["ppo_ticks"] = 1399
    elif corruption == "mode":
        del result["rollout_only"]
    elif corruption == "sensor":
        capture["sensor_events"][0][1] = 22  # totals still agree
    elif corruption == "owner":
        capture["events"][1]["robot"] = 2
    elif corruption == "pause":
        trace["phase"][205, 0] = "exit"
    elif corruption == "terminal":
        result["load"][2] = 0
    elif corruption == "missing":
        trace["tick"][1000, 0] = -1
    folder = save()
    if corruption == "swapped_paths":
        file = folder/"0227_paths.json"
        paths = json.loads(file.read_bytes())
        paths[0]["path"][300][4] = 8
        file.write_text(json.dumps(paths))
    with pytest.raises(ValueError):
        summarize(folder, 227)
