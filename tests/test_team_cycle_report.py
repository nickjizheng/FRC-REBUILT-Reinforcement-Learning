import json

import numpy as np
import pytest

from scripts.rl.team_cycle_report import CHANNELS, _pickup, report, visits


def trace(pause=30):
    data = np.zeros((1600 + pause, 3), dtype=[
        ("tick", "i4"), ("phase", "U12"), ("shots", "u2"), ("goals", "u2"),
        ("load", "u2"), ("chassis_xyz", "f4", (3,)),
    ])
    data["tick"] = np.arange(len(data))[:, None]
    data["phase"] = "collect"
    data["phase"][200:200 + pause] = "disabled"
    # One goal lands during the disabled interval. Exclude it from TELEOP.
    data["goals"][200 + pause:, 0] = 1
    return data


def offer(t, mass):
    timing = [0] * len(CHANNELS)
    timing[CHANNELS.index("patch")] = mass / 12
    return dict(kind="home", action=1, t=t, timing=timing)


def test_releases_own_late_arrivals_and_chained_home_pickups():
    b = trace()[30:, 0]
    b["phase"][500:600] = "shoot"
    b["shots"][595:] = 2
    b["phase"][600:649] = "home"
    b["goals"][607:] += 2
    b["load"][620:650] = 2
    b["load"][638:650] += 1
    b["phase"][649:700] = "shoot"
    b["shots"][695:] += 3
    b["phase"][700:760] = "exit"
    b["goals"][708:] += 3
    b["phase"][1400:] = "exit"
    events = [offer(600, 2), offer(630, 7)]
    trips = visits(b, events, expected=5)
    assert [v.goals for v in trips] == [2, 3, 0, 0]
    assert trips[1].mass == 2 and trips[1].pickup == 3 and trips[1].ticks == 100
    assert trips[2].crossed and not trips[3].crossed
    assert trips[3].ticks == 200


def test_ferry_releases_are_not_shooting_volleys():
    b = trace()[30:, 0]
    b["phase"][800:820] = "ferry"
    b["shots"][810:] += 5
    b["phase"][1080:1130] = "return"
    b["phase"][1130:] = "shoot"
    b["shots"][1134:] += 1
    b["goals"][1147:] += 1
    trip, = visits(b, [], expected=1)
    assert (trip.returning, trip.first_shot, trip.first_goal, trip.shots) == (1080, 1134, 1147, 1)
    with pytest.raises(ValueError, match="TELEOP"):
        visits(b, [], expected=2)


def test_goal_without_a_release_and_reversed_counters_rejected():
    b = trace()[30:, 0]
    b["goals"][550:] += 1
    with pytest.raises(ValueError, match="TELEOP"):
        visits(b, [], expected=1)
    b["goals"][800:] -= 1
    with pytest.raises(ValueError, match="Decreasing"):
        visits(b, [], expected=0)


def test_mid_late_use_only_observed_collection_intervals():
    f = trace()[30:]
    f["phase"] = "shoot"
    f["phase"][1048:1052, 1] = "collect"
    f["load"][1048:1050, 1] = 3
    f["load"][1050:1052, 1] = 2
    f["load"][1052:, 1] = 8
    assert _pickup(f, 60, 105) == (-1, 2)
    assert _pickup(f, 105, 160) == (6, 2)


def supervisor(base, mode, layout):
    base.mkdir()
    highlights = base / "highlights"
    highlights.mkdir()
    frames = trace()
    frames["phase"][30 + 1400:, 0] = "exit"
    frames["phase"][30 + 1450:, 1] = "home"
    frames["shots"][30 + 1490:, 1] += 1
    frames["phase"][30 + 1480:, 1] = "shoot"
    frames["goals"][30 + 1500:, 1] += 1
    archive = base / "match.npy"
    np.save(archive, frames)
    row = dict(branch="main", index=59, run=str(base), layout=layout, mode=mode,
               archive=str(archive), verified=[1, 1, 0], score=2, pause_ticks=30, auto_score=1)
    result = dict(row, explore=mode == "PPO", sensor=2, team_score=2, elapsed_s=159.9,
                  auto_goals=[1, 0, 0], teleop_score=1, parity="blue")
    (base / "0059_result.json").write_text(json.dumps(result))
    bad = dict(row, archive="not a file")
    index = dict(records=[row, dict(bad, branch="ferry"), dict(bad, index=58), dict(bad, index=60)],
                 errors={"main-60": "not verified"})
    (highlights / "recordings.json").write_text(json.dumps(index))
    return base


def test_report_filters_index_and_keeps_sources_separate(tmp_path):
    a = supervisor(tmp_path / "a", "PPO", "official")
    b = supervisor(tmp_path / "b", "Eval", "random")
    text = report(a, a, b)
    assert text.count("## a\n") == 1 and "## b\n" in text
    assert "| Default PPO | 1 | 1.0 | 0 / 1 / 0 |" in text
    assert "| Random Eval | 1 | 1.0 | 0 / 1 / 0 |" in text
    assert "| Default PPO | 140 s onward | 0 / 1 | 0 | 0 | 20.0 |" in text
    assert "| Random Eval | 140 s onward | 1 | 1 | 1 | 15.0 |" in text
    assert "No matching" in report(a, first=60)


def test_report_rejects_swapped_robot_scores(tmp_path):
    base = supervisor(tmp_path / "bad", "Eval", "official")
    frames = trace()
    frames["goals"][1520:, 2] += 1
    np.save(base / "match.npy", frames)
    with pytest.raises(ValueError, match="terminal counters"):
        report(base)
