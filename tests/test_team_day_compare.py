"""Compare isolated supervisor indexes using small physical telemetry fixtures."""
import json

import numpy as np
import pytest

from scripts.rl.team_day_compare import report


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def branch(base, *, hashes=None):
    run = base / "experiment"
    write(base / "lineage.json", dict(hashes=hashes or {"0098": "same"}, trained=96, first_new_game=99))
    write(base / "night.json", {"runs": {"main": str(run)}})
    run.mkdir()
    return run


def record(run, number, *, expanded=False, loads=(61, 55)):
    frames = np.zeros((1630, 3), dtype=[
        ("tick", "i4"), ("phase", "U12"), ("shots", "i4"), ("goals", "i4"),
        ("load", "i4"), ("chassis_xyz", "f4", (3,))])
    frames["tick"] = np.arange(1630)[:, None]
    frames["phase"] = "collect"
    frames["phase"][200:230] = "disabled"
    frames["phase"][230:240, 0] = "return"  # A handoff is not a TELEOP departure.
    frames["load"][99, 0] = 67
    frames["load"][210, 1] = 125  # Neither AUTO nor TELEOP.
    frames["load"][230, 0] = 26
    for i, load in enumerate(loads):
        frames["phase"][500:510, i] = "return"
        frames["load"][500, i] = load
        frames["load"][501, i] = load - 2
    archive = run / f"{number}.npy"
    np.save(archive, frames)
    row = dict(branch="main", index=number, run=str(run), archive=str(archive), out=str(run/"movie"),
               score=0, auto_score=0, verified=[0, 0, 0], layout="official", mode="PPO", pause_ticks=30)
    result = dict(row, cameras=12, fuel=504, explore=True, ppo_ticks=1399, elapsed_s=159.9, parity="blue",
                  sensor=0, team_score=0, auto_goals=[0, 0, 0], teleop_score=0, tempo={})
    if expanded:
        result.update(contact_contract={"template": "v11"}, fullness_capacity=90.)
    write(run / f"{number:04}_result.json", result)
    return row


@pytest.fixture
def day(tmp_path):
    for base in (tmp_path, tmp_path/"trial"):
        run = branch(base)
        write(base / "highlights/recordings.json", dict(records=[record(run, 100)]))
    return tmp_path


def test_original_two_runs_and_unconfigured_hopper_still_report(day):
    write(day / "trial/status.json", {"jobs": {"main": {"state": "STOP", "pids": []}}})
    for path in (None, "hopper/highlights/recordings.json"):
        if path:
            write(day / path, {"records": []})
        text = report(day)
        assert "Reference 100" in text and "Trial 100" in text
        assert "Trial paused after match 100" in text
        assert ":8770/" not in text and "Hopper dashboard" not in text
        assert "| 67 / 61 | 58.0 (2) |" in text


def test_day_comparison_distinguishes_short_range_sender(day):
    path = day / "trial/experiment/0100_result.json"
    result = json.loads(path.read_bytes())
    result.update(contact_contract={"template":"v10"},
                  sender={"profile": {"drum":1., "guide":6.7, "only_at_stop":True}})
    write(path, result)
    assert "6.70 m/s at hood stop only" in report(day)


def test_config_without_a_recording_index_does_not_add_the_third_dashboard(day):
    branch(day / "hopper")
    assert ":8770/" not in report(day)
    write(day / "hopper/night.json", {"runs": {}})
    write(day / "hopper/highlights/recordings.json", {"records": []})
    assert ":8770/" not in report(day)


def test_no_direct_return_is_reported_as_missing_not_zero(day):
    base = day / "hopper"
    run = branch(base)
    a = record(run, 99, expanded=True, loads=())
    write(base / "highlights/recordings.json", {"records": [a]})
    text = report(day)
    assert "| 67 / 26 | – (0) |" in next(line for line in text.splitlines() if "| Hopper 99 |" in line)


def test_expanded_settings_are_from_match_results_and_return_loads_are_pooled(day):
    base = day / "hopper"
    run = branch(base)
    a = record(run, 99, expanded=True, loads=(88, 92))
    b = record(run, 100, expanded=True, loads=(60,))
    write(base/"highlights/recordings.json", dict(records=[a, b, dict(a, index=101)],
                                                 errors={"main-101": "unverified"}))
    text = report(day)
    assert "[Hopper dashboard](http://127.0.0.1:8770/team)" in text
    group = next(line for line in text.splitlines() if "| Hopper |" in line)
    assert "v11 hopper" in group and "preference 90" in group
    assert "| 67 / 92 | 80.0 (3) |" in group
    assert "| 67 / 92 | 90.0 (2) |" in next(line for line in text.splitlines() if "| Hopper 99 |" in line)
    assert "Hopper main-101" in text and "| Hopper 101 |" not in text


def test_hopper_requires_matching_parent_weights(day):
    base = day / "hopper"
    branch(base, hashes={"0098": "different"})
    write(base / "highlights/recordings.json", {"records": []})
    with pytest.raises(ValueError, match="checkpoints"):
        report(day)
