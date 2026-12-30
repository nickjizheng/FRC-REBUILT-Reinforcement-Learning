"""Read-only diagnostics against synthetic pre-action alliance paths."""
import json

import pytest

from scripts.rl import team_stalls as stalls


def trace(n, phase="shoot", load=20):
    return [[t, phase, 0., -5., load, 0, 0, 0., 0., 0., 0., 0., 1., -1.] for t in range(n)]


def test_only_repeat_exits_over_ten_seconds_are_hangs():
    rows = trace(370, "exit", 0)
    rows[166][1] = rows[267][1] = "collect"
    rows[-1][1] = "collect"
    result = stalls.scan(rows, "blue")
    assert [e["ticks"] for e in result["exits"]] == [100, 101]
    totals = stalls.aggregate([result])
    assert totals["repeat_exits"] == 2 and totals["long_exits"] == 1
    assert totals["long_exit_s"] == 10.1 and totals["horizon_long_exits"] == 0
    assert stalls.scan(rows[:-1], "blue")["exits"][-1]["horizon"]


def test_no_launch_requires_next_sample_and_ignores_late_goals():
    rows = trace(101)
    assert not stalls.scan(rows[:-1], "blue")["holds"]
    for row in rows[50:]:
        row[6] = 1  # Late credited HUB event without a fresh release.
    hold, = stalls.scan(rows, "blue")["holds"]
    assert (hold["ticks"], hold["start"], hold["end"], hold["requests"]) == (100, 0, 100, 100)
    rows[-1][5] = 1
    assert not stalls.scan(rows, "blue")["holds"]


def test_eligibility_pauses_wait_but_a_release_ends_it():
    rows = trace(611)
    for row in rows[:275]:
        row[1] = "return"
    for row in rows[315:550]:
        row[12] = -1.
    result = stalls.scan(rows, "blue")
    hold, = result["holds"]
    assert hold["ticks"] == hold["requests"] == 100
    assert result["feed_ticks"] == 100
    assert not stalls.scan(rows[:-1], "blue")["holds"]
    # A release during an idle period also splits the run.
    for row in rows[501:]:
        row[5] += 1
    assert not stalls.scan(rows, "blue")["holds"]


def test_multiple_holds_in_one_shoot_phase_are_distinct():
    rows = trace(225)
    for row in rows[111:]:
        row[4] = 1
        row[5] = 1
        row[12] = -1.
    totals = stalls.aggregate([stalls.scan(rows, "red")])
    assert totals["loaded_shoot_phases"] == totals["stalled_phases"] == 1
    assert totals["holds"] == 2 and totals["holds_with_requests"] == 1
    assert totals["hold_s"] == 22.3


def test_empty_load_and_nonshoot_steps_reset_the_clock():
    for change in ((4, 0), (1, "return")):
        rows = trace(170)
        rows[90][change[0]] = change[1]
        assert not stalls.scan(rows, "blue")["holds"]


def test_report_separates_modes_and_omits_unfinished_matches(tmp_path, capsys):
    for index, stage in [(2, "shift_drill"), (3, "match"), (9, "match")]:
        info = dict(index=index, stage=stage, explore=index != 9, robots=2,
                    parity="blue", elapsed_s=159.9, start_s=0)
        (tmp_path/f"{index:04d}_result.json").write_text(json.dumps(info))
        if stage == "match":
            doc = [{"path": trace(1599, "collect", 0)}] * 2
            (tmp_path/f"{index:04d}_paths.json").write_text(json.dumps(doc))
    (tmp_path/"0010_paths.json").write_text("[]")
    rows = list(stalls.matches(tmp_path))
    assert [(m,i,r) for m,i,r,_ in rows] == [
        ("training",3,"right"),("training",3,"left"),
        ("evaluation",9,"right"),("evaluation",9,"left")]
    assert list(stalls.matches(tmp_path,first=4,last=8)) == []
    stalls.report(rows)
    text = capsys.readouterr().out
    assert "training runs [3]" in text and "evaluation runs [9]" in text
    (tmp_path/"0009_paths.json").write_text("[]")
    with pytest.raises(ValueError, match="Incomplete robot paths"):
        list(stalls.matches(tmp_path))


def test_bad_clock_and_counter_cannot_manufacture_valid_holds():
    with pytest.raises(ValueError):
        stalls.scan(trace(102)[1:], "blue")
    rows = trace(180)
    rows[44][5] = 3
    with pytest.raises(ValueError):
        stalls.scan(rows, "blue")


def test_keeps_versions_apart_and_reports_drive_takeover_time(tmp_path, capsys):
    for i, version in enumerate([None, "clearance_v1", "clearance_v2"], start=3):
        info = dict(index=i, stage="match", robots=2, explore=True, parity="red",
                    elapsed_s=159.9, start_s=0)
        if version:
            info.update(recovery=version, recovery_ticks=[i*10, 0])
        (tmp_path/f"{i:04d}_result.json").write_text(json.dumps(info))
        doc = [{"path": trace(1599, "collect", 0)}] * 2
        (tmp_path/f"{i:04d}_paths.json").write_text(json.dumps(doc))
    stalls.report(list(stalls.matches(tmp_path)))
    text = capsys.readouterr().out
    assert text.count("training runs") == 3
    assert "training runs [3]  original" in text
    assert "training runs [4]  clearance_v1" in text and "4.0/319.8s" in text
    assert "training runs [5]  clearance_v2" in text and "5.0/319.8s" in text
    assert text.count("recovery drive") == 6
    info["recovery_ticks"] = [1, 1600]
    (tmp_path/"0005_result.json").write_text(json.dumps(info))
    with pytest.raises(ValueError, match="recovery"):
        list(stalls.matches(tmp_path))
