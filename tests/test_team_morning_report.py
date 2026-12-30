"""Use small synthetic recordings. No live training files or simulator."""
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.rl import team_morning_report as morning


def save(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(data), encoding="utf8")


def trial(night, index, *, branch="main", score=450, pause=30, layout="official",
          mode="PPO", parity="blue", **extras):
    run = night / branch
    run.mkdir(exist_ok=True)
    archive = run / f"{index}.npy"
    out = night / "highlights" / f"{branch} {index}"
    frames = np.zeros((1600 + pause, 3), dtype=[("goals", "i4"), ("tick", "i4"), ("phase", "U8"),
                                               ("load", "i4"), ("chassis_xyz", "f8", (3,))])
    frames["tick"] = np.arange(len(frames))[:, None]
    frames["phase"][200:200 + pause] = "disabled"
    frames["goals"][200:] = [50, 50, 10]
    if pause:
        frames["goals"][230:] = [50, 50, 12]
    verified = [120, 130, score - 250]
    frames["goals"][-1] = verified
    np.save(archive, frames)
    result = dict(index=index, team_score=score, sensor=score, layout=layout, explore=mode == "PPO",
                  elapsed_s=159.9, verified=verified, parity=parity, **extras)
    row = dict(branch=branch, index=index, run=str(run), archive=str(archive), out=str(out),
               sha256="digest", score=score, layout=layout, mode=mode, verified=verified)
    if pause:
        row.update(pause_ticks=pause, auto_score=112)
        result.update(pause_ticks=pause, auto_score=112, auto_goals=[50, 50, 12], teleop_score=score - 112)
    save(run / f"{index:04}_result.json", result)
    return row


def catalogue(night, *records, errors=None):
    save(night / "highlights" / "recordings.json", dict(records=records, errors=errors or {}))


def test_periods_modes_and_strategy(tmp_path):
    catalogue(tmp_path,
              trial(tmp_path, 32, branch="ferry", pause=0, score=556, layout="random"),
              trial(tmp_path, 43, branch="ferry", pause=0, score=490, mode="Eval"),
              trial(tmp_path, 44, branch="ferry", pause=30, score=500, mode="Eval"),
              trial(tmp_path, 55, score=360, transfer={"conversions": 3}, all_transfers={"conversions": 6},
                    closed_low_load_s=[2.5, 1.2, 0.0],
                    decisions={"leave": dict(changed=2, offered=42, sampled_change=8),
                               "seek": dict(changed=1, offered=4, sampled_change=2)}),
              trial(tmp_path, 58, score=525, mode="Eval"),
              trial(tmp_path, 59, score=585, tempo=dict(peak_translation=.85, yield_crossing=True),
                    tempo_metrics=dict(yield_robot_s=2.0)),
              trial(tmp_path, 60, score=615, tempo=dict(peak_translation=.85, yield_crossing=True)),
              trial(tmp_path, 61, score=580, tempo=dict(peak_translation=.9)),
              trial(tmp_path, 67, tempo=dict(peak_translation=.85, yield_crossing=True,
                                           trench_escape=True, closed_topup=True)),
              errors={"main-41": "verification failed"})
    body = morning.report(tmp_path)
    assert "**556/700** (144 short) on ferry 32, random PPO. 110 AUTO + 446 TELEOP." in body
    assert "**615/700** (85 short) on main 60" in body
    assert "**490/700** (210 short) on ferry 43" in body
    assert "ferry 44 | Ferry AUTO | official | Eval | 112 | 388 |" in body
    assert "main 55 | Pilot | official | PPO | 112 | 248 | **360** | 3 (6) | 3.7 | - | 3/46 |" in body
    assert "main 58 | Pilot | official | Eval |" in body
    assert "main 59 | Coordination ×0.85 | official | PPO | 112 | 473 | **585** | - | - | 2.0 |" in body
    assert "Coordination ×0.85 | official | PPO | 2 | 112.0 | 488.0 | 600.0 |" in body
    assert "main 61 | No yield ×0.90" in body
    assert "main 67 | Coordination ×0.85 + trench escape + top-up" in body
    assert "main-41" in body


@pytest.mark.parametrize("pause", [0, 30])
def test_links_require_verified_complete_movie(tmp_path, pause):
    row = trial(tmp_path, 43 if not pause else 59, branch="ferry", pause=pause, score=705)
    catalogue(tmp_path, row)
    out = Path(row["out"])
    out.mkdir()
    video = out / "real video.mp4"
    video.write_bytes(b"sample")
    receipt = dict(score=705, sha256="digest", file=video.name, size=6, frames=1600 + pause,
                   seconds=160 + pause // 10)
    for override in (dict(frames=1599), dict(sha256="wrong"), dict(size=5), dict(score=710)):
        save(out / "ready.json", receipt | override)
        assert ".mp4" not in morning.report(tmp_path)
    save(out / "ready.json", receipt)
    assert video.as_uri() in morning.report(tmp_path)
    assert "target reached" in morning.report(tmp_path)
    video.unlink()
    assert ".mp4" not in morning.report(tmp_path)


def test_excludes_invalid_data_even_if_high_score(tmp_path):
    bad = trial(tmp_path, 55, score=730)
    bad["auto_score"] += 1
    wrong_length = trial(tmp_path, 56, score=755)
    np.save(wrong_length["archive"], np.zeros((1600, 3), dtype=[("goals", "i4")]))
    stale = trial(tmp_path, 57, score=800)
    stale["version"] = [[1, 1]] * 3
    catalogue(tmp_path, bad, wrong_length, stale, trial(tmp_path, 58, score=510))
    body = morning.report(tmp_path)
    assert "**510/700**" in body
    assert "main-55, main-56, main-57" in body
    assert "target reached" not in body


def test_cli_and_empty_index(tmp_path, capsys):
    catalogue(tmp_path)
    morning.main([str(tmp_path)])
    printed = capsys.readouterr().out
    assert "No verified matches yet." in printed
    output = tmp_path / "reports" / "morning.md"
    morning.main([str(tmp_path), "--out", str(output)])
    assert output.read_text(encoding="utf8") == printed
    assert not capsys.readouterr().out


@pytest.mark.parametrize("parity,first,second", [("blue", 550, 1050), ("red", 800, 1300)])
@pytest.mark.parametrize("pause", [0, 30])
def test_reopenings_use_active_clock_and_recorded_positions(tmp_path, parity, first, second, pause):
    branch, index = ("main", 55) if pause else ("ferry", 41)
    row = trial(tmp_path, index, branch=branch, parity=parity, pause=pause)
    frames = np.load(row["archive"])
    i, j = first + pause, second + pause
    frames["chassis_xyz"][i, :, 1] = [-4.24, -4.239, -5.5]
    frames["load"][i] = [10, 60, 6]
    frames["chassis_xyz"][j, :, 1] = [-5.0, -6.25, 0.3]
    frames["load"][j] = [0, 17, 40]
    frames["goals"][i + 15:-1, 0] += 1
    frames["goals"][i + 50:-1, 1] += 4
    frames["goals"][i + 51:-1, 2] += 7
    frames["goals"][j + 70:-1, 1] += 8
    np.save(row["archive"], frames)
    catalogue(tmp_path, row)
    result = morning.report(tmp_path)
    assert f"| {first // 10} / {second // 10} | 16 / 17 | 2 / 1 | 1.5 / 7.0 | 5 / 0 |" in result


def test_no_goals_in_window_and_bad_physical_clock(tmp_path):
    no_goals = trial(tmp_path, 55)
    bad_tick = trial(tmp_path, 56)
    bad_pause = trial(tmp_path, 57)
    for row, key, value in [(bad_tick, "tick", 199), (bad_pause, "phase", "shoot")]:
        frames = np.load(row["archive"])
        frames[key][200, 1] = value
        np.save(row["archive"], frames)
    catalogue(tmp_path, no_goals, bad_tick, bad_pause)
    result = morning.report(tmp_path)
    assert "| 55 / 105 | 0 / 0 | 0 / 0 | none / none | 0 / 0 |" in result
    assert "main-56, main-57" in result
def test_traffic_duration_excludes_auto_pause_and_free_rolling():
    from scripts.rl.team_morning_report import traffic_totals
    frames = np.zeros((1630,3),dtype=[("chassis_xyz","f8",(3,))])
    xy = frames["chassis_xyz"][230:]
    xy[:,1,0]=1.2
    xy[:,2,0]=3.0
    xy[20:,:,1]=np.arange(1,len(xy)-19)[:,None]/10
    assert traffic_totals(frames,30)==(139.9,1.9,1.9)


def test_cutoff_uses_completed_numbered_checkpoint(tmp_path):
    import os
    a,b = trial(tmp_path,59,score=500),trial(tmp_path,60,score=701)
    catalogue(tmp_path,a,b)
    for row,stamp in ((a,1798502400),(b,1798502401)):
        ck=Path(row["run"])/f"{row['index']:04}_team.pt"
        ck.touch()
        os.utime(ck,(stamp,stamp))
    text = morning.report(tmp_path,cutoff=1798502400.)
    assert "main 59" in text and "main 60" not in text and "target reached" not in text
    assert "target reached" in morning.report(tmp_path)
