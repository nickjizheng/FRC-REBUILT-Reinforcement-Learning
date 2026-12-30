"""Cross-check the match pace report against small synthetic 10 Hz logs."""
import json

import pytest

from scripts.rl.match_pace import committed_matches, episode_pace, summarize


def example():
    # The first and second unloads complete exactly at 10 and 20 seconds.
    path = []
    for t in range(321):
        if t < 200:
            i = t % 100
            phase = "exit" if i < 10 else "collect" if i < 25 else "return" if i < 50 else "shoot"
            held = 8 if i < 20 else 42 if i < 56 else 21 if i < 76 else 0
        else:
            phase = "exit" if t < 210 else "collect" if t < 225 else "return" if t < 240 else "shoot"
            held = 0 if t < 220 else 49 if t < 260 else 40
        shots = sum(n for when, n in [(56, 21), (76, 21), (156, 21), (176, 21), (260, 9)] if t >= when)
        goals = sum(n for when, n in [(67, 20), (100, 20), (167, 20), (200, 20), (300, 8), (301, 1)]
                    if t >= when)
        path.append([t, phase, 0, 0, held, shots, goals])
    episode = dict(slot=0, layout="official", verified=89, blue=89, shots=93,
                   duration=32., cycles=2, reason="horizon")
    return episode, path


def test_counter_boundaries_completed_and_incomplete_cycles():
    match = episode_pace(*example())
    assert (match["score_20s"], match["cycles_20s"], match["score_30s"]) == (80, 2, 88)
    assert match["efficiency"] == pytest.approx(89/93)
    assert match["incomplete_trips"] == 1
    assert match["peak_held"] == 49
    a, b, c = match["trips"]
    assert a["complete"] and b["complete"] and not c["complete"]
    assert (a["exit_s"], a["collect_s"], a["return_s"], a["shoot_s"]) == (1., 1.5, 2.5, 5.)
    assert (a["start_s"], b["start_s"], c["start_s"], c["end_s"]) == (0., 10., 20., 32.)
    assert (a["handoff_held"], a["shots"], a["verified"]) == (42, 42, 40)
    assert (a["wait_s"], a["release_s"], a["settle_s"]) == (2.4, .2, 2.4)
    assert (c["wait_s"], c["release_s"], c["settle_s"]) == (7.9, .1, 0.)
    assert c["verified"] == 9


def test_releases_close_together_include_short_gaps_in_same_volley():
    episode, path = example()
    for row in path[63:76]:
        row[5] = 42
        row[4] = 0
    a = episode_pace(episode, path)["trips"][0]
    assert (a["wait_s"], a["release_s"], a["settle_s"]) == (.5, .8, 3.7)

def test_late_metrics_use_confirmed_goals_and_include_unfinished_loads():
    episode,path=example()
    early=episode_pace(episode,path)
    assert early["goals_after_80s"] is None and early["goals_after_120s"] is None
    for t in range(321,1600):
        n=sum(t>=x for x in (800,801,1200,1201))
        path.append([t,"shoot",0.,0.,40-n,93+n,89+n])
    episode.update(duration=159.9,shots=97,verified=93,blue=93)
    full=episode_pace(episode,path)
    assert full["score_80s"]==90 and full["goals_after_80s"]==3
    assert full["goals_after_120s"]==1 and full["cycles_after_80s"]==0
    assert full["mean_departure_load"]==round((42+42+49)/3,3)
    summary=summarize([dict(full,kind="candidate")])["candidate"]["official"]
    assert summary["scored_after_120s"]==1
    assert summary["departure_means"]["handoff_held"]==full["mean_departure_load"]


def test_late_credits_during_exit_do_not_count_as_new_unload():
    episode, path = example()
    for row in path[100:103]:
        row[6] -= 1
    m = episode_pace(episode, path)
    assert [t["verified"] for t in m["trips"]] == [39, 41, 9]
    assert m["cycles"] == 2


def test_failed_attempt_stays_in_group_and_exploration_stays_separate():
    episode, path = example()
    match = episode_pace(episode, path)
    failed = episode_pace(dict(episode, verified=0, blue=0, shots=0, cycles=0),
                          [[t, "exit", 0, 0, 8, 0, 0] for t in range(321)])
    assert failed["efficiency"] is None
    result = summarize([dict(match, kind="train"), dict(failed, kind="train"),
                        dict(match, kind="candidate"), dict(failed, kind="control"),
                        dict(failed, kind="train", layout="random")])
    group = result["train"]["official"]
    assert group["attempts"] == 2 and group["two_cycles_20s"] == 1
    assert group["match_means"]["verified"] == 44.5
    assert group["completed_cycle_means"]["handoff_held"] == 42
    assert group["efficiency"] == round(89/93, 5)
    assert result["candidate"]["official"]["match_means"]["verified"] == 89
    assert result["control"]["official"]["cycles"] == 0
    assert result["train"]["random"]["completed_cycle_means"]["duration_s"] is None


def test_committed_only_validates_ledger_and_ignores_other_stages(tmp_path):
    episode, path = example()
    record = dict(stage="match", label="0010_train", kind="train", seed=22, block=4,
                  trials=1, verified=89, shots=93, cycles=2)
    batch = dict(summary=record, episodes=[episode], paths=[path])
    (tmp_path/"0011_train.json").write_text("uncommitted")
    (tmp_path/"metrics.jsonl").write_text('{"stage":"assisted"}\n' + json.dumps(record) + '\n')
    trace = tmp_path/"0010_train.json"
    trace.write_text(json.dumps(batch))
    match, = committed_matches(tmp_path)
    assert (match["label"], match["seed"], match["block"]) == ("0010_train", 22, 4)
    path[-1][6] += 1
    trace.write_text(json.dumps(batch))
    with pytest.raises(ValueError, match="counters"):
        list(committed_matches(tmp_path))
    record["seed"] = 99
    trace.write_text(json.dumps(batch))
    with pytest.raises(ValueError, match="summary"):
        list(committed_matches(tmp_path))
