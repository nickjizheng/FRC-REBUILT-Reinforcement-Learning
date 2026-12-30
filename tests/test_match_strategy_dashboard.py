"""A matched official/random fixture, including a home reload and a late credit."""
from copy import deepcopy
import json

import pytest

from scripts.rl.match_dashboard import live
from scripts.rl.match_dashboard_detail import detail
from scripts.rl.match_dashboard_history import history
from scripts.rl.match_pace import committed_matches, episode_pace, summarize


def fixture():
    paths, episodes = [], []
    for slot, layout in enumerate(("official", "random")):
        # The first volley ends at 10 s. Its last credit arrives while sweeping.
        # Only the official side scores on the later home reload.
        path = []
        for t in range(1600):
            phase = ("exit" if t < 10 else "collect" if t < 15 else "ferry" if t < 25
                     else "collect" if t < 30 else "return" if t < 40 else "shoot" if t < 100
                     else "home" if t < 118 else "shoot" if t < 200 else "exit")
            held = 8 if t < 15 else 3 if t < 25 else 6 if t < 48 else int(112 <= t < 135)
            shots = 6 * int(t >= 48) + int(t >= 135)
            verified = 5 * int(t >= 60) + int(t >= 104) + int(not slot and t >= 200)
            path.append([t, phase, .2, -3., held, shots, verified])
        paths.append(path)
        shifts = dict(ferry_launches=5, delivered_unique=4, recovered_unique=1,
                      converted_unique=1-slot, home_scored_unique=1-slot,
                      away_open_s=73.1, home_open_s=1.8, closed_wait_s=4.5)
        episodes.append(dict(slot=slot, layout=layout, verified=verified, shots=shots,
                             cycles=2-slot, returns=1, reason="horizon", duration=159.9,
                             shifts=shifts))
    summary = dict(label="0093_train", kind="train", stage="match", trials=2, block=8,
                   pace="neural_return_v5", seconds=474., updates=65, seed=137274,
                   verified=13, shots=14, returns=2, handoffs=2, cycles=3, shift_trial=1,
                   official=dict(trials=1,verified=7), random=dict(trials=1,verified=6),
                   shifts=deepcopy([e["shifts"] for e in episodes]))
    return dict(summary=summary, paths=paths, episodes=episodes)


def save(root, doc):
    (root / "metrics.jsonl").write_text(json.dumps(doc["summary"])+"\n")
    (root / "0093_train.json").write_text(json.dumps(doc))


def test_unloads_ferry_and_late_credit_are_separate(tmp_path):
    doc = fixture()
    save(tmp_path, doc)
    official, random = committed_matches(tmp_path)
    for slot, match in enumerate((official, random)):
        a, b, c = match["trips"]
        assert (a["ferry_s"], a["collect_s"], b["home_s"]) == (1., 1., 1.8)
        assert [t["handoff_held"] for t in (a,b,c)] == [6, None, None]
        assert [t["verified"] for t in (a,b,c)] == [5, 2-slot, 0]
        assert [t["complete"] for t in (a,b,c)] == [True, not slot, False]
        assert match["cycles_20s"] == 2-slot
        assert match["mean_departure_load"] == 6
        assert match["shots"] == 7
        assert match["shifts"]["converted_unique"] == 1-slot
        assert b["wait_s"] + b["release_s"] + b["settle_s"] == pytest.approx(b["shoot_s"])
    group = summarize([official,random])["train"]
    assert group["official"]["completed_cycle_means"]["home_s"] == .9
    assert group["random"]["completed_cycle_means"]["ferry_s"] == 1.


def test_credit_on_home_to_shoot_transition_is_not_another_unload():
    doc = fixture()
    ep, path = doc["episodes"][1], doc["paths"][1]
    for row in path[104:118]:
        row[6] -= 1
    pace = episode_pace(ep, path)
    assert pace["cycles"] == 1
    assert pace["trips"][1]["verified"] == 1
    assert not pace["trips"][1]["complete"]


def test_live_handles_simultaneous_ferry_and_home(tmp_path):
    (tmp_path/"watch.json").write_text(json.dumps(dict(status="running", attempt=2,
        timestamp=500, log="worker_002.log")))
    (tmp_path/"worker_002.log").write_text(
        "BATCH_START 0093_train match 137274 2\nSHIFT_STRATEGY 0093_train train\n"
        "OVERNIGHT_TICK 640 [('ferry', 5, 56), ('home', 7, 71)] 7.12\n")
    state = live(tmp_path, 500)
    assert state["strategy"] and state["tick"] == state["scoreTick"] == 640
    assert [(f["phase"], f["score"]) for f in state["fields"]] == [("ferry",56), ("home",71)]


def test_replay_preserves_each_side_and_training_identity(tmp_path):
    doc = fixture()
    save(tmp_path, doc)
    assert history(tmp_path)["rows"][0]["strategy"]
    fields = detail(tmp_path, "0093")["fields"]
    for slot, f in enumerate(fields):
        assert f["shifts"] == doc["summary"]["shifts"][slot]
        assert f["loads"] == [6]
        assert f["cycles"] == 2-slot
        assert [104, .2, -3., 0, 6, "home"] in f["points"]
        assert [118, .2, -3., 1, 6, "shoot"] in f["points"]
    # The reference side also logs timing. It does not have strategy weights.
    del doc["summary"]["shift_trial"]
    save(tmp_path, doc)
    assert not history(tmp_path)["rows"][0].get("strategy")
    assert detail(tmp_path, "0093")["fields"][0]["shifts"] == fields[0]["shifts"]


@pytest.mark.parametrize("error", ["sides","overcredited","time","bad count","missing"])
def test_rejects_inconsistent_shift_totals(tmp_path, error):
    doc = fixture()
    if error == "sides":
        doc["summary"]["shifts"].reverse()
    elif error == "missing":
        del doc["summary"]["shifts"]
        for e in doc["episodes"]:
            del e["shifts"]
    else:
        key, value = {"overcredited": ("converted_unique", 2),
                      "time": ("home_open_s", float("nan")),
                      "bad count": ("ferry_launches", "5")}[error]
        doc["episodes"][0]["shifts"][key] = doc["summary"]["shifts"][0][key] = value
    save(tmp_path, doc)
    assert detail(tmp_path, "0093") is None
    with pytest.raises(ValueError):
        list(committed_matches(tmp_path))
