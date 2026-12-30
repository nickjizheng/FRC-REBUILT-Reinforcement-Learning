"""Read-only replay details from the same committed records as training."""
import json

import pytest

from scripts.rl.match_dashboard_detail import detail


@pytest.fixture
def batch():
    episodes, paths = [], []
    for slot, layout in enumerate(("official", "random")):
        path = []
        for tick in range(1600):
            phase = ("exit" if tick < 3 else "collect" if tick < 42 else
                     "return" if slot or tick < 90 or tick >= 930 else
                     "shoot" if tick < 900 else "exit" if tick < 910 else "collect")
            score = 0 if slot else int(tick >= 103) + int(tick >= 802)
            load = 8 if tick < 40 else 22 if slot or tick < 200 else 0 if tick < 918 else 14
            path.append([tick, phase, 0.5, -2., load, score, score])
        paths.append(path)
        episodes.append(dict(slot=slot, layout=layout, verified=score, shots=score, blue=score,
                             cycles=1-slot, returns=1-slot, reason="horizon", duration=159.9))
    summary = dict(label="0074_train", kind="train", trials=2, stage="match", seed=121,
                   verified=2, shots=2, cycles=1, returns=1)
    return dict(summary=summary, paths=paths, episodes=episodes)


def save(run, batch):
    row = batch["summary"]
    (run/"metrics.jsonl").write_text(json.dumps(row)+"\n")
    (run/(row["label"]+".json")).write_text(json.dumps(batch))


@pytest.mark.parametrize("kind", ["train", "candidate", "control"])
def test_returns_both_layouts_with_unsuccessful_returns_and_event_ticks(tmp_path, batch, kind):
    batch["summary"].update(kind=kind, label="0074_"+kind)
    save(tmp_path, batch)
    result = detail(tmp_path, "0074")
    assert result["id"] == "0074"
    official, random = result["fields"]
    points = official.pop("points")
    assert official == dict(layout="official", score=2, shots=2, cycles=1, at20=1, at80=1,
                            late=1, loads=[22, 14], returns=1)
    assert random["layout"] == "random" and random["score"] == random["returns"] == 0
    assert random["loads"] == [22]
    kept = sorted(set(range(0, 1600, 5)) | {3, 42, 103, 802, 1599})
    assert [p[0] for p in points] == kept
    assert points[-1] == [1599, 0.5, -2., 14, 2, "return"]
    assert [103, 0.5, -2., 22, 1, "shoot"] in points


def test_missing_or_uncommitted_records_are_unavailable(tmp_path, batch):
    assert detail(tmp_path, "0074") is None
    save(tmp_path, batch)
    for value in ["0075", 74, "74", "００７４", "../0074", "0074_train", "0074\n"]:
        assert detail(tmp_path, value) is None
    (tmp_path/"metrics.jsonl").write_text("")
    assert detail(tmp_path, "0074") is None
    batch["summary"]["label"] = "0074_other"
    save(tmp_path, batch)
    assert detail(tmp_path, "0074") is None


@pytest.mark.parametrize("issue", ["summary", "counter", "score", "slots", "short", "layout",
                                    "stage", "position", "truncated"])
def test_declines_untrustworthy_replays(tmp_path, batch, issue):
    row = batch["summary"]
    if issue == "counter":
        batch["paths"][0][201][6] = 0
    elif issue == "score":
        row["verified"] += 1
    elif issue == "slots":
        row["trials"] = 1
    elif issue == "short":
        batch["paths"][1].pop()
        batch["episodes"][1]["duration"] = 159.8
    elif issue == "layout":
        batch["episodes"][0]["layout"] = "random"
    elif issue == "stage":
        row["stage"] = "trench"
    elif issue == "position":
        batch["paths"][0][0][2] = float("nan")
    save(tmp_path, batch)
    if issue == "summary":
        row["seed"] += 1
        (tmp_path/"metrics.jsonl").write_text(json.dumps(row)+"\n")
    if issue == "truncated":
        (tmp_path/"0074_train.json").write_text("{")
    assert detail(tmp_path, "0074") is None
