"""Contract tests for the local match history dashboard."""
from hashlib import sha256
import json

import pytest


def load(run):
    from scripts.rl.match_dashboard_history import history
    return json.loads(json.dumps(history(run), allow_nan=False))


def batch(n, kind, seed, scores, **extra):
    a, b = scores
    rec = dict(label=f"{n:04d}_{kind}", kind=kind, stage="match", block=5, updates=48,
               pace="neural_return_v5", assisted=False, seed=seed, physics_threads=4,
               physx_dispatcher=True, trials=2, official=dict(trials=1, verified=a),
               random=dict(trials=1, verified=b), verified=a+b, shots=a+b+1, cycles=4,
               returns=5, handoffs=6, ticks=1599, seconds=417.6)
    if kind == "train":
        rec["ppo"] = {"samples": 1530}
    rec.update(extra)
    return rec


def write(run, records):
    (run/"metrics.jsonl").write_text("".join(json.dumps(r)+"\n" for r in records), encoding="utf8")


def test_only_committed_full_match_pairs_count_even_when_a_layout_scores_zero(tmp_path):
    assert load(tmp_path) == dict(updates=0, block=0, base=None, rows=[], comparisons=[])
    write(tmp_path, [batch(1, "train", 1, (10, 30), stage="trench"),
                     batch(2, "train", 2, (10, 30), trials=4),
                     batch(68, "train", 3, (0, 201))])
    with (tmp_path/"metrics.jsonl").open("ab") as stream:
        stream.write(b'{"label":"0069_control"')
    data = load(tmp_path)
    assert data["updates"] == 48 and data["block"] == 5
    assert data["rows"] == [dict(id="0068", kind="train", pace="neural_return_v5",
                                 seed=3, updates=48, block=5, official=0, random=201, shots=202,
                                 cycles=4, returns=5, departures=6, samples=1530, seconds=417.6)]
    assert data["comparisons"] == []


def test_bad_ledger_entry_cannot_replace_the_last_complete_pair(tmp_path):
    rows = [batch(68, "train", 3, (0, 201))]
    for i, corrupt in enumerate([{"random": {}}, {"verified": 142}, {"seconds": float("nan")},
                                 {"returns": None}, {"ppo": None}], 69):
        rows.append(batch(i, "train", i, (12, 23), updates=i, **corrupt))
    write(tmp_path, rows)
    data = load(tmp_path)
    assert data["updates"] == 48
    assert [r["id"] for r in data["rows"]] == ["0068"]


def test_replays_are_matched_by_digest_seed_and_contract_even_when_queue_paused(tmp_path):
    run = tmp_path/"run"
    run.mkdir()
    directory = tmp_path/"run-audit"/"historical_eval_v4"
    directory.mkdir(parents=True)
    payload = b"immutable weights"
    (run/"0056_train.pt").write_bytes(payload)
    spec = dict(source="0056_train", sha256=sha256(payload).hexdigest(), block=5)
    (directory/"compare.paused.json").write_text(json.dumps(spec))
    one = batch(70, "candidate", 20, (97, 127))
    two = batch(72, "candidate", 21, (222, 50))
    old = batch(56, "train", 1, (106, 0), block=4, pace="neural_return_v4", updates=40)
    write(run, [old, batch(60, "candidate", 5, (216, 185), block=4, pace="neural_return_v4"),
                batch(68, "train", 3, (221, 129)), batch(69, "control", 20, (176, 184), pace="baseline"),
                one, batch(71, "control", 21, (0, 137), pace="baseline"), two])
    replay = batch(70, "historical_eval", 20, (0, 0), paired_with=one["label"],
                   pace=old["pace"], **spec)
    first = directory/"0070_candidate.json"
    first.write_text(json.dumps(dict(summary=replay)))
    data = load(run)
    assert len(data["rows"]) == 7
    assert data["rows"][-1]["samples"] is None
    assert data["comparisons"] == [
        dict(block=5, checkpoint="0068", version="V5", official=[97, 222], random=[127, 50],
             shots=498, cycles=8, returns=10, departures=12, complete=True),
        dict(block=5, checkpoint="0056", version="V4", official=[0], random=[0],
             shots=1, cycles=4, returns=5, departures=6, complete=False)]
    second = directory/"0072_candidate.json"
    replay.update(seed=21, paired_with=two["label"])
    for mismatch in [dict(seed=20), dict(physics_threads=2), dict(sha256="wrong"),
                     dict(assisted=True), dict(source="0068_train"), dict(paired_with=one["label"])]:
        second.write_text(json.dumps(dict(summary={**replay, **mismatch})))
        assert not load(run)["comparisons"][-1]["complete"]
    second.write_text(json.dumps(dict(summary=replay)))
    assert load(run)["comparisons"][-1]["complete"]
    (run/"0056_train.pt").write_bytes(b"unrelated weights")
    assert len(load(run)["comparisons"]) == 1


@pytest.mark.parametrize("side, winner", [("reference", "0068"), ("candidate", "0080")])
def test_comparisons_use_the_actual_neural_pair_and_the_committed_winner(tmp_path, side, winner):
    pair = {}
    for key, name in [("reference", "0068_train"), ("candidate", "0080_train")]:
        raw = name.encode()
        (tmp_path/(name+".pt")).write_bytes(raw)
        pair[key] = dict(source=name, sha256=sha256(raw).hexdigest())
    restart = dict(**pair["reference"], neural_selection={"winner": "current"})
    records = [batch(68, "train", 3, (221, 129)),
               batch(73, "train", 4, (40, 156), block=6, training_restart=restart, updates=49),
               batch(80, "train", 5, (111, 111), block=6, updates=56)]
    for n, kind, seed in [(81, "control", 40), (82, "candidate", 40),
                          (83, "control", 41), (84, "candidate", 41)]:
        records.append(batch(n, kind, seed, (n, 0), block=6, updates=56, neural_pair=pair))
    write(tmp_path, records[:-1])
    assert load(tmp_path)["base"] == "0068"
    records[-1]["comparison"] = dict(neural_winner=pair[side])
    write(tmp_path, records)
    data = load(tmp_path)
    assert data["base"] == winner
    assert data["updates"] == 56
    assert {r["checkpoint"]: r["official"] for r in data["comparisons"]} == {
        "0068": [81, 83], "0080": [82, 84]}
    assert all(row["complete"] for row in data["comparisons"])

@pytest.mark.parametrize("template", ["v7", "v8", "v9", "v10"])
def test_first_live_repaired_block_identifies_its_actual_frozen_reference(tmp_path, template):
    initial = batch(80, "train", 8, (154,212), block=6)
    saved = b"immutable 80"
    ref = dict(source=initial["label"], sha256=sha256(saved).hexdigest())
    (tmp_path/"0080_train.pt").write_bytes(saved)
    contract = dict(version=1, template=template, sha256="abc")
    (tmp_path/"branch.json").write_text(json.dumps(dict(reference=ref, serial=80,
                                                       contact_contract=contract)))
    write(tmp_path, [initial])
    data = load(tmp_path)
    assert data["base"] == "0080" and data["block"] == 7
    assert data["branch"] == dict(after=80, template=template)
    if template in ("v9", "v10"):
        marker = json.loads((tmp_path/"branch.json").read_text())
        marker["pending_validation"] = True
        (tmp_path/"branch.json").write_text(json.dumps(marker))
        assert load(tmp_path)["block"] == initial["block"]
        # Until validation the inherited candidate cannot become the control.
        assert load(tmp_path)["base"] is None
    assert len(data["rows"]) == 1
    candidate = batch(81,"train",9,(124,114),block=7, contact_contract=contract,
                      training_restart=dict(**ref, neural_selection={}))
    write(tmp_path, [initial,candidate])
    assert load(tmp_path)["block"] == 7
    (tmp_path/"0080_train.pt").write_bytes(b"wrong")
    assert "branch" not in load(tmp_path)
