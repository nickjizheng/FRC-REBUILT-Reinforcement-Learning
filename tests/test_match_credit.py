"""Hand-calculated forensic fixtures. No Kit, GPU, learner or policy changes."""
import json

import numpy as np
import pytest
import torch

from frc_rebuilt.rl import score_ppo
from scripts.rl import audit_match_credit as audit

G, L = .9985, .985


def event(tick, kind, dt, value=0., reward=0., **fields):
    public = [0.] * 30
    public[7] = tick / 1600
    return dict(tick=tick, kind=kind, dt=dt, value=value, reward=reward,
                public=public, **fields)


def episode(slot=0, moved=False, goals=0):
    path = [[t, "return" if t < 16 else "shoot", .31 if moved and t >= 12 else 0.,
             0., 8, goals if t == 17 else 0, goals if t == 17 else 0] for t in range(18)]
    return dict(slot=slot, layout="official" if slot == 0 else "random",
                verified=goals, path=path, decisions=[
                    event(0, "return", 1, 1.),
                    event(1, "escape", 15, -2., other_value=1., other_value_same_vector=.8),
                    event(16, "fire", 1, 1., 10.*goals),
                ])


def batch(seed=1, split="train", goals=0):
    return dict(seed=seed, source="0087_train", action_mode="sample", split=split,
                episodes=[episode(0, True, goals), episode(1, False)])


def test_held_action_instant_decision_and_single_discounted_delayed_credit():
    # A five-tick command containing one goal on its third tick already
    # stores a discounted interval reward. No extra discount inside it.
    rows = [event(0, "leave", 0), event(0, "escape", 15),
            event(15, "fire", 5, reward=10*G**3)]
    a, targets = audit.value_targets(rows, "original")
    np.testing.assert_allclose(a, [.1*G**18, (G*L)**15*.1*G**3, .1*G**3], rtol=2e-6)
    np.testing.assert_array_equal(a, targets)
    a, _ = audit.value_targets(rows, "next_exit")
    assert a[0] == pytest.approx(.1*G**18)


def test_reference_matches_actual_torch_gae_and_long_return_including_zero_dt():
    rng = np.random.default_rng(850)
    deltas = rng.choice([0, 1, 4, 6, 15], 240)
    ticks = np.cumsum(deltas)-deltas
    kinds = rng.choice(["intent", "collect", "leave", "escape", "return", "fire"], len(ticks))
    values, rewards = (torch.tensor(rng.normal(size=len(ticks)), dtype=torch.float32)
                       for _ in range(2))
    rows = [event(int(t), str(k), int(dt), v.item(), r.item())
            for t, k, dt, v, r in zip(ticks, kinds, deltas, values, rewards)]
    ref = score_ppo._collection_targets(rewards/100, values, deltas,
                                        [False]*(len(ticks)-1)+[True], kinds)
    for actual, expected in zip(audit.value_targets(rows, "original"), ref):
        np.testing.assert_allclose(actual, expected.numpy(), rtol=2e-6, atol=2e-6)


def test_terminal_zero_and_explicit_truncation_and_next_exit_bootstrap():
    rows = [event(0, "leave", 0), event(0, "return", 4), event(4, "outbound", 1, 3.)]
    assert audit.value_targets(rows, "original")[1][0] == 0
    assert audit.value_targets(rows, "next_exit")[1][0] == pytest.approx(G**4*3)
    for kind in ("return", "leave"):
        a, t = audit.value_targets([event(0, kind, 3, .2)], "original", bootstrap=1.)
        assert a[0] == pytest.approx(G**3-.2)
        assert t[0] == pytest.approx(G**3)
    with pytest.raises(ValueError):
        audit.value_targets([event(0, "return", 2), event(1, "return", 1)], "original")


def test_zero_score_can_have_positive_escape_credit_from_value_jump():
    field = episode()
    result = audit.audit_credit([field])
    group = result["heads"]["escape"]
    expected = 2. + G**15 - (G*L)**15
    assert group["raw"] == pytest.approx(expected)
    assert group["mc"] == 0 and group["value"] == -2
    assert group["tail"] == pytest.approx(-(G*L)**15)
    assert group["jump"] == pytest.approx(3. * G**15)
    assert group["reward"] + group["jump"] + group["drift"] + group["tail"] == pytest.approx(expected)
    assert group["head_gap"] == pytest.approx(2.8)
    assert group["vector_gap"] == pytest.approx(.2)
    assert group["canonical_raw"] == pytest.approx(expected-3.)
    assert result["escape_outcomes"]["stationary"]["count"] == 1
    assert result["transitions"]["escape->fire"]["count"] == 1
    json.dumps(result, allow_nan=False)


def test_fields_isolated_for_bootstrap_joint_for_normalization():
    fields = batch(goals=6)["episodes"]
    result = audit.audit_credit(fields)
    assert result["fields"][1]["heads"]["fire"]["mc"] == 0
    assert result["fields"][0]["heads"]["fire"]["mc"] == pytest.approx(.6)
    full_raw = np.concatenate([audit.value_targets(f["decisions"], "original")[0] for f in fields])
    norm = (full_raw-full_raw.mean())/full_raw.std()
    assert result["fields"][1]["heads"]["escape"]["normalized"] == pytest.approx(norm[4])
    assert result["escape_outcomes"]["moved"]["count"] == 1
    assert result["escape_outcomes"]["stationary"]["count"] == 1
    single = dict(slot=0, decisions=[event(0, "return", 5, .5)])
    assert audit.audit_credit([single])["heads"]["return"]["normalized"] == -.5


def test_one_shared_value_per_tick_and_fail_closed_for_invalid_rows():
    rows = [event(1, "leave", 0, shared_value=2.), event(1, "collect", 3, shared_value=2.)]
    a, _ = audit.value_targets(rows, "shared")
    assert list(a) == [-2., -2.]
    rows[-1]["shared_value"] = 1.
    with pytest.raises(ValueError):
        audit.value_targets(rows, "shared")
    for key, bad in (("dt", -1), ("dt", .5), ("reward", np.nan), ("value", np.inf)):
        item = event(0, "return", 1)
        item[key] = bad
        with pytest.raises(ValueError):
            audit.value_targets([item], "original")


def test_shared_probe_never_uses_dev_targets_hidden_state_or_source_peers():
    train, dev = batch(), batch(2, "dev", 3)
    other_source = dict(batch(3, "dev"), source="0068_train")
    report = audit.compare_batches([train, dev, other_source])
    first = next(g for g in report["groups"] if g["source"] == "0087_train")
    assert first["shared_probe"]["status"] == "held_out"
    assert first["shared_probe"]["heads"]["escape"]["value"] == 0.
    assert first["shared_probe"]["heads"]["escape"]["mc"] > 0.
    assert first["shared_probe"]["heads"]["escape"]["rmse"] > 0.
    assert next(g for g in report["groups"] if g["source"] == "0068_train")[
        "shared_probe"]["status"] == "missing_train"
    with pytest.raises(ValueError, match="seed"):
        audit.compare_batches([train, dict(dev, seed=1)])
    with pytest.raises(ValueError, match="duplicate"):
        audit.compare_batches([train, train])
    train["episodes"][0]["decisions"][1]["public"][27] = 1.
    with pytest.raises(ValueError, match="public"):
        audit.compare_batches([train, dev])


def test_cli_partial_capture_and_discard_short_escape_windows(tmp_path):
    doc = batch()
    field = doc["episodes"][1]
    field["path"] = field["path"][:15]
    field["decisions"] = field["decisions"][:2]
    field["decisions"][1]["dt"] = 13
    (tmp_path/"train.json").write_text(json.dumps(doc))
    out = tmp_path/"report.txt"
    audit.main(["--results", str(tmp_path), "--out", str(out)])
    r = json.loads(out.read_text())
    assert r["groups"][0]["shared_probe"]["status"] == "missing_dev"
    assert r["groups"][0]["splits"]["train"]["escape_outcomes"]["short"]["count"] == 1


def test_reject_incomplete_or_inconsistent_episode():
    field = episode()
    field["path"].pop()
    with pytest.raises(ValueError):
        audit.audit_credit([field])
    with pytest.raises(ValueError):
        audit.audit_credit([dict(episode(), verified=100)])


def test_loaded_and_outbound_recoveries_have_separate_counterfactuals():
    f, g = episode(), episode(1, moved=True)
    g["path"][1][1] = "exit"
    result = audit.audit_credit([f, g])
    assert result["heads"]["escape"]["count"] == 2
    assert result["return_escapes"]["stationary"]["count"] == 1
    assert "moved" not in result["return_escapes"]
    assert "head_gap" not in result["escapes_by_phase"]["exit"]
    original = result["return_escapes"]["stationary"]
    assert original["canonical_mae"] == pytest.approx(1.)
    assert original["mae"] == pytest.approx(2.)
    assert original["arrived"] == 1


def test_production_torch_telemetry_is_cross_checked_for_every_observed_batch():
    b = batch()
    raw = np.concatenate([audit.value_targets(f["decisions"], "original")[0]
                          for f in b["episodes"]])
    norm = (raw-raw.mean())/raw.std()
    b["motion_credit"] = [
        {k: dict(samples=1, ticks=dt, raw_mean=float(raw[i]), ppo_mean=float(norm[i]),
                 positive_fraction=float(norm[i] > 0.))
         for k, i, dt in (("return", j, 1), ("escape", j+1, 15))}
        for j in (0, 3)]
    report = audit.compare_batches([b])
    assert report["validated_batches"] == 1
    b["motion_credit"][1]["escape"]["raw_mean"] = -144.
    with pytest.raises(ValueError, match="motion_credit"):
        audit.compare_batches([b])


def test_refuse_split_by_actor_mode_or_mixed_checkpoint_or_partial_game():
    with pytest.raises(ValueError):
        audit.compare_batches([batch(), dict(batch(), action_mode="mean")])
    with pytest.raises(ValueError):
        audit.compare_batches([dict(batch(), sha256="one"), dict(batch(2), sha256="two")])
    with pytest.raises(ValueError):
        audit.compare_batches([dict(batch(), training=True)])
    b = batch()
    b["episodes"][0]["reason"] = "sensor_fault"
    with pytest.raises(ValueError):
        audit.compare_batches([b])


def test_shared_probe_exposes_held_out_before_after_results_on_identical_keys():
    report = audit.compare_batches([batch(), batch(2, "dev", 3), batch(3, "dev", 4)])
    comparison = report["groups"][0]["shared_probe"]["paired_errors"]
    assert [k["seed"] for k in comparison] == [2, 3]
    for pair in comparison:
        assert pair["return_escapes"]["count"] == 2
        assert pair["return_escapes"]["mae_change"] == pytest.approx(-2)
        assert pair["ordinary_return"]["count"] == 0
        assert pair["before_escape"]["count"] == 2
        assert pair["ordinary_other"]["count"] == 2


def test_reward_and_value_terms_are_separable_before_normalizing():
    field = episode(goals=1)
    result = audit.audit_credit([field])
    row = result["heads"]["escape"]
    assert row["reward_gae"] == pytest.approx((G*L)**15*.1)
    assert row["value_gae"] == pytest.approx(2.+G**15-(G*L)**15)
    assert row["reward_gae"] + row["value_gae"] == pytest.approx(row["raw"])
    assert row["single_swap_raw"] == pytest.approx(row["raw"]-3.)


def test_old_zero_game_decomposition_checks_intervals_and_rejects_activity():
    # Two return ticks then a five-tick late hold. No way to recover full
    # individual values from the archive. Head means still identify the
    # value-mediated term after subtracting GAE with V=0.
    ep = dict(reason="horizon", shots=0, verified=0,
              events=[dict(t=1, phase="return"), dict(t=3, kind="escape", action=[1., 0., 0.])],
              components=dict(time=-.08, goals=0., miss=0., lost=0., home=0., pickup=1.))
    path = [[t, "return" if t else "collect", 0., 0., 8, 0, 0,
             float(3 <= t < 8), 0., 0.] for t in range(9)]
    stats = dict(escape=dict(samples=1, ticks=5, raw_mean=.6),
                 **{"return": dict(samples=2, ticks=2, raw_mean=-.4)})
    results = audit.failed_return_credit(ep, path, stats)
    assert results["escape"]["reward_gae"] == pytest.approx(-.0001*sum(G**s for s in range(5)))
    assert results["escape"]["value_gae"] == pytest.approx(.6-results["escape"]["reward_gae"])
    with pytest.raises(ValueError):
        audit.failed_return_credit(dict(ep, shots=1), path, stats)
    path[5][7] = 0.
    with pytest.raises(ValueError):
        audit.failed_return_credit(ep, path, stats)


def test_positive_advantage_due_to_bootstrap_despite_overvalued_failed_escape():
    # The whole observed return is zero and the escape head is optimistic.
    # A *more* optimistic following head can nevertheless turn GAE positive.
    f = episode()
    f["decisions"][1]["value"] = 1.
    f["decisions"][2]["value"] = 10.
    row = audit.audit_credit([f])["heads"]["escape"]
    assert row["raw"] > 0 and row["mc_advantage"] == -1.
    assert row["bootstrap_error"] == pytest.approx((G**15-(G*L)**15)*10.)
    assert row["raw"] == pytest.approx(row["mc_advantage"]+row["bootstrap_error"])
    assert row["positive_vs_nonpositive_mc"] == 1


def test_cli_cannot_overwrite_historical_evidence_or_current_tapes(tmp_path):
    f = tmp_path/"batch.json"
    f.write_text(json.dumps(batch()))
    saved = f.read_bytes()
    for opt in ("--rows", "--out"):
        with pytest.raises(SystemExit):
            audit.main(["--results", str(tmp_path), opt, str(f)])
    assert f.read_bytes() == saved
    with pytest.raises(SystemExit):
        audit.main(["--results", str(tmp_path), "--out", str(tmp_path/"next.json")])
