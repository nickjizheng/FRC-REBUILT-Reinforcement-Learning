"""Synthetic files exercise the read-only progress monitor without Isaac."""
import json
import os


def _run(root, rows, stage="opener"):
    cfg = dict(mode="train", stage=stage, updates=8, steps=10, num_envs=2, save_every=2)
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf8")
    path = root / "metrics.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf8")
    return path


def test_resume_distinguishes_episode_steps_from_trained_steps_and_ignores_partial_tail(tmp_path):
    from scripts.rl.monitor_spatial import summarize

    rows = [dict(steps=200, updates=10),
            dict(update=11, steps=220, rollout_s=2., learn_s=1.),
            dict(update=12, steps=240, rollout_s=6., learn_s=1., robots=[{"load": 4}]),
            dict(step=246, episode={"terminal_reason": "horizon"})]
    path = _run(tmp_path, rows)
    with path.open("ab") as f:
        f.write(b'{"update":13,"steps":260,"robots":[')
    checkpoint = tmp_path / "latest.pt"
    checkpoint.write_bytes(b"content never deserialized")
    os.utime(checkpoint, (1000, 1000))
    os.utime(path, (1010, 1010))
    result = summarize(tmp_path, now=1012)
    assert result["latest_step"] == 246
    assert result["trained_steps"] == 240 and result["target_steps"] == 360
    assert result["update"] == 12 and result["target_update"] == 18
    assert result["steps_per_s"] == 4 and result["eta_s"] == 30
    assert result["robots"] == [{"load": 4}]
    assert result["checkpoint_age_s"] == 12 and result["metrics_age_s"] == 2
    assert result["partial_tail"] and result["bad_rows"] == 0
    assert result["health"] == "recent" and result["checkpoint"] == "present"


def test_windows_count_timeouts_and_reject_unhealthy_metrics(tmp_path):
    from scripts.rl.monitor_spatial import summarize

    def event(i, reason, success=False):
        return dict(step=i, episode=dict(
            cleared_trench=success, clear_s=1.5 if success else None,
            first_pickup_s=2.5 if success else None, terminal_reason=reason,
            fuel_layout="random" if success else "official",
            side_wall_s=0.0 if success else 9.0,
            new_held=2 if success else 0, peak_new_held=4 if success else 1,
        ))

    rows = [event(i, "horizon") for i in range(11)]
    rows += [event(i, "skill_success", True) for i in range(11, 19)]
    rows += [event(19, "horizon"), event(20, "unhealthy", True)]
    path = _run(tmp_path, rows)
    with path.open("ab") as f:
        f.write(b'invalid\n')
    result = summarize(tmp_path)
    assert result["recent_10"]["mean_side_wall_s"] == 1.0
    assert result["recent_10"]["by_layout"] == {
        "random": {"trials": 8, "successes": 8},
        "official": {"trials": 1, "successes": 0},
    }
    assert result["episodes"] == 21 and result["bad_rows"] == 1
    assert result["health"] == "attention"
    assert result["prior_10"]["healthy"] == 10
    assert result["prior_10"]["mean_clear_s"] is None
    stats = result["recent_10"]
    assert stats["healthy"] == 9 and stats["unhealthy"] == 1
    assert stats["successes"] == stats["cleared"] == stats["picked_up"] == 8
    assert stats["mean_clear_s"] == 1.5 and stats["mean_first_pickup_s"] == 2.5
    assert stats["mean_new_held"] == 1.778 and stats["mean_peak_new_held"] == 3.667


def test_bad_episode_or_timing_cannot_poison_other_samples(tmp_path):
    from scripts.rl.monitor_spatial import summarize

    _run(tmp_path, [
        dict(update=1, steps=20, rollout_s=2., learn_s=2.),
        dict(update=2, steps=40, rollout_s=float("nan"), learn_s=2.),
        dict(step=42, episode={"terminal_reason": "horizon", "peak_new_held": "bad"}),
        dict(step=44, episode={"terminal_reason": "horizon", "new_held": 0}),
    ])
    result = summarize(tmp_path)
    assert result["bad_rows"] == 2 and result["health"] == "attention"
    assert result["episodes"] == 1 and result["trained_steps"] == 20
    assert result["latest_step"] == 44 and result["steps_per_s"] == 5
    assert result["recent_10"]["mean_new_held"] == 0


def test_startup_staleness_and_completion_are_read_only(tmp_path, capsys):
    from scripts.rl.monitor_spatial import main, summarize

    _run(tmp_path, []).unlink()
    main([str(tmp_path)])
    result = json.loads(capsys.readouterr().out)
    assert result["health"] == "waiting" and result["eta_s"] is None
    assert {p.name for p in tmp_path.iterdir()} == {"config.json"}

    metrics = _run(tmp_path, [dict(update=2, steps=40, steps_per_s=5)])
    os.utime(metrics, (10, 10))
    assert summarize(tmp_path, now=4000)["health"] == "stale"
    assert summarize(tmp_path, now=4000)["checkpoint"] == "missing"

    _run(tmp_path, [dict(update=8, steps=160, steps_per_s=5)])
    checkpoint = tmp_path / "latest.pt"
    checkpoint.touch()
    assert summarize(tmp_path)["checkpoint"] == "empty"
    checkpoint.write_bytes(b"snapshot")
    result = summarize(tmp_path)
    assert result["health"] == "at_target" and result["eta_s"] == 0


def test_collection_summary_tracks_final_holds_and_zero_pickups_separately():
    from scripts.rl.monitor_spatial import collection_summary

    rows = [
        dict(new_held=n, peak_new_held=n, fuel_layout="random" if n < 10 else "official",
             first_pickup_s=None if n == 0 else 3.2, terminal_reason="horizon")
        for n in range(20)
    ]
    rows.extend([dict(new_held=90, terminal_reason="unhealthy"), dict(scored=10)])
    summary = collection_summary(iter(rows))
    assert summary["trials"] == 20 and summary["zero_pickups"] == 1
    assert summary["median_new_held"] == summary["mean_new_held"] == 9.5
    assert summary["p10_new_held"] == 1.9 and summary["worst_10pct_mean_new_held"] == 0.5
    assert summary["reached_15"] == 5 and summary["rate_15"] == .25
    assert summary["by_layout"]["random"]["rate_15"] == 0
    assert summary["by_layout"]["official"]["rate_15"] == .5
    lost = collection_summary([dict(new_held=0, peak_new_held=18, first_pickup_s=4)])
    assert lost["zero_pickups"] == lost["reached_15"] == 0
    assert lost["p10_new_held"] == lost["worst_10pct_mean_new_held"] == 0
    empty = collection_summary([])
    assert empty["trials"] == 0 and empty["rate_15"] is None and empty["median_new_held"] is None


def test_sustained_results_use_final_fuel_and_keep_legacy_success_semantics(tmp_path):
    from scripts.rl.monitor_spatial import summarize

    rows = [dict(step=i, episode=dict(terminal_reason="horizon", fuel_layout="official",
                                     new_held=16 if i >= 91 else 0)) for i in range(101)]
    _run(tmp_path, rows, stage="sustained_collect")
    result = summarize(tmp_path)
    assert result["recent_10"]["successes"] == 10
    assert result["recent_10"]["by_layout"]["official"]["successes"] == 10
    assert result["prior_10"]["collection"]["rate_15"] == 0
    assert result["recent_10"]["collection"]["rate_15"] == 1
    assert result["recent_100_collection"]["trials"] == 100
    assert result["recent_100_collection"]["zero_pickups"] == 90
    assert result["recent_100_collection"]["rate_15"] == .1
    assert result["prior_10"]["healthy"] == 10
    _run(tmp_path, rows, stage="trench_collect")
    assert summarize(tmp_path)["recent_10"]["successes"] == 0
