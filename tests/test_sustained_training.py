import numpy as np
import pytest

from scripts.rl.train_spatial import environment_config, parse_args, evaluation_summary


def test_sustained_trench_from_standard_pose_no_early_success(tmp_path):
    args = parse_args(["train", "--out", str(tmp_path), "--stage", "sustained_collect",
                       "--data", str(tmp_path), "--num-envs", "8", "--validation-seed", "6388"])
    cfg = environment_config(args.stage, 1, args.num_envs)
    assert cfg.sustained_collection and cfg.stage_d_opener_span_s == 20
    assert cfg.cycle_v2_reset_modes == ("trench_collect",)
    assert cfg.stage_d_preload and cfg.spawn_under_trench and not cfg.trench_start_jitter
    assert cfg.surround_observation and cfg.spatial_only
    assert not cfg.balanced_collection_layouts
    assert args.validation_seed == 6388
    old = environment_config("trench_collect", 42, 8)
    assert not old.sustained_collection and old.stage_d_opener_span_s == 12


def test_hold_15_on_horizon_counts_for_sustained_only():
    rows = [dict(terminal=dict(terminal_reason="horizon", new_held=n, scored=0,
                               sustained_collection=True, fuel_layout="official"),
                 peak_load=n+8, unhealthy=False) for n in (0, 14, 15, 41)]
    stats = evaluation_summary(rows, False)
    assert stats["successes"] == 2
    assert stats["collection"]["mean_new_held"] == 17.5
    for row in rows:
        row["terminal"].pop("sustained_collection")
    assert evaluation_summary(rows, False)["successes"] == 0


def test_rehearsal_and_parallel_checks_require_sustained_collection(tmp_path):
    params = ["train", "--out", str(tmp_path), "--validation-seed", "12"]
    with pytest.raises(SystemExit):
        parse_args(params)
    with pytest.raises(SystemExit):
        parse_args(params + ["--stage", "sustained_collect", "--num-envs", "3"])


def test_mirrored_wall_does_not_block_turning_away_from_it():
    from frc_rebuilt.rl.spatial_targets import _approach
    evidence = np.zeros((40,40))
    wall = np.zeros_like(evidence, bool)
    evidence[11,12] = 8
    wall[:,22] = True
    left, lc = _approach(evidence, wall, 1., 0.)
    right, rc = _approach(evidence[:,::-1], wall[:,::-1], 1., 0.)
    assert lc > 0 and lc == rc
    np.testing.assert_allclose(left, np.array(right)*[-1.,1.,-1.], atol=1.e-6)
