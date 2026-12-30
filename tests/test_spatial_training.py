import numpy as np
import pytest


def test_recheck_collection_does_not_train_or_save(monkeypatch, tmp_path):
    import json
    from scripts.rl import train_spatial as entry, validate_collection as checks
    argv = ["validate", "--stage", "sustained_collect", "--num-envs", "8",
            "--out", str(tmp_path), "--validation-seed", "8206"]
    with pytest.raises(SystemExit):
        entry.parse_args(argv)
    args = entry.parse_args(argv + ["--resume", "frozen.pt"])
    model, env = object(), object()
    monkeypatch.setattr(entry, "learner", lambda args: (model, None, {}, 26400, 165))
    monkeypatch.setattr(entry, "train", lambda *a: pytest.fail("unexpected training"))
    monkeypatch.setattr(entry, "save", lambda *a: pytest.fail("unexpected write"))
    def validate(field, actor, device, seed):
        assert field is env and actor is model and seed == 8206
        return {"summary": {"trials": 8}, "seed": seed}
    monkeypatch.setattr(checks, "validate_collection", validate)
    entry.online(args, env)
    assert json.loads((tmp_path / "validation.json").read_text())["steps"] == 26400
    for change in (["--validation-seed", "-1"], ["--num-envs", "1"], ["--stage", "full"]):
        with pytest.raises(SystemExit):
            entry.parse_args(argv + ["--resume", "frozen.pt", *change])


def test_defer_usd_sync_only_at_camera_ticks(tmp_path):
    from scripts.rl.train_spatial import parse_args, environment_config
    from frc_rebuilt.rl.vec_env import VecCompetitionEnv
    from unittest.mock import Mock
    params = ["train", "--out", str(tmp_path), "--stage", "trench_collect"]
    assert not parse_args(params).defer_usd
    args = parse_args([*params, "--defer-usd"])
    env = object.__new__(VecCompetitionEnv)
    env.cfg = environment_config(args.stage, 42, 2)
    env.cfg.defer_usd = args.defer_usd
    env.sim = Mock()
    context = env.sim.get_physics_context()
    context.get_physx_update_transformations_settings.return_value = (True, True, False)
    events = []
    context.set_physx_update_transformations_settings.side_effect = lambda **opts: events.append(opts)
    env.sim.step.side_effect = lambda render: events.append(render)
    for _ in range(5):
        env._action_frame(render=False)
    env._action_frame(render=True)
    assert [x for x in events if isinstance(x, bool)] == [False] * 20 + [True]
    assert events[0] == dict(update_to_usd=False, update_velocities_to_usd=False)
    assert events[-2:] == [dict(update_to_usd=True, update_velocities_to_usd=False), True]
    env.close()
    assert events[-1] == dict(update_to_usd=True, update_velocities_to_usd=True)


@pytest.mark.parametrize("mode", ["train", "evaluate"])
def test_default_run_uses_the_exact_interactive_trench_start(tmp_path, mode):
    from scripts.rl.train_spatial import parse_args, environment_config
    args = parse_args([mode, "--out", str(tmp_path)])
    cfg = environment_config(args.stage, args.seed, args.num_envs)
    assert cfg.cycle_v2_reset_modes == ("full",)
    assert cfg.spawn_under_trench and cfg.stage_d_preload
    assert not cfg.trench_start_jitter and not cfg.lock_storage_extended
    assert environment_config("full", 1, 2).trench_start_jitter


def test_collection_drills_and_camera_capture_remain_available(tmp_path):
    from scripts.rl.train_spatial import parse_args
    target = ["--out", str(tmp_path)]
    assert parse_args(["capture", *target]).stage == "collect"
    assert parse_args(["train", "--stage", "collect", *target]).stage == "collect"
    assert parse_args(["evaluate", "--paired", *target]).stage == "collect"


def test_collect_and_official_game_use_distinct_resets_and_scoring():
    from scripts.rl.train_spatial import environment_config
    collect = environment_config("collect", 42, 1)
    full = environment_config("full", 42, 1)
    for cfg in (collect, full):
        assert cfg.cameras and cfg.surround_observation and cfg.spatial_collection
        assert cfg.stagec_v2 and cfg.proprio_noise_std == 0.
    assert collect.cycle_v2_reset_modes == ("collect",)
    assert not collect.spawn_under_trench
    assert full.cycle_v2_reset_modes == ("full",)
    assert full.spawn_under_trench and not full.lock_storage_extended
    assert full.stage_d and full.stage_d_preload and not full.sandbox_scoring and full.episode_len_s == 160


def test_pair_score_requires_both_decisions_and_penalizes_sitting_still():
    from scripts.rl.train_spatial import pair_summary
    left = np.array([-.4, -.3, -.4, 0])
    right = np.array([.4, -.3, .4, 0])
    stats = pair_summary(left, right)
    assert stats["both_correct"] == 2
    assert stats["correct"] == 5
    assert stats["pairs"] == 4
    with pytest.raises(ValueError):
        pair_summary(left, right[:-1])


def test_checkpoint_cannot_silently_cross_sensor_contracts(tmp_path):
    import torch
    from scripts.rl.train_spatial import save, load
    from frc_rebuilt.rl.spatial_model import SpatialPolicy
    model = SpatialPolicy()
    dest = tmp_path / "learner.pt"
    optimizer = torch.optim.Adam(model.parameters())
    save(dest, model, optimizer, {"rig": "cameraA"}, 23, 5)
    expected = model.log_std.detach().clone()
    with torch.no_grad():
        model.log_std.zero_()
    with pytest.raises(ValueError):
        load(dest, model, None, {"rig": "cameraB"})
    assert load(dest, model, optimizer, {"rig": "cameraA"}) == (23, 5)
    torch.testing.assert_close(model.log_std, expected)
    assert load(dest, model, None, {"rig": "cameraA"}) == (0, 0)


def test_bootstrap_trains_the_visual_encoder_from_visible_fuel():
    import torch
    from scripts.rl.train_spatial import bootstrap_step
    from frc_rebuilt.rl.spatial_model import SpatialPolicy
    from frc_rebuilt.rl.spatial_targets import collection_targets

    frames = np.zeros((2, 5, 160, 160), np.uint8)
    frames[:, 4] = 255
    frames[:, 3] = 32
    frames[0, :, 48:56, 60:68] = np.array([220, 180, 25, 44, 255])[:, None, None]
    frames[1] = frames[0, :, :, ::-1]
    states = np.zeros((2, 30), np.float32)
    states[:, [2, 24]] = 1
    data = tuple(map(torch.from_numpy, (frames, states, *collection_targets(frames, states))))
    model = SpatialPolicy()
    before = next(model.encoder.parameters()).detach().clone()
    losses = bootstrap_step(model, torch.optim.Adam(model.parameters()), data)
    assert all(np.isfinite(list(losses.values()))) and losses["density"] > 0
    assert not torch.equal(next(model.encoder.parameters()), before)


def test_ppo_guidance_fades_and_does_not_reappear_after_resuming():
    from scripts.rl.train_spatial import guide_weight
    assert guide_weight(0, 1000) > guide_weight(500, 1000) > 0
    assert guide_weight(1000, 1000) == guide_weight(1200, 1000) == 0.
    assert guide_weight(0, 0) == 0.


def test_unhealthy_members_are_reported_and_never_help_pair_accuracy():
    from scripts.rl.train_spatial import evaluation_summary

    rows = [dict(episode=i, layout=layout, first_drive=[x, .4, .1], peak_load=15,
                 unhealthy=(i == 0 and layout == "right"),
                 terminal=dict(terminal_reason="skill_success", scored=0))
            for i in range(2) for layout, x in [("left", -.3), ("right", .3)]]
    result = evaluation_summary(rows, paired=True)
    assert result["healthy"] == 3 and result["trials"] == 4
    assert result["first_drive"]["both_correct"] == 1 and result["excluded_pairs"] == 1
    assert evaluation_summary(rows[:2], paired=True)["first_drive"] is None
    rows[0]["terminal"] = None
    assert evaluation_summary(rows, paired=False)["successes"] == 2
