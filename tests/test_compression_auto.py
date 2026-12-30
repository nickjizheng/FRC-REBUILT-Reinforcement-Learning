"""CPU checks for the independent three-robot compression trial."""
import json
from types import SimpleNamespace as NS

import numpy as np
import pytest

from scripts.rl import compression_auto as auto


def test_variants_keep_a_pinned_control_and_preflight_every_route(monkeypatch):
    checks = []
    monkeypatch.setattr(auto.team_opening, "preflight", lambda p: checks.append(p))
    opening = dict(params=dict(inner=1.78, unopposed=True), controller_sha256="abc")
    arms = dict(current={}, wider=dict(inner=1.825))
    selected = auto.route_variants(opening, arms)
    assert selected["current"] == opening["params"]
    assert selected["wider"] == dict(inner=1.825, unopposed=True)
    assert [p["params"] for p in checks] == list(selected.values())
    assert all(p["controller_sha256"] == "abc" for p in checks)
    assert list(auto.schedule([1, 2], selected)) == [(1, 0), (1, 1), (2, 1), (2, 0)]
    for bad in ({"no_control": {"inner": 1.82}}, {"a": {}, "b": {}},
                {"a": {}, "b": {"inner": 1.78}}, {"a": {}, "b": {"unknown": 3}},
                {"a": {}, "b": {"unopposed": 0}}, {"a": {}, "b": {"inner": True}},
                {"a": {}, "b": {"inner": float("nan")}}):
        with pytest.raises(ValueError):
            auto.route_variants(opening, bad)


def test_rejected_route_stops_before_isaac_launch(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    (source/"match_repairs.json").write_text('{"version":1,"template":"v10"}')
    out = tmp_path/"sweep"
    settings = tmp_path/"routes.json"
    settings.write_text('{"baseline":{},"unsafe":{"inner":0.1}}')
    monkeypatch.setattr(auto.team_opening, "profile_for", lambda *a: dict(params=dict(inner=1.78)))
    def preflight(profile):
        if profile["params"]["inner"] < .8:
            raise ValueError("unsafe")
    monkeypatch.setattr(auto.team_opening, "preflight", preflight)
    with pytest.raises(ValueError, match="unsafe"):
        auto.prepare(NS(out=out, reference=source, routes=settings, profiles=[None]))
    assert not out.exists() and not (tmp_path/"sweep-audit").exists()


def test_jobs_rotate_with_every_seed_and_parse_file(tmp_path):
    file = tmp_path / "profiles.json"
    profiles = [None, {"trim": .95}, {"trim": .97}]
    file.write_text(json.dumps(profiles))
    assert auto.parse_profiles(str(file)) == auto.parse_profiles(json.dumps(profiles)) == profiles
    assert list(auto.schedule([10000, 10001], profiles)) == [
        (10000, 0), (10000, 1), (10000, 2), (10001, 1), (10001, 2), (10001, 0)]
    for bad in ("[]", "[7]", "[false]", "[{\"trim\":NaN}]"):
        with pytest.raises(ValueError):
            auto.parse_profiles(bad)


def test_burst_metrics_count_successes_and_preserve_delay():
    dtype = [('shots', 'i4'), ('goals', 'i4'), ('load', 'i4'), ('action', 'f4', (7,))]
    data = np.zeros((231, 3), dtype=dtype)
    data["load"][0] = 8
    data["load"][70:110, 0] = 66
    data["action"][100:132, 0, 5] = 1
    data["shots"][110:, 0] = 3
    data["shots"][130:, 0] = 4
    data["goals"][120:, 0] = 2
    data["goals"][201:, 0] = 3
    data["load"][140:201, 0] = 12
    a, b, _ = auto.bursts(data)
    assert a["peak"] == 66 and a["net_pickup"] == 8
    assert a["shots"] == 4 and a["goals"] == 3 and a["accuracy"] == .75
    assert a["first_shot_s"] == 11 and a["last_shot_s"] == 13
    assert a["request_to_last_s"] == 3 and a["last_goal_s"] == 20.1
    assert a["burst_shots_s"] == pytest.approx(4/2.1, abs=.001)
    assert b["shots"] == b["goals"] == 0 and b["accuracy"] is None
    assert b["burst_shots_s"] is None and b["request_to_last_s"] is None
    data["shots"][99, 0] = 1
    with pytest.raises(ValueError):
        auto.bursts(data)


def test_fresh_paths_only(tmp_path):
    ref = tmp_path / "ref"
    ref.mkdir()
    out = tmp_path / "sample"
    (tmp_path / "sample-audit").mkdir()
    for bad in (out, ref, ref / "child"):
        with pytest.raises(ValueError):
            auto.prepare(NS(reference=ref, out=bad))
    assert not out.exists() and list(ref.iterdir()) == []


@pytest.mark.parametrize("template,soft,spring", [("v12", True, 10000.), ("v10", False, 40000.)])
def test_profiles_reach_all_robots_and_check_survives_reset(tmp_path, monkeypatch, template, soft, spring):
    from dataclasses import asdict
    from frc_rebuilt.compressed_shot import ShotProfile

    args = NS(out=tmp_path, version=template, physx_dispatcher=False, seeds=[10000],
              profiles=[None, asdict(ShotProfile(drum=.96))],
              contact_contract={"template": template}, opening={"params": {}})
    slots = [NS(controller=NS(large_hopper=False, score_roller_scale=1., compressed_shot=None))
             for _ in range(3)]
    material = NS(GetAttribute=lambda attr: NS(Get=lambda: spring))
    env = NS(stage=NS(GetPrimAtPath=lambda path: material), shared_field=True, slots=slots,
             cfg=NS(press_foam=soft, large_hopper=False), cameras=range(12), fuel_per_env=504)

    def trial(args, env, index, job, progress):
        assert index == 1 and job["profile_id"] == 0
        assert all(slot.controller.compressed_shot is not None for slot in env.slots)
        assert all(slot.controller.compressed_shot.drum == .96 for slot in env.slots)
        progress()
        env.slots[1].controller.compressed_shot = None
        progress()

    args.profiles.reverse()
    monkeypatch.setattr(auto.test_alliance_opening, "trial", trial)
    with pytest.raises(RuntimeError, match="profile changed"):
        auto.run(args, env, lambda: None)
    assert not (tmp_path/"results.json").exists()
    env.cfg.large_hopper = True
    with pytest.raises(RuntimeError, match="geometry"):
        auto.run(args, env, lambda: None)
