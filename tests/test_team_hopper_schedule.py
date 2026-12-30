"""Check team hopper staging without importing Isaac or the Torch runtime."""
import json
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest

from scripts.rl import train_team


V10 = {"version": 1, "template": "v10"}
V11 = {"version": 1, "template": "v11", "overlay": "test_overlay", "sha256": "abc"}
PLAN = {"version": 1, "first_index": 107, "capacity": 90}


@pytest.fixture
def run(tmp_path):
    source, out = tmp_path / "source", tmp_path / "new_team"
    source.mkdir()
    out.mkdir()
    (source / "match_repairs.json").write_text(json.dumps(V10))
    return source, out


def solo():
    return NS(fullness=NS(capacity=np.array(72., dtype=np.float32)))


def test_stages_only_the_scheduled_worker_without_changing_the_solo_source(run):
    source, out = run
    marker = out / "team_hopper.json"
    destination = out / "match_repairs.json"
    assert train_team.stage_hopper(source, out, 107) is None
    assert json.loads(destination.read_bytes()) == V10
    marker.write_text(json.dumps(PLAN))
    assert train_team.stage_hopper(source, out, 107) is None
    assert json.loads(destination.read_bytes()) == V10
    assert train_team.stage_hopper(source, out, 115) == PLAN
    assert json.loads(destination.read_bytes()) == {"version": 1, "template": "v11"}
    assert json.loads((source / "match_repairs.json").read_bytes()) == V10


def test_relaunch_prepares_v11_config_without_changing_checkpoint_contract(run, monkeypatch, contact_assets):
    from frc_rebuilt.rl.match_contacts import configure

    source, out = run
    for name in ("solo.pt", "collector.pt", "navigator.pt"):
        (source / name).write_bytes(name.encode())
    (source / "config.json").write_text(json.dumps({
        "collector": str(source / "collector.pt"), "navigator": str(source / "navigator.pt")}))
    # Run the real launcher only up to the boundary where SimApp would start.
    monkeypatch.setattr(train_team, "check_commit", lambda **kwargs: None)
    monkeypatch.setattr(train_team.overnight, "simulate", lambda *args, **kwargs: None)
    cmd = ["train_team.py", "--source", str(source / "solo.pt"), "--out", str(out), "--episodes"]
    monkeypatch.setattr(sys, "argv", cmd + ["107"])
    train_team.main()
    inherited = json.loads((out / "team_config.json").read_bytes())
    (out / "team_hopper.json").write_text(json.dumps(PLAN))
    monkeypatch.setattr(sys, "argv", cmd + ["115"])
    train_team.main()
    assert json.loads((out / "team_config.json").read_bytes()) == inherited
    cfg = NS(template_usd=str(contact_assets / "template.usd"))
    contact = configure(out, cfg)
    assert cfg.large_hopper and cfg.fuel_skirt and cfg.pickup_clearance
    assert contact["template"] == "v11" and contact["overlay"] and len(contact["sha256"]) == 64


@pytest.mark.parametrize("change", [
    {"first_index": 108}, {"first_index": 2}, {"first_index": 107.0},
    {"version": 2}, {"template": "v10"}, {"capacity": True}, {"capacity": 0},
    {"capacity": float("nan")}, {"capacity": 505},
])
def test_invalid_block_or_capacity_cannot_change_the_scene(run, change):
    source, out = run
    (out / "team_hopper.json").write_text(json.dumps(PLAN | change))
    with pytest.raises(ValueError):
        train_team.stage_hopper(source, out, 115)
    assert not (out / "match_repairs.json").exists()


def test_unrelated_source_cannot_be_silently_upgraded(run):
    source, out = run
    (source / "match_repairs.json").write_text(json.dumps({"version": 1, "template": "v8"}))
    (out / "team_hopper.json").write_text(json.dumps(PLAN))
    with pytest.raises(ValueError):
        train_team.stage_hopper(source, out, 115)
    assert not (out / "match_repairs.json").exists()


@pytest.mark.parametrize("prior", [{}, {"contact_contract": V10}])
def test_switch_from_inherited_checkpoint_and_resume_with_the_measured_capacity(prior):
    model = solo()
    result = train_team.hopper_record(PLAN, V11, 107, prior, model)
    assert result["contact_contract"] == V11
    assert result["hopper"] == PLAN
    assert result["fullness_capacity"] == float(model.fullness.capacity) == 90
    restored = solo()
    assert train_team.hopper_record(PLAN, V11, 108, result, restored) == result
    assert float(restored.fullness.capacity) == 90


def test_geometry_only_keeps_the_frozen_model_preference():
    model = solo()
    plan = {"version": 1, "first_index": 107}
    result = train_team.hopper_record(plan, V11, 107, {}, model)
    assert result["fullness_capacity"] == float(model.fullness.capacity) == 72
    with pytest.raises(ValueError):
        train_team.hopper_record(PLAN, V11, 107, {}, NS(fullness=None))


def test_preexisting_worker_and_legacy_checkpoint_leave_fullness_unchanged():
    model = solo()
    record = train_team.hopper_record(None, V10, 101, {}, model)
    assert record["contact_contract"] == V10
    assert float(model.fullness.capacity) == 72
    assert "hopper" not in record


@pytest.mark.parametrize("start,plan,contract", [
    (106, PLAN, V11), (108, PLAN, V11), (107, PLAN, V10), (107, None, V11)
])
def test_no_straddling_or_retroactive_enablement(start, plan, contract):
    with pytest.raises(ValueError):
        train_team.hopper_record(plan, contract, start, {}, solo())


@pytest.mark.parametrize("plan,contract", [
    (None, V10), (PLAN | {"capacity": 95}, V11),
    (PLAN, V11 | {"overlay": "different"}), (PLAN, V11 | {"sha256": "changed"}),
])
def test_removing_or_replacing_the_experiment_is_rejected_on_resume(plan, contract):
    prior = {"contact_contract": V11, "hopper": PLAN, "fullness_capacity": 90}
    with pytest.raises(ValueError):
        train_team.hopper_record(plan, contract, 109, prior, solo())
