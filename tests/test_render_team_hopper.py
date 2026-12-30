"""A replay must use the recorded match's hopper even after a branch upgrade."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.rl import render_team_record as replay, step_trace


def recording(tmp_path):
    run = tmp_path/"demo"
    run.mkdir()
    folder = tmp_path/"demo-audit"/"full_physics"
    folder.mkdir(parents=True)
    rows = step_trace._start_physics(folder, None, SimpleNamespace(slots=range(3), fuel_per_env=504), 12)
    rows["tick"] = np.arange(1600)[:, None]
    rows["phase"] = "collect"
    rows["chassis_wxyz"][:, :, 0] = 1.
    rows.flush()
    path = Path(rows.filename)
    (run/"0012_capture.json").write_text(json.dumps(dict(archive=str(path))))
    return path, run


def test_renderer_pins_hopper_per_match_and_rejects_mixed_frames(tmp_path):
    path, run = recording(tmp_path)
    # A retry of the same seed is a different archive and has a different hopper.
    (run/"0011_capture.json").write_text(json.dumps(dict(archive=str(path.with_name("seed_12_other.npy")))))
    (run/"0011_result.json").write_text(json.dumps(dict(index=11)))
    contract = dict(version=1, template="v11", sha256=replay.GUARDED_TEMPLATE[1],
                    overlay="fuel_skirt_retry_clearance_hopper_v1")
    result = run/"0012_result.json"
    result.write_text(json.dumps(dict(index=12, contact_contract=contract)))
    (run/"match_repairs.json").write_text(json.dumps(dict(version=1, template="v10")))
    out = tmp_path/"video"
    replay.prepare(path, out, field_only=True)
    assert json.loads((out/"team_render.json").read_bytes()).get("contact_contract") == contract
    (out/"frames"/"0000.jpg").touch()
    result.write_text(json.dumps(dict(index=12)))
    (run/"match_repairs.json").write_text(json.dumps(dict(version=1, template="v11")))
    with pytest.raises(ValueError, match="render mode"):
        replay.prepare(path, out, field_only=True)
    legacy = tmp_path/"legacy"
    replay.prepare(path, legacy, field_only=True)
    assert "contact_contract" not in json.loads((legacy/"team_render.json").read_bytes())


def test_refuse_unknown_template_and_unverified_digest(tmp_path):
    path, run = recording(tmp_path)
    for change in (dict(template="v12"), dict(sha256="untrusted"), dict(overlay="unknown")):
        contract = dict(version=1, template="v11", sha256=replay.GUARDED_TEMPLATE[1],
                        overlay="fuel_skirt_retry_clearance_hopper_v1")
        contract.update(change)
        (run/"0012_result.json").write_text(json.dumps(dict(index=12, contact_contract=contract)))
        with pytest.raises(ValueError, match="contact contract"):
            replay.recorded_contract(path)


@pytest.mark.parametrize("version,overlay", [
    ("v12", "fuel_skirt_retry_clearance_foam_v1"),
    ("v13", "fuel_skirt_retry_clearance_foam_core_v1"),
    ("v14", "fuel_skirt_retry_clearance_foam_core_v2"),
    ("v15", "fuel_foam_roller_contact_v1"),
])
def test_original_hopper_replay_preserves_compression_contract(tmp_path, version, overlay):
    path, run = recording(tmp_path)
    contract = dict(version=1, template=version, sha256=replay.GUARDED_TEMPLATE[1], overlay=overlay)
    (run/"0012_result.json").write_text(json.dumps(dict(index=12, contact_contract=contract)))
    assert replay.recorded_contract(path) == contract


def test_resume_supervisor_v10_plan_without_changing_its_marker(tmp_path):
    path, run = recording(tmp_path)
    out = tmp_path/"field"
    result = run/"0012_result.json"
    result.write_text(json.dumps(dict(index=12)))
    replay.prepare(path, out, field_only=True)
    marker = out/"team_render.json"
    legacy = marker.read_bytes()
    contract = dict(version=1, template="v10", sha256=replay.GUARDED_TEMPLATE[1],
                    overlay=replay.CONTACT_OVERLAYS["v10"])
    result.write_text(json.dumps(dict(index=12, contact_contract=contract)))
    replay.prepare(path, out, field_only=True)
    pin = out/"team_render_contract.json"
    assert json.loads(pin.read_bytes()) == dict(json.loads(legacy), contact_contract=contract)
    assert marker.read_bytes() == legacy
    # An older supervisor can re-publish its identical plan during a retry.
    marker.write_bytes(legacy)
    (out/"frames"/"0000.jpg").touch()
    replay.prepare(path, out, field_only=True)
    assert marker.read_bytes() == legacy
    with pytest.raises(ValueError):
        replay.prepare(path, out, field_only=False)
    result.write_text(json.dumps(dict(index=12)))
    with pytest.raises(ValueError):
        replay.prepare(path, out, field_only=True)


def test_legacy_plan_needs_exact_archive_and_empty_output_to_migrate(tmp_path):
    path, run = recording(tmp_path)
    out = tmp_path/"field"
    result = run/"0012_result.json"
    result.write_text(json.dumps(dict(index=12)))
    replay.prepare(path, out, field_only=True)
    marker = out/"team_render.json"
    legacy = json.loads(marker.read_bytes())
    contract = dict(version=1, template="v10", sha256=replay.GUARDED_TEMPLATE[1],
                    overlay=replay.CONTACT_OVERLAYS["v10"])
    result.write_text(json.dumps(dict(index=12, contact_contract=contract)))
    for sentinel in ("frames/0000.jpg", "frames/new.tmp", "complete", "ready.json"):
        (out/sentinel).touch()
        with pytest.raises(ValueError):
            replay.prepare(path, out, field_only=True)
        (out/sentinel).unlink()
    for change in (dict(sha256="other"), dict(scores=[0, 1, 2]), dict(field_only=False),
                   dict(contact_contract=dict(contract, template="v11"))):
        marker.write_text(json.dumps(dict(legacy, **change)))
        with pytest.raises(ValueError):
            replay.prepare(path, out, field_only=True)
    assert not (out/"team_render_contract.json").exists()


def test_rejected_retries_cannot_inherit_another_recordings_hopper(tmp_path):
    path, run = recording(tmp_path)
    with pytest.raises(ValueError, match="provenance"):
        replay.recorded_contract(path.with_name("seed_12_rejected.npy"))
    (run/"0013_capture.json").write_text(json.dumps(dict(archive=str(path))))
    with pytest.raises(ValueError, match="provenance"):
        replay.recorded_contract(path)


def test_original_and_compact_net_keep_their_measured_slides():
    local = np.empty((0, 3), dtype=np.float32)
    legacy, _, curtain = replay.recorded_net(-.03, -.06, local, hopper_v11=False)
    assert not curtain
    np.testing.assert_allclose(legacy[:, [0, 2]], [[.1892, .667]]*2 + [[.47, .528]]*2, atol=1e-6)
    old, old_points, _ = replay.recorded_net(-.145, -.208, local, hopper_v11=False)
    folded, folded_points, curtain = replay.recorded_net(-.145, -.208, local, hopper_v11=True)
    assert not curtain
    np.testing.assert_allclose(folded, old, atol=1e-6)
    np.testing.assert_allclose(folded_points, old_points, atol=1e-6)


def test_v11_raises_front_and_uses_tighter_weave_at_full_extension():
    local = np.empty((0, 3), dtype=np.float32)
    knots, ropes, curtain = replay.recorded_net(0., 0., local, hopper_v11=True)
    assert curtain
    np.testing.assert_allclose(knots[2:, 0], .514, atol=1e-6)
    np.testing.assert_allclose(knots[:, 2], knots[0, 2], atol=1e-6)
    # Both crossing threads at the center have opposite weave offsets.
    center = np.linalg.norm(ropes[:, :2] - knots[:, :2].mean(axis=0), axis=1) < .005
    assert center.sum() == 2
    assert knots[0, 2] - ropes[center, 2].mean() == pytest.approx(.022, abs=1e-5)
    delayed, _, _ = replay.recorded_net(-.02, 0., local, hopper_v11=True)
    np.testing.assert_allclose(delayed[2:, 0], .494, atol=1e-6)


def test_usd_v11_curtain_follows_each_robot_after_cloning(tmp_path):
    Usd = pytest.importorskip("pxr.Usd")
    path, _ = recording(tmp_path)
    row = np.load(path, mmap_mode="r")[0].copy()
    row["horizontal_retract"][1] = -.145
    row["vertical_lower"][1] = -.208
    scene = replay.Scene(Usd.Stage.CreateInMemory(), field_only=True, hopper_v11=True)
    scene.place(row, 0, [10., 0., 15.])
    assert [arm.curtain.Get() for arm in scene.robots] == ["inherited", "invisible", "inherited"]
    np.testing.assert_allclose([arm.knots[2].Get()[0] for arm in scene.robots],
                               [.514, .355, .514], atol=1e-6)
