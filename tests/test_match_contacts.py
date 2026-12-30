"""Loaded hopper collision and off-field regression tests."""
import json
from types import SimpleNamespace

import pytest

from scripts.rl import train_spatial
from frc_rebuilt.rl import vec_env


def test_folding_begins_before_both_trench_approaches():
    from frc_rebuilt.rl.match_contacts import folding_required
    for a in (1, -1):
        for b in (1, -1):
            assert folding_required(3.25*a, 5.82*b, 0, -1.7*b)
            assert folding_required(3.25*a, 1.75*b, 0, 1.6*b)
            assert folding_required(1.65*a, 3.82*b, 1.1*a, 0)
            assert folding_required(2.43*a, 4.624*b, 0, 0)
            assert not folding_required(3.25*a, 5.82*b, 0, 1.7*b)
            assert not folding_required(1.55*a, 4.8*b, 0, -2*b)
            assert not folding_required(3.25*a, 2.40*b, 0, -2*b)


def test_swept_interlock_does_not_route_or_cut_a_diagonal():
    from frc_rebuilt.rl.match_contacts import folding_required
    # Reaches the side long after moving away from the roof.
    assert not folding_required(1.0, 4.2, 1.3, 2.0)
    assert folding_required(1.8, 5.08, 1., -.8)
    assert not folding_required(2.45, .2, 0., 0.)


def test_v7_is_per_run_and_validated(tmp_path, contact_assets):
    from frc_rebuilt.rl.match_contacts import configure
    cfg = train_spatial.environment_config('sustained_collect', 11, 2)
    base = cfg.template_usd
    assert configure(tmp_path, cfg) is None and not cfg.match_contacts
    cfg.template_usd = str(contact_assets / "base.usd")
    p = tmp_path/'match_repairs.json'
    p.write_text(json.dumps(dict(version=1, template='v7')))
    contract = configure(tmp_path, cfg)
    assert cfg.match_contacts and 'v7.usd' in cfg.template_usd
    assert contract['template'] == 'v7' and len(contract['sha256']) == 64
    assert str(train_spatial.TEMPLATE) == base
    (contact_assets / "env_template_contact_v7.usd").write_bytes(b"modified")
    with pytest.raises(ValueError, match="digest mismatch"):
        configure(tmp_path, cfg)
    p.write_text(json.dumps(dict(version=1, template='unknown')))
    with pytest.raises(ValueError):
        configure(tmp_path, cfg)


def test_guarded_scene_is_distinct_from_the_legacy_training_template(tmp_path, contact_assets):
    from frc_rebuilt.rl.match_contacts import configure
    cfg = train_spatial.environment_config('sustained_collect', 11, 2)
    cfg.template_usd = str(contact_assets / "base.usd")
    p = tmp_path/'match_repairs.json'
    p.write_text(json.dumps(dict(version=1, template='v8')))
    contract = configure(tmp_path, cfg)
    assert cfg.match_contacts and 'v8.usd' in cfg.template_usd
    assert contract["template"] == "v8"
    p.write_text(json.dumps(dict(version=1, template='v7')))
    assert contract["sha256"] != configure(tmp_path, cfg)["sha256"]


def test_fuel_skirt_uses_verified_v8_asset_and_has_its_own_contact_version(tmp_path, contact_assets):
    from frc_rebuilt.rl.match_contacts import configure, GUARDED_TEMPLATE
    cfg = train_spatial.environment_config('sustained_collect', 11, 2)
    cfg.template_usd = str(contact_assets / "base.usd")
    p = tmp_path/'match_repairs.json'
    p.write_text(json.dumps(dict(version=1, template='v9')))
    assert configure(tmp_path, cfg) == dict(version=1, template='v9',
        overlay='fuel_skirt_retry_v1', sha256=GUARDED_TEMPLATE[1])
    assert cfg.match_contacts and cfg.fuel_skirt and cfg.template_usd.endswith(GUARDED_TEMPLATE[0])
    assert not cfg.pickup_clearance
    p.write_text(json.dumps(dict(version=1, template='v10')))
    assert configure(tmp_path, cfg)["overlay"] == "fuel_skirt_retry_clearance_v1"
    assert cfg.pickup_clearance and cfg.fuel_skirt
    p.write_text(json.dumps(dict(version=1, template='v8')))
    assert "overlay" not in configure(tmp_path, cfg)
    assert not cfg.fuel_skirt and not cfg.pickup_clearance


def test_lowered_skirt_preserves_footprint_and_rejects_bad_asset():
    import numpy as np
    from frc_rebuilt.rl.match_contacts import skirt_points
    from frc_rebuilt.competition_robot import underbody_rails, _box_triangles
    for half, center in underbody_rails():
        p = _box_triangles(half, center).reshape(-1, 3)
        adjusted = skirt_points(p)
        np.testing.assert_allclose(adjusted[:, :2], p[:, :2])
        assert adjusted[:, 2].max() == pytest.approx(.065)
        assert adjusted[:, 2].min() == pytest.approx(.004)
        with pytest.raises(ValueError):
            skirt_points(adjusted)


def test_reject_launch_but_keep_normal_bump_motion():
    from frc_rebuilt.rl.match_contacts import check_chassis_height
    for height in (0., .15, .235):
        check_chassis_height(height, 0, 144.)
    for height in (.629, .946, float("nan")):
        with pytest.raises(RuntimeError, match="Abnormal chassis height"):
            check_chassis_height(height, 0, 144.)


def test_mechanism_log_keeps_contact_edges_and_retry_transitions_separate():
    import numpy as np
    from frc_rebuilt.rl.match_contacts import record_mechanisms
    c = SimpleNamespace(_previous_local=np.array([[0.,0.,.41],[-.456,0.,.010]]),
                        intake_retry_phase="idle", intake_transit={}, magazine=[0])
    log = []
    record_mechanisms(log, c, 25)
    record_mechanisms(log, c, 26)
    c._previous_local[1, 0] = -1.
    c.intake_retry_phase = "relief"
    c.intake_transit = {2: True}
    record_mechanisms(log, c, 27)
    c.intake_retry_phase = "retry"
    record_mechanisms(log, c, 28)
    c.intake_retry_phase = "idle"
    record_mechanisms(log, c, 29)
    record_mechanisms(log, c, 30)
    assert [e["pan_ids"] for e in log] == [[1], [], [], []]
    assert [e["t"] for e in log] == [25, 27, 28, 29]
    assert [e["retry"] for e in log] == ["idle", "relief", "retry", "idle"]
    assert log[1]["queued"] == 1 and log[1]["load"] == 1


def test_tray_is_below_every_cad_contact_and_clear_of_router_pen():
    from frc_rebuilt.rl.match_contacts import tray_boxes
    from frc_rebuilt.rl.hygiene import pen_slot
    boxes = list(tray_boxes(24.))
    assert len(boxes) == 5
    for name, center, half in boxes:
        assert center[2]+half[2] < -.006
        assert center[2]-half[2] > pen_slot(0)[2]+.15
        assert all(abs(center[k])+half[k]<12 for k in (0,1))
    with pytest.raises(ValueError):
        list(tray_boxes(18.))


def test_off_carpet_logging_distinguishes_pen_and_floor_breach(capsys):
    import numpy as np
    from frc_rebuilt.rl.match_contacts import check_bounds
    slot = SimpleNamespace(index=1,clock_s=8., router=SimpleNamespace(pending={1: ()}))
    xyz = np.array([[4.7,0.,-.22],[9.,.1,-2.],[2.,0.,.075]])
    check_bounds(slot, xyz)
    check_bounds(slot, xyz)
    out = capsys.readouterr().out
    assert out.count('FUEL_OUT_OF_PLAY') == 1 and '4.7' in out
    slot.out_of_play.clear()
    slot.router.pending.clear()
    check_bounds(slot, np.array([[9.,0.,-2.]]), {0})
    with pytest.raises(RuntimeError, match='breach'):
        check_bounds(slot,np.array([[1.,0.,-.22]]))
    with pytest.raises(RuntimeError, match='breach'):
        check_bounds(slot,np.array([[4.7,0.,-2.2]]))


@pytest.mark.parametrize("first_sample_deep", [False, True])
def test_high_pass_beyond_tray_stays_out_of_play(first_sample_deep, capsys):
    import numpy as np
    from frc_rebuilt.rl.match_contacts import check_bounds
    slot = SimpleNamespace(index=0, clock_s=105.333, router=SimpleNamespace(pending={}))
    xyz = np.zeros((127, 3), np.float32)
    if not first_sample_deep:
        xyz[126] = [5.3621, -18.7156, -.4779]
        check_bounds(slot, xyz)
    slot.clock_s = 105.36666666666325
    xyz[126] = [5.3991404, -18.906052, -.8886284]
    original = xyz.copy()
    check_bounds(slot, xyz)
    np.testing.assert_array_equal(xyz, original)
    xyz[126] = [5.45, -19.1, -1.31]
    check_bounds(slot, xyz)
    assert slot.out_of_play == {126}
    assert capsys.readouterr().out.count("FUEL_OUT_OF_PLAY") == 1
    xyz[42] = [0., 0., -.2]
    with pytest.raises(RuntimeError, match="floor breach.*id=42"):
        check_bounds(slot, xyz)


def test_fuel_inside_tray_still_cannot_tunnel_through_it():
    import numpy as np
    from frc_rebuilt.rl.match_contacts import check_bounds
    slot = SimpleNamespace(index=0, clock_s=1., router=SimpleNamespace(pending={}))
    check_bounds(slot, np.array([[4.7, 0., -.2]]))
    with pytest.raises(RuntimeError, match="floor breach"):
        check_bounds(slot, np.array([[4.7, 0., -.9]]))
    with pytest.raises(RuntimeError, match="floor breach"):
        check_bounds(slot, np.array([[float("inf"), 0., -.9]]))


def test_startup_checks_callback_rgb_and_current_depth_together():
    import numpy as np
    from frc_rebuilt.rl.camera import CameraFrameError, check_startup_frames
    frame = dict(rgb=np.full((12,20,3), 99, np.uint8), rendering_time=.6,
                 distance_to_image_plane=np.ones((12,20), np.float32))
    sensor = SimpleNamespace(get_current_frame=lambda: frame)
    rig = {(0, "right"):sensor}
    check_startup_frames(rig, ("right",), (20,12), 1, .6, 1/60)
    with pytest.raises(CameraFrameError):
        check_startup_frames(rig, ("right",), (20,12), 1, .7, 1/60)
    frame["rgb"][:] = 0
    with pytest.raises(CameraFrameError):
        check_startup_frames(rig, ("right",), (20,12), 1, .6, 1/60)
    frame["rgb"][:] = 99
    frame["distance_to_image_plane"][::4,::4] = np.inf
    with pytest.raises(CameraFrameError):
        check_startup_frames(rig, ("right",), (20,12), 1, .6, 1/60)
