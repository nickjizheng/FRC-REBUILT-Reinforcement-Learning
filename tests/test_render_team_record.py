"""Archive geometry and editorial checks. No Isaac app or training process."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from scripts.rl import render_team_record as replay, step_trace
from frc_rebuilt.competition_robot import CAMERA_SURROUND_NAMES, camera_orientation_wxyz
from frc_rebuilt.robot_model import quat_wxyz_to_matrix


def archive(tmp_path):
    env = SimpleNamespace(slots=range(3), fuel_per_env=504)
    rows = step_trace._start_physics(tmp_path, None, env, 9920)
    rows["tick"] = np.arange(1600)[:, None]
    rows["phase"] = "exit"
    rows["chassis_xyz"] = [[3.36,-3.885,.01], [-3.36,-3.885,.01], [0,-5.7,.01]]
    rows["chassis_wxyz"] = [1.,0.,0.,0.]
    rows["fuel"][:,:,:,2] = .075
    rows[-1]["action"] = np.nan
    rows.flush()
    return rows


def test_fail_closed_on_missing_ticks_independent_fields_and_invalid_poses(tmp_path):
    rows = archive(tmp_path)
    replay.validate(rows)
    rows["tick"][888, 2] = -1
    with pytest.raises(ValueError, match="tick"):
        replay.validate(rows)
    rows["tick"][888, 2] = 888
    rows["fuel"][8, 2, 99, 0] = .35
    with pytest.raises(ValueError, match="shared"):
        replay.validate(rows)
    rows["fuel"][8, 2, 99, 0] = 0
    rows["intake_rad"][0, 1] = np.nan
    with pytest.raises(ValueError, match="intake_rad"):
        replay.validate(rows)
    with pytest.raises(ValueError):
        replay.validate(rows[:, :2])


def test_selection_anticipates_volley_and_ignores_brief_distractions(tmp_path):
    rows = archive(tmp_path)
    rows["phase"][:,0] = "collect"
    rows["load"][:,0] = np.minimum(60, np.arange(1600))
    rows["phase"][95:179,1] = "shoot"
    rows["shots"][:,1] = np.clip(np.arange(1600)-114,0,42)
    rows["load"][:,2] = np.clip(np.arange(1600)-129,0,2)
    rows["phase"][255:339,2] = "collect"
    rows["load"][:,2] += np.clip(np.arange(1600)-272,0,55)
    choices = replay.choose_focus(rows)
    assert choices[15] == 0 and choices[110] == 1 and choices[135] == 1
    assert choices[289] == 2
    cuts = np.flatnonzero(np.diff(choices)) + 1
    assert np.diff(np.r_[0, cuts, len(rows)]).min() >= replay.HOLD_TICKS
    np.testing.assert_array_equal(choices, replay.choose_focus(rows))


def test_framing_of_fast_crossings_and_world_projection():
    t = np.arange(1600)[:,None] / 10
    xyz = np.zeros((1600,3,3))
    xyz[:,:,0] = 3.45*np.sin(t*[.4,.8,.7])
    xyz[:,:,1] = 6.1*np.cos(t*[.8,.2,.6])-1.0
    xyz[:,:,2] = .17
    eyes, pixels = replay.spectator(xyz)
    rotation = quat_wxyz_to_matrix(camera_orientation_wxyz(-replay.BACK))
    points = replay.bounds(xyz)
    camera = (points-eyes[:,None,:]) @ rotation
    assert np.all(camera[...,2] < 0)
    offset = (camera[...,:2]/-camera[...,2:])*1152/replay.WIDTH_RATIO
    assert np.all(np.abs(offset) <= [556,270])
    centres = (xyz+[0.,0.,.35]-eyes[:,None,:])@rotation
    xy = centres[...,:2]/-centres[...,2:] * [1,-1]*1152/replay.WIDTH_RATIO
    np.testing.assert_allclose(xy+[576,288], pixels, atol=.51)
    assert np.max(np.linalg.norm(np.diff(eyes,n=2,axis=0),axis=1)) < .12


def test_publication_and_safe_resume(tmp_path):
    rows = archive(tmp_path)
    out = tmp_path / "render"
    path = Path(rows.filename)
    replay.prepare(path, out)
    assert json.loads((out/"focus.json").read_text()) == [0]*1600
    assert np.shape(json.loads((out/"screen.json").read_text())) == (1600,3,2)
    (out/"frames"/"0000.jpg").touch()
    replay.prepare(path, out)
    rows["load"][52,1] = 5
    rows.flush()
    with pytest.raises(ValueError):
        replay.prepare(path, out)


def test_field_only_resume_and_sidecars(tmp_path):
    path = Path(archive(tmp_path).filename)
    full, field = tmp_path/"full", tmp_path/"field"
    replay.prepare(path, full)
    old = json.loads((full/"team_render.json").read_bytes())
    assert "field_only" not in old and old["cameras"] == list(CAMERA_SURROUND_NAMES)
    replay.prepare(path, field, field_only=True)
    marker = json.loads((field/"team_render.json").read_bytes())
    assert marker["field_only"] and marker["cameras"] == []
    for name in ("screen.json","focus.json"):
        assert (field/name).read_bytes() == (full/name).read_bytes()
    for out, mode in ((full,False),(field,True)):
        (out/"frames"/"0000.jpg").touch()
        replay.prepare(path, out, field_only=mode)
        with pytest.raises(ValueError,match="render mode"):
            replay.prepare(path, out, field_only=not mode)


def test_field_only_no_proxy_cameras(tmp_path):
    Usd = pytest.importorskip("pxr.Usd")
    data = archive(tmp_path)
    scene = replay.Scene(Usd.Stage.CreateInMemory(), field_only=True)
    assert not scene.feeds and not scene.lenses and not scene.mounts
    assert scene.stage.GetPrimAtPath(scene.spectator_path)
    assert not scene.stage.GetPrimAtPath("/World/Focus_intake")
    eyes,_ = replay.spectator(data["chassis_xyz"])
    data["fuel"][1,:,2,:] = [1,2,3]
    scene.place(data[0], 0, eyes[0])
    scene.place(data[1], 1, eyes[1])
    np.testing.assert_allclose(scene.positions[2].Get(),[1,2,3])


def test_field_only_single_rgb_read_per_frame_even_across_focus_cut(tmp_path,monkeypatch):
    from PIL import Image
    app, rep, usd, scene = Mock(), Mock(), Mock(), Mock()
    scene.spectator_path = "/World/Spectator"
    scene.feeds = []
    factory = Mock(return_value=scene)
    monkeypatch.setattr(replay, "Scene", factory)
    monkeypatch.setattr(replay, "guard", lambda threshold: None)
    monkeypatch.setattr(replay, "TICKS", 2)
    replicator = SimpleNamespace(core=rep)
    omni = SimpleNamespace(usd=usd,replicator=replicator)
    for name, module in (("omni",omni),("omni.usd",usd),("omni.replicator",replicator),
                         ("omni.replicator.core",rep)):
        monkeypatch.setitem(sys.modules,name,module)
    sensor = rep.AnnotatorRegistry.get_annotator.return_value
    sensor.get_data.return_value = np.full((576,1152,4),170,np.uint8)
    (tmp_path/"frames").mkdir()
    replay.render(app,tmp_path,[0,1],[0,1],[1,2],field_only=True)
    assert factory.call_args.kwargs["field_only"]
    rep.create.render_product.assert_called_once_with(scene.spectator_path,(1152,576))
    rep.AnnotatorRegistry.get_annotator.assert_called_once_with("rgb")
    assert sensor.get_data.call_count == 3  # Warm-up plus two measured frames.
    for t in range(2):
        with Image.open(tmp_path/"frames"/f"{t:04d}.jpg") as frame:
            assert frame.size == (1152,576)
    assert json.loads((tmp_path/"complete").read_text()) == 2


def test_usd_mounts_follow_all_three_robots_and_one_shared_fuel_set(tmp_path):
    Usd = pytest.importorskip("pxr.Usd")
    from pxr import Gf, UsdGeom
    data = archive(tmp_path)
    data["chassis_wxyz"][0,2] = np.array([1,0,0,1])/np.sqrt(2)
    data["horizontal_retract"][0,1] = -.145
    data["fuel"][0,:,3,:] = [1.5,2.75,.48]
    scene = replay.Scene(Usd.Stage.CreateInMemory())
    eyes, screen = replay.spectator(data["chassis_xyz"])
    for i in range(3):
        scene.place(data[0], i, eyes[0])
        transforms = UsdGeom.XformCache()
        for name, path in zip(CAMERA_SURROUND_NAMES, scene.feeds, strict=True):
            mounted = scene.stage.GetPrimAtPath(replay.mounted_path(i, name))
            proxy = scene.stage.GetPrimAtPath(path)
            np.testing.assert_allclose(np.array(transforms.GetLocalToWorldTransform(mounted)),
                                       np.array(transforms.GetLocalToWorldTransform(proxy)), atol=1.e-6)
            assert proxy.GetAttribute("focalLength").Get() == mounted.GetAttribute("focalLength").Get()
    camera = UsdGeom.Camera.Get(scene.stage,scene.spectator_path).GetCamera(Usd.TimeCode.Default())
    matrix = camera.frustum.ComputeViewMatrix()*camera.frustum.ComputeProjectionMatrix()
    for robot, pos in enumerate(data[0]["chassis_xyz"]):
        x,y,_ = matrix.Transform(Gf.Vec3d(*map(float,pos+[0.,0.,.35])))
        np.testing.assert_allclose([(x+1)*576, (1-y)*288], screen[0,robot], atol=.51)
    assert len([p for p in scene.stage.Traverse() if p.GetName().startswith("Fuel_")]) == 504
    np.testing.assert_allclose(scene.positions[3].Get(),[1.5,2.75,.48])
    assert len({replay.mounted_path(i, n) for i in range(3)
                for n in CAMERA_SURROUND_NAMES}) == 12


def test_all_four_views_on_bottom_and_missing_camera_checks():
    top = np.full((576,1152,4),250,np.uint8)
    views = [np.full((162,288,4),value,np.uint8) for value in (10,20,30,40)]
    result = replay.combine([top, *views])
    assert result.shape == (738,1152,3)
    np.testing.assert_array_equal(result[575,::288,1],[250]*4)
    np.testing.assert_array_equal(result[576,::288,1],[10,20,30,40])
    assert replay.combine([top,*views[:-1]]) is None
    views[0][:,:,:3] = 0
    assert replay.combine([top,*views]) is None
    np.testing.assert_array_equal(replay.combine([top],field_only=True),top[:,:,:3])
    assert replay.combine([top]) is None
    assert replay.combine([top,*views],field_only=True) is None
    assert replay.combine([None],field_only=True) is None
    assert replay.combine([top[:-1]],field_only=True) is None
    assert replay.combine([np.zeros_like(top)],field_only=True) is None
