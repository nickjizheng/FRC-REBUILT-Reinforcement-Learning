import json
from types import SimpleNamespace as NS

import numpy as np
import pytest

from scripts.rl import export_physical_replay, physical_archive, step_trace
from scripts.rl.physical_rerun import Capture


def test_entire_measured_match_and_terminal_pose(tmp_path):
    folder = tmp_path/"run-audit"/"full_physics"
    folder.mkdir(parents=True)
    env = NS(slots=[None],fuel_per_env=504)
    a = step_trace.start_trace(tmp_path/"run",env,137300).frames
    rec = a[:,0]
    rec["phase"] = "collect"
    rec["tick"] = np.arange(1600)
    rec["state"][:,0] = .25
    rec["chassis_xyz"][:,0] = 2.
    rec["chassis_wxyz"][:,0] = 1.
    rec["fuel"][:,503,2] = np.arange(1600)/100
    rec["action"][-1] = np.nan
    a.flush()
    src = tmp_path/"match.json"
    rows = [[t, "collect", 2.,0.,0,0,0,*([0.]*7)] for t in range(1600)]
    src.write_text(json.dumps(dict(summary=dict(stage="match",seed=137300,ticks=1599),
                                   paths=[rows],motion=[[[0.]*5]*1600],
                                   episodes=[dict(slot=0,layout="official",verified=0)])))
    shot = physical_archive.load_match(src,a.filename)
    assert shot.rows[-1][0] == 1599 and shot.fuel[-1,503,2] == pytest.approx(15.99)
    shot.save(tmp_path)
    assert (tmp_path/"recorded.json").is_file()
    rerun=json.loads(src.read_text())
    rerun["summary"].update(control="route",reference="0131_train",original_goals=282)
    rerun["episodes"][0].update(shots=0,hub_count=1)
    src.write_text(json.dumps(rerun))
    with pytest.raises(ValueError,match="sensor count"):
        physical_archive.load_match(src,a.filename)
    rerun["episodes"][0]["hub_count"]=0
    src.write_text(json.dumps(rerun))
    assert physical_archive.load_match(src,a.filename).metadata["control"]=="route"
    rec["action"][904,0] = -.8
    a.flush()
    with pytest.raises(ValueError,match="command differs"):
        physical_archive.load_match(src,a.filename)
    rec["tick"][-1] = -1
    a.flush()
    with pytest.raises(ValueError,match="Incomplete"):
        physical_archive.load_match(src,a.filename)


def test_export_covers_160_seconds_with_no_gap_or_implicit_skip():
    rows = [[t, "shoot", 0.,0.,12,0,0] for t in range(1600)]
    overlay = export_physical_replay.titles(rows,"Test")
    assert "0:00:00.00,0:02:40.00" in overlay
    assert "0:02:39.90,0:02:40.00" in overlay
    assert overlay.count(" FUEL") == 1600


def test_spectator_uses_global_origin_and_saves_local_bodies(tmp_path):
    from PIL import Image
    stream = Capture.__new__(Capture)
    pixels = np.full((576,1152,4),240,dtype=np.uint8)
    pixels[:200] = 45
    calls = []
    stream.camera = NS(get_rgba=lambda:pixels,set_world_pose=lambda **kw:calls.append(kw))
    stream.env = NS(camera_names=list(range(4)),cameras={(0,i):stream.camera for i in range(4)},
                    sim=NS(render=lambda:None),env_origins=np.array([[0.,-12.,0.]]))
    stream.out = tmp_path
    (tmp_path/"frames").mkdir()
    stream.focus = None
    stream.rows = []
    stream.fuel, stream.pose = np.empty((1,504,3)),np.empty((1,7))
    points = np.arange(1512).reshape(504,3)
    slot = NS(controller=NS(chassis_pose=lambda:([1.,2.,3.],[1.,0.,0.,0.])),
              fuel=NS(get_world_poses=lambda:(points,None)))
    stream.save(0,slot,[0,"exit",1.,2.,8,0,0])
    np.testing.assert_allclose(calls[0]["position"],[6.15,-11.55,5.9])
    np.testing.assert_array_equal(stream.fuel[0],points)
    with Image.open(tmp_path/"frames"/"0000.jpg") as frame:
        assert frame.size == (1152,738)
