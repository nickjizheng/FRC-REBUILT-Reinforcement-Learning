"""Exercise the four-view overnight sensor check through the real retry path."""
from types import SimpleNamespace

import numpy as np
import pytest

from frc_rebuilt.competition_robot import CAMERA_SURROUND_NAMES
from frc_rebuilt.rl.camera import CameraFrameError
from frc_rebuilt.rl.vec_env import VecCompetitionEnv


def rig():
    env = object.__new__(VecCompetitionEnv)
    env.camera_names, env.camera_resolution = CAMERA_SURROUND_NAMES, (32, 20)
    env.cameras, env.slots = {}, []
    for i in range(2):
        controller = SimpleNamespace(
            _np=np.asarray, _mechanism_indices={"horizontal_retract": 0, "shooter_lower": 1},
            articulation=SimpleNamespace(get_joint_positions=lambda: np.zeros(2)))
        env.slots.append(SimpleNamespace(index=i, controller=controller))
        for name in CAMERA_SURROUND_NAMES:
            frame = dict(rendering_time=1., rgb=np.full((20, 32, 3), 123, np.uint8),
                         distance_to_image_plane=np.ones((20, 32), np.float32))
            env.cameras[i, name] = SimpleNamespace(get_current_frame=lambda f=frame: f)
    env.sim = SimpleNamespace(current_time=1., get_rendering_dt=lambda: 1/60,
                              render=lambda: pytest.fail("Unexpected render"))
    return env


def test_parallel_team_fusion_keeps_sensor_reads_on_sim_thread(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import get_ident
    from frc_rebuilt.rl.camera import EmptyDepthFrameError
    from frc_rebuilt.rl.surround import read_surround_batch
    env = rig()
    monkeypatch.setenv("FRC_REQUIRE_VIEW_DEPTH", "1")
    rng = np.random.default_rng(41)
    owner = get_ident()
    expected = np.empty((2,4,20,32,3),dtype=np.uint8)

    def read(value):
        assert get_ident()==owner
        return value

    for i,slot in enumerate(env.slots):
        slot.controller.articulation.get_joint_positions=lambda:read(np.zeros(2))
        for j,name in enumerate(CAMERA_SURROUND_NAMES):
            camera = env.cameras[i,name]
            sample = camera.get_current_frame()
            rgba = rng.integers(0,256,(20,32,4),dtype=np.uint8)
            sample["rgb"] = rgba if j%2 else rgba[:,:,:3]
            expected[i,j] = rgba[:,:,:3]
            sample["distance_to_image_plane"] = rng.uniform(.25,3.,(20,32)).astype("f")
            camera.get_current_frame=lambda sample=sample:read(sample)
    rgb,reference = env._read_surround(2)
    np.testing.assert_array_equal(rgb,expected)
    with ThreadPoolExecutor(max_workers=2) as pool:
        env.fusion_pool=pool
        rgb,parallel = env._read_surround(2)
        np.testing.assert_array_equal(parallel,reference)
        env.cameras[1,"right"].get_current_frame()["distance_to_image_plane"][:]=np.inf
        with pytest.raises(EmptyDepthFrameError) as exc:
            read_surround_batch(rgb,env.cameras,env.slots,executor=pool)
        assert exc.value.camera_key==(1,"right")


def test_shared_velocity_read_is_local_to_one_scan():
    env = rig()
    env.cfg = SimpleNamespace(num_envs=2,max_robot_linear_speed=10,max_robot_angular_speed=10,
                              max_position_abs=100,max_fuel_speed=120)
    reads=[]
    def velocities():
        reads.append(1)
        return np.full((504,3),0. if len(reads)==1 else np.nan)
    fuel=SimpleNamespace(get_linear_velocities=velocities)
    for s in env.slots:
        s.fuel=fuel
        s.controller.chassis_pose=lambda: (np.zeros(3),None)
        s.controller.chassis_velocity=lambda: (np.zeros(3),0.)
    assert not env._detect_unhealthy().any() and len(reads)==1
    assert env._detect_unhealthy().all() and len(reads)==2


@pytest.mark.parametrize("name", CAMERA_SURROUND_NAMES)
def test_disabled_by_default_and_unchanged_for_healthy_views(monkeypatch, name):
    env = rig()
    monkeypatch.delenv("FRC_REQUIRE_VIEW_DEPTH", raising=False)
    _, normal = env._read_surround(2)
    monkeypatch.setenv("FRC_REQUIRE_VIEW_DEPTH", "1")
    _, checked = env._read_surround(2)
    np.testing.assert_equal(checked, normal)
    monkeypatch.delenv("FRC_REQUIRE_VIEW_DEPTH")
    env.cameras[1, name].get_current_frame()["distance_to_image_plane"].fill(np.inf)
    assert env._read_surround(2)[1][1, 4].any()


@pytest.mark.parametrize("name", CAMERA_SURROUND_NAMES)
@pytest.mark.parametrize("bad", [0., np.nan, np.inf, -1., 15.])
def test_isolated_persistent_dropout_fails_after_two_retries(monkeypatch, name, bad, capsys):
    monkeypatch.setenv("FRC_REQUIRE_VIEW_DEPTH", "1")
    env = rig()
    depth = env.cameras[1, name].get_current_frame()["distance_to_image_plane"]
    # Every sample on the 4-pixel fusion grid is invalid. Other pixels and
    # the other seven views are all valid.
    depth[::4, ::4] = bad
    renders = []
    env.sim.render = lambda: renders.append(env.sim.current_time)
    with pytest.raises(CameraFrameError, match=f"1:{name}"):
        env._read_surround(2)
    assert renders == [1., 1.]
    assert capsys.readouterr().out.count("SURROUND_RETRY") == 2


def test_single_bad_camera_recovers_at_same_tick(monkeypatch):
    monkeypatch.setenv("FRC_REQUIRE_VIEW_DEPTH", "1")
    env = rig()
    frame = env.cameras[0, "right"].get_current_frame()
    frame["distance_to_image_plane"].fill(0.)
    def refresh():
        frame["distance_to_image_plane"].fill(1.)
        frame["rgb"].fill(205)
    env.sim.render = refresh
    rgb, fused = env._read_surround(2)
    assert env.sim.current_time == 1.
    assert (rgb[0, CAMERA_SURROUND_NAMES.index("right")] == 205).all()
    assert fused[:, 4].any(axis=(1, 2)).all()


def test_depth_failure_distinguishes_invalid_frame_from_empty_sample_grid(monkeypatch):
    monkeypatch.setenv("FRC_REQUIRE_VIEW_DEPTH", "1")
    env = rig()
    env.sim.render = lambda: None
    depth = env.cameras[1, "shooter"].get_current_frame()["distance_to_image_plane"]
    depth[::4, ::4] = np.inf
    with pytest.raises(CameraFrameError, match=r"1:shooter.*finite=600/640.*in_range=600"):
        env._read_surround(2)
    depth.fill(15.)
    with pytest.raises(CameraFrameError, match=r"1:shooter.*finite=640/640.*in_range=0"):
        env._read_surround(2)


@pytest.mark.parametrize("restores", [True, False])
def test_missing_full_depth_refreshes_only_one_callback_at_same_tick(monkeypatch, restores):
    monkeypatch.setenv("FRC_REQUIRE_VIEW_DEPTH", "1")
    env = rig()
    calls, renders = [], []
    camera = env.cameras[1, "right"]
    frame = camera.get_current_frame()
    key = "distance_to_image_plane"
    frame[key].fill(np.inf)

    for name, sensor in env.cameras.items():
        sensor.pause = lambda k=name: calls.append(("pause", k))
        sensor.resume = lambda k=name: calls.append(("resume", k))
        # In Isaac 5.1, removing an annotator mid-rollout can delete the
        # Articulation physics view before the next encoder read.
        sensor.remove_distance_to_image_plane_from_frame = lambda: pytest.fail("Unsafe detach")
        sensor.add_distance_to_image_plane_to_frame = lambda: pytest.fail("Unsafe attach")

    def render():
        renders.append(env.sim.current_time)
        # A queued empty frame may arrive before the new callback sees valid data.
        if restores and len(renders) == 4:
            frame[key] = np.ones((20, 32), np.float32)
            frame["rgb"].fill(211)

    env.sim.render = render
    if restores:
        rgb, features = env._read_surround(2)
        assert (rgb[1, CAMERA_SURROUND_NAMES.index("right")] == 211).all()
        assert features[:, 4].any(axis=(1, 2)).all()
    else:
        with pytest.raises(CameraFrameError, match="1:right"):
            env._read_surround(2)
    assert calls == [("pause", (1, "right")), ("resume", (1, "right"))]
    assert renders == [1.] * 4


def test_depth_refresh_rejects_clock_change(monkeypatch):
    monkeypatch.setenv("FRC_REQUIRE_VIEW_DEPTH", "1")
    env = rig()
    camera = env.cameras[0, "shooter"]
    camera.get_current_frame()["distance_to_image_plane"].fill(np.nan)
    camera.pause = lambda: None
    camera.resume = lambda: setattr(env.sim, "current_time", 2.)
    env.sim.render = lambda: None
    with pytest.raises(CameraFrameError, match="advanced physics"):
        env._read_surround(2)


def test_depth_refresh_rechecks_the_other_views(monkeypatch):
    monkeypatch.setenv("FRC_REQUIRE_VIEW_DEPTH", "1")
    env = rig()
    camera = env.cameras[1, "shooter"]
    broken = camera.get_current_frame()["distance_to_image_plane"]
    broken.fill(np.inf)
    camera.pause = lambda: None

    def resume():
        broken.fill(1.)
        env.cameras[0, "intake"].get_current_frame()["rendering_time"] = .5

    camera.resume = resume
    env.sim.render = lambda: None
    with pytest.raises(CameraFrameError, match="Stale cameras"):
        env._read_surround(2)


def test_no_callback_support_fails_closed_without_detaching(monkeypatch):
    monkeypatch.setenv("FRC_REQUIRE_VIEW_DEPTH", "1")
    env = rig()
    camera = env.cameras[1, "shooter"]
    camera.get_current_frame()["distance_to_image_plane"].fill(np.inf)
    camera.remove_distance_to_image_plane_from_frame = lambda: pytest.fail("Unsafe detach")
    camera.add_distance_to_image_plane_to_frame = lambda: pytest.fail("Unsafe attach")
    env.sim.render = lambda: None
    with pytest.raises(CameraFrameError, match="1:shooter"):
        env._read_surround(2)


@pytest.mark.parametrize("pitch,all_up", [(0., False), (45., True)])
def test_empty_depth_diagnostics_distinguish_raised_lens(monkeypatch, capsys, pitch, all_up):
    import json

    monkeypatch.setenv("FRC_REQUIRE_VIEW_DEPTH", "1")
    env = rig()
    half = np.deg2rad(pitch / 2)
    env.slots[1].controller.chassis_pose = lambda: (
        np.array([1., 2., .3]), np.array([np.cos(half), 0., np.sin(half), 0.]))
    camera = env.cameras[1, "shooter"]
    frame = camera.get_current_frame()
    frame["distance_to_image_plane"].fill(np.inf)
    frame["rendering_frame"] = 99
    camera.pause = camera.resume = env.sim.render = lambda: None
    with pytest.raises(CameraFrameError, match="1:shooter"):
        env._read_surround(2)
    reports = [json.loads(line.split(" ", 1)[1]) for line in capsys.readouterr().out.splitlines()
               if line.startswith("SURROUND_DEPTH_CONTEXT ")]
    assert [r["attempt"] for r in reports] == [0, 4]
    for r in reports:
        assert r["slot"] == 1 and r["camera"] == "shooter" and r["frame"] == 99
        assert r["positive_inf"] == 640 and r["nan"] == 0
        assert r["finite_by_camera"]["intake"] == 640
        assert r["rgb_mean"] == 123. and r["rgb_std"] == 0.
        assert (r["lowest_ray_z"] > 0) == all_up
        assert r["chassis_up_z"] == pytest.approx(np.cos(2*half),abs=.001)
    assert env.sim.current_time == 1.


def test_depth_diagnostics_cannot_mask_original_error(monkeypatch, capsys):
    monkeypatch.setenv("FRC_REQUIRE_VIEW_DEPTH", "1")
    env = rig()
    def gone():
        raise RuntimeError("missing articulation")
    env.slots[0].controller.chassis_pose = gone
    env.sim.render = lambda: None
    env.cameras[0, "right"].get_current_frame()["distance_to_image_plane"].fill(np.nan)
    with pytest.raises(CameraFrameError, match="0:right"):
        env._read_surround(2)
    assert "SURROUND_DEPTH_CONTEXT" in capsys.readouterr().out


def test_empty_depth_diagnostic_direct_read_is_never_used_for_fusion(monkeypatch, capsys):
    import json
    monkeypatch.setenv("FRC_REQUIRE_VIEW_DEPTH", "1")
    env = rig()
    env.sim.render = lambda: None
    pose = (np.zeros(3), np.array([1., 0., 0., 0.]))
    env.slots[0].controller.chassis_pose = lambda: pose
    camera = env.cameras[0, "shooter"]
    frame = camera.get_current_frame()
    frame["rendering_frame"] = dict(referenceTimeNumerator=15, referenceTimeDenominator=60)
    frame["distance_to_image_plane"].fill(np.inf)
    camera.get_depth = lambda *, device: np.ones((20, 32)) if device == "cpu" else None
    camera.get_world_pose = lambda *, camera_axes: pose if camera_axes == "usd" else None
    with pytest.raises(CameraFrameError, match="0:shooter"):
        env._read_surround(2)
    data = json.loads(capsys.readouterr().out.splitlines()[0].split(" ",1)[1])
    assert data["frame"] == [15, 60]
    assert data["pose_source"] == "sensor" and data["lowest_ray_z"] == -1.
    assert data["annotator_finite"] == 640 and data["finite_by_camera"]["shooter"] == 0
    assert np.isposinf(frame["distance_to_image_plane"]).all()


def test_official_outward_camera_at_side_rail(monkeypatch,capsys):
    """Main 58 tilted at the outside ramp, with no static triangle in frame."""
    from frc_rebuilt.official_field import CACHE
    from frc_rebuilt.rl.match_contacts import GUARDED_TEMPLATE
    from frc_rebuilt.rl.camera import EmptyDepthFrameError
    if not CACHE.is_file():
        pytest.skip("Requires FE-2026 welded field")
    monkeypatch.setenv("FRC_REQUIRE_VIEW_DEPTH","1")
    monkeypatch.setenv("FRC_FIELD","official")
    env=rig()
    env.camera_resolution=(640,360)
    env.shared_field=True
    env.team_template_sha256=GUARDED_TEMPLATE[1]
    offset=np.array([3.,5.,0.])
    for slot in env.slots:
        slot.origin=offset
    for sensor in env.cameras.values():
        sensor.get_current_frame().update(rgb=np.full((360,640,3),223,np.uint8),
                                          distance_to_image_plane=np.ones((360,640),np.float32))
    camera=env.cameras[1,"shooter"]
    frame=camera.get_current_frame()
    frame["distance_to_image_plane"].fill(np.inf)
    frame["rgb"][0,0]=203
    renders=[]
    camera.pause=camera.resume=lambda: None
    env.sim.render=lambda: renders.append(env.sim.current_time)
    env.slots[1].controller.chassis_pose=lambda: (
        np.array([-3.247605,2.783201,.180187]),np.array([.95193857,.11292543,.22118258,.1792745]))
    pose=(offset+np.array([-3.5453336,2.8200202,.9472246]),
          np.array([.117227142,.540093825,.693015461,.462916031]))
    camera.get_world_pose=lambda *,camera_axes:pose
    camera.get_depth=lambda *,device:frame["distance_to_image_plane"]
    _,grid=env._read_surround(2)
    assert grid[1,4].any() and renders==[1.]*4
    assert '"outside_field": true' in capsys.readouterr().out
    # Reject unknown geometry, plausible colored objects or missing direct depth.
    env.team_template_sha256="unknown"
    with pytest.raises(EmptyDepthFrameError):
        env._read_surround(2)
    env.team_template_sha256=GUARDED_TEMPLATE[1]
    frame["rgb"][1,1]=[203,212,32]
    with pytest.raises(EmptyDepthFrameError):
        env._read_surround(2)
    frame["rgb"][1,1]=223
    camera.get_depth=lambda *,device:None
    with pytest.raises(EmptyDepthFrameError):
        env._read_surround(2)
    assert env.sim.current_time==1.


def test_possible_triangle_in_outward_view_is_not_empty():
    from frc_rebuilt.rl.camera_clearance import misses_field
    from frc_rebuilt.robot_model import quat_wxyz_to_matrix
    rotation=quat_wxyz_to_matrix(np.array([.117227142,.540093825,.693015461,.462916031]))
    origin=np.array([-3.5453336,2.8200202,.9472246])
    a=np.tan(np.deg2rad(50.))
    def clear(points,r=rotation):
        return misses_field(points,np.array([[0,1,2]]),origin,r,a,a*9/16)
    points=origin-rotation[:,2]+np.array([[-3.,-3.,0.],[3.,-3.,0.],[0.,3.,0.]])
    assert not clear(points)
    assert clear(points-[0,0,20])
    assert not clear(points,rotation*0)


def test_only_confirmed_upward_empty_sky_can_supply_zero_points(monkeypatch, capsys):
    monkeypatch.setenv("FRC_REQUIRE_VIEW_DEPTH", "1")
    env = rig()
    half = np.deg2rad(22.5)
    env.slots[1].controller.chassis_pose = lambda: (
        np.array([1., 2., .3]), np.array([np.cos(half), 0., np.sin(half), 0.]))
    camera = env.cameras[1, "shooter"]
    frame = camera.get_current_frame()
    frame["distance_to_image_plane"].fill(np.inf)
    frame["rgb"][0, 0] = 180
    camera.pause = camera.resume = env.sim.render = lambda: None
    camera.get_world_pose = lambda *, camera_axes: (np.zeros(3), np.array([0.,1.,0.,0.]))
    camera.get_depth = lambda *, device: frame["distance_to_image_plane"]
    _, grid = env._read_surround(2)
    assert grid[1,4].any() and "SURROUND_CLEAR_SKY" in capsys.readouterr().out
    # No fallback for missing or conflicting annotator depth, even tipped.
    camera.get_depth = lambda *, device: np.ones((20,32))
    with pytest.raises(CameraFrameError, match="1:shooter"):
        env._read_surround(2)
    assert env.sim.current_time == 1.


@pytest.mark.parametrize("repair", ["restored","persists","clock","other_view","disabled"])
def test_single_dead_rgb_callback_fails_closed_or_restores_matched_frame(monkeypatch,repair):
    monkeypatch.setenv("FRC_REQUIRE_VIEW_DEPTH","0" if repair=="disabled" else "1")
    env=rig()
    bad=env.cameras[1,"right"]
    frame=bad.get_current_frame()
    frame["rgb"].fill(0)
    calls, renders = [], []

    def resume():
        calls.append("resume")
        if repair=="clock":
            env.sim.current_time+=.1
        if repair=="other_view":
            env.cameras[0,"shooter"].get_current_frame()["rendering_time"]=.4

    def render():
        renders.append(env.sim.current_time)
        if calls and repair!="persists":
            frame["rgb"].fill(197)
    bad.pause=lambda: calls.append("pause")
    bad.resume=resume
    env.sim.render=render
    if repair=="restored":
        rgb, features=env._read_surround(2)
        assert (rgb[1,CAMERA_SURROUND_NAMES.index("right")]==197).all()
        assert features[:,4].any(axis=(1,2)).all()
    else:
        reason={"other_view":"Stale cameras","clock":"advanced physics"}.get(repair,"Black RGB")
        with pytest.raises(CameraFrameError,match=reason):
            env._read_surround(2)
    assert calls==([] if repair=="disabled" else ["pause","resume"])
    assert renders and all(t==1. for t in renders)
    assert len(renders)<=11


def test_multiple_black_cameras_fail_without_callback_changes(monkeypatch):
    monkeypatch.setenv("FRC_REQUIRE_VIEW_DEPTH","1")
    env=rig()
    env.sim.render=lambda: None
    for k in ((0,"intake"),(1,"right")):
        sensor=env.cameras[k]
        sensor.get_current_frame()["rgb"].fill(0)
        sensor.pause=sensor.resume=lambda: pytest.fail("Unexpected refresh")
    with pytest.raises(CameraFrameError,match="Black RGB"):
        env._read_surround(2)
