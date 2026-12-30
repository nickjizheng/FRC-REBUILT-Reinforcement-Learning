"""Route playback stays separate from policy evaluation and live physics."""
import json
import math
from types import SimpleNamespace as NS

import numpy as np
import pytest

from frc_rebuilt.rl.cycle_v2 import CyclePhase, CycleV2Config, CycleV2State
from scripts.rl import team_route as replay


def recording(phase="collect"):
    return dict(events=[], path=[[t, phase, 1.52, -5.5, 25, 94, 91,
                                 0., .5, 0., 1., 1., -1., -1.]
                                for t in range(replay.STEPS)])


def robot(i=0):
    cycle = CycleV2State(CycleV2Config(sustained_collection=True))
    cycle.reset([i], position=-5.5, phase=CyclePhase.LEAVE)
    c = NS(magazine=[i], shots_fired=0,
           chassis_pose=lambda: ([1.52, -5.5, 0.], [1., 0., 0., 0.]),
           chassis_velocity=lambda: ([0., 0., 0.], 0.),
           solve_auto_aim=lambda alliance: dict(valid=True, tilt_deg=0.),
           _np=np.asarray, _mechanism_indices={"intake_fold": 0, "horizontal_retract": 1,
                                              "vertical_lower": 2, "shooter_lower": 3},
           articulation=NS(get_joint_positions=lambda: [0., 0., 0., 0.]))
    return NS(index=i, controller=c, cycle_v2=cycle, dumping=False,
              clock_s=12., stage_d_first_inactive=None,
              cycle_v2_stats={"fuel_layout": "official"},
              custody=NS(fresh_score=0, recycled_score=0),
              match_ferry_fired_this_step=set(), match_ferry_landed_this_step=set(),
              match_scored_this_step=set())


def pose():
    return np.array([1.52/8, -5.5/8, 1., 0., 0., 0., 0.])


def test_input_validation():
    data = recording()
    data["path"][8][12] = 1.
    with pytest.raises(ValueError):
        replay.Route(data)
    data["path"].pop()
    with pytest.raises(ValueError):
        replay.Route(data)


def test_feedback_in_field_frame_keeps_mechanisms_and_ignores_recorded_counts():
    data = recording()
    route = replay.Route(data)
    assert route.heading[600] == pytest.approx(math.pi/2)
    p = pose()
    p[0] -= .2/8
    cmd, error = route.command(robot(), p, 600)
    assert error == pytest.approx(.2)
    assert cmd[0] == pytest.approx(1.12*.2)
    np.testing.assert_allclose(cmd[1:], [.5, 0, 1, 1, -1, -1], atol=1e-6)
    assert data["path"][600][7] == 0.


def test_preserves_manual_ferry_and_active_dump():
    data = recording("ferry")
    data["path"][0][13] = 1.
    route = replay.Route(data)
    slot = robot()
    cmd, _ = route.command(slot, pose(), 0)
    np.testing.assert_array_equal(cmd, [0, 0, 0, 1, 1, -1, 1])
    slot.dumping = True
    cmd, _ = route.command(slot, pose(), 1)
    assert not cmd[:3].any() and slot.dumping
    assert slot.cycle_v2.phase is CyclePhase.LEAVE


@pytest.mark.parametrize("empty", [True, False])
def test_home_sweep_requires_actual_ammunition_and_settling(empty):
    data = recording("shoot")
    data["path"][0][1] = "home"
    data["path"][1][12] = 1.
    for row in data["path"]:
        row[8] = 0.
    route = replay.Route(data)
    slot = robot()
    if empty:
        slot.controller.magazine.clear()
    clicks = [route.command(slot, pose(), t)[0][5] > 0 for t in range(9)]
    assert np.flatnonzero(clicks).tolist() == ([] if empty else [5])
    assert slot.cycle_v2.phase is (CyclePhase.LEAVE if empty else CyclePhase.SCORE)


def test_trench_clearance_precedes_turn_for_bump():
    data = recording("return")
    for row in data["path"]:
        row[2:4] = [-2.55, -2.4]
    route = replay.Route(data)
    p = pose()
    p[:4] = [-3.2/8, -3.15/8, -1., 0.]
    cmd, _ = route.command(robot(), p, 100)
    assert abs(cmd[0]) < .28 and cmd[1] > 0
    assert abs(cmd[2]) < .001  # still facing the trench
    p[:4] = [-1.5/8, -3.15/8, 1., 0.]
    cmd, _ = route.command(robot(), p, 101)
    assert abs(cmd[2]) < .001  # facing +Y on the bump


def test_shared_archive_uses_terminal_measurements_and_keeps_source_separate(tmp_path):
    from scripts.rl.render_team_record import validate

    team = tmp_path/"team"
    team.mkdir()
    result = dict(seed=9918, stage="match", index=17, robots=3, layout="official",
                  team_score=496, horizon_s=159.9, start_s=0., fuel=504)
    (team/"0017_result.json").write_text(json.dumps(result))
    (team/"0017_paths.json").write_text(json.dumps([recording("exit")]*3))
    args = NS(team=team, out=tmp_path/"replay", index=17)
    replay.prepare(args)
    slots = [robot(i) for i in range(3)]
    router = NS(scored={"blue": 0}, sandbox=False)
    points = np.zeros((504, 3))
    for slot in slots:
        slot.router = router
        slot.fuel = NS(get_world_poses=lambda: (points, None))
    obs = dict(proprio=np.stack([pose()]*3))

    def step(commands):
        assert commands.shape == (3, 7)
        points[4, 1] += .001
        for slot in slots:
            slot.clock_s += .1
        return obs, np.zeros(3), np.zeros(3, bool), dict(unhealthy=False)

    env = NS(shared_field=True, slots=slots, reset_slots=lambda ids: obs, step=step,
             fuel=NS(count=504), fuel_per_env=504, cfg=NS(match_ferry=False, catch_lobs=True))
    replay.run(args, env, lambda: None)
    report = json.loads((args.out/"0017_result.json").read_text())
    assert report["team_score"] == report["sensor"] == 0
    assert report["source_score"] == 496
    assert report["overall_mean_error_m"] == pytest.approx(0.)
    capture = json.loads((args.out/"0017_capture.json").read_text())
    frames = np.load(capture["archive"], mmap_mode="r")
    validate(frames)
    assert frames.shape == (1600, 3)
    assert np.isnan(frames[-1]["action"]).all()
    assert frames[-1, 0]["fuel"][4, 1] == pytest.approx(1.599)
    assert np.array_equal(frames["fuel"][:, 0], frames["fuel"][:, 2])
    assert not (team/"0017_capture.json").exists()
