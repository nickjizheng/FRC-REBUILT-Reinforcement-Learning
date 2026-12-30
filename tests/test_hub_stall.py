import json
from types import SimpleNamespace as NS

import numpy as np
import pytest

from frc_rebuilt.rl.hub_stall import HubStall, enabled


def scene(*, edge=False):
    guard = HubStall(3, edge=True) if edge else HubStall(3)
    pose = np.zeros((3, 30), np.float32)
    pose[:, :2] = np.array([(-.32, 2.48), (2.9, 2.), (-3., -1.)])/8
    pose[:, 2] = 1.
    pose[0, 8] = 37/8
    drivers = [NS(phase="collect", events=[]) for _ in pose]
    slots = [NS(dumping=False, controller=NS(_feed=False)) for _ in pose]
    occupied = np.zeros(3, bool)
    action = np.tile(np.array([.01, .15, .17, 1., 1., -1., -1.]), (3, 1))

    def step(t):
        cmd = action.copy()
        mask = guard.apply(slots, drivers, pose, cmd, t, occupied)
        assert mask.tolist()[1:] == [False, False]
        np.testing.assert_array_equal(cmd[~mask], action[~mask])
        np.testing.assert_array_equal(cmd[:, 3:], action[:, 3:])
        if mask[0]:
            np.testing.assert_array_equal(cmd[0, :3], [0., -.5, 0.])
        return mask[0]

    return guard, pose, drivers, slots, occupied, action, step


def test_releases_once_per_visit_and_only_after_three_seconds():
    guard, pose, drivers, *_, step = scene()
    assert [t for t in range(95) if step(t)] == list(range(30, 36))
    assert guard.report() == dict(starts=1, robot_s=.6)
    assert drivers[0].events[0]["reason"] == "far_hub_stall"
    pose[0, 1] = 1.95/8
    assert not step(95)
    pose[0, 1] = 2.48/8
    assert [t for t in range(96, 127) if step(t)] == [126]


@pytest.mark.parametrize("reason", ["load", "blocked", "traffic", "approach", "exit",
                                    "intake", "feed", "ferry", "gap", "passed"])
def test_abort_and_yield(reason):
    guard, pose, drivers, slots, occupied, action, step = scene()
    assert sum(step(t) for t in range(31)) == 1
    if reason == "load":
        pose[0, 8] += 1/8
    elif reason == "blocked":
        occupied[0] = True
    elif reason == "traffic":
        pose[1, :2] = (0., 1.8/8)
    elif reason == "approach":
        pose[1, :2] = (0., .2/8)
        pose[1, 5] = 1.5/4
    elif reason == "exit":
        drivers[0].phase = "exit"
    elif reason == "intake":
        action[0, 3] = -1
    elif reason == "feed":
        slots[0].controller._feed = True
    elif reason == "ferry":
        action[0, 6] = 1
    elif reason == "passed":
        pose[0, 1] = 2./8
    assert not step(32 if reason == "gap" else 31)
    assert guard.ticks == 1


@pytest.mark.parametrize("case", ["idle", "turn", "slow", "loading", "empty", "backing", "elsewhere"])
def test_normal_collection_keeps_policy_control(case):
    _, pose, _, _, _, action, step = scene()
    for t in range(70):
        if case == "idle":
            action[0, :2] = 0
        elif case == "turn":
            pose[0, 6] = .4/6
        elif case == "slow":
            pose[0, 0] += .01/8
        elif case == "loading":
            pose[0, 8] = (25+t//20)/8
        elif case == "empty":
            pose[0, 8] = 0.
        elif case == "backing":
            action[0, 1] = -.5
        elif case == "elsewhere":
            pose[0, 1] = -2.48/8
        assert not step(t)


def test_opt_in_expires_and_requires_the_target_stage(tmp_path):
    assert not enabled(tmp_path, 187)
    (tmp_path/"hub_stall_0187.json").write_text(json.dumps(dict(version=1, first_index=187, stage=1)))
    for stage in [0, 1, 2]:
        (tmp_path/"team_push_0187.json").write_text(json.dumps(dict(version=1, first_index=187, stage=stage)))
        assert all(enabled(tmp_path, i) == (stage == 1) for i in range(187, 195))
    assert not enabled(tmp_path, 186)
    assert not enabled(tmp_path, 195)


@pytest.mark.parametrize("sign", [-1,1])
def test_isolated_low_load_at_hub_edge(sign):
    for edge in (False,True):
        guard, pose, drivers, slots, mask, cmd, step = scene(edge=edge)
        pose[0, :2] = np.array([sign*1.125,2.78])/8
        pose[1, :2] = (3.5/8, -.5/8)
        pose[0, 8] = 6/8
        cmd[0, :3] = (-sign*.35,.08,.14)
        assert [t for t in range(125) if step(t)] == (list(range(50,56)) if edge else [])
        assert len(drivers[0].events) == int(edge)


@pytest.mark.parametrize("case", ["foldable","full","motion","peer","intake","feed","override",
                                  "heading","loading","gap","elsewhere","retreat"])
def test_edge_abort(case):
    _, pose, drivers, slots, mask, cmd, step = scene(edge=True)
    pose[0, :2] = np.array([1.125,2.78])/8
    pose[0, 8] = 7/8
    cmd[0, :3] = (-.35,.08,.14)
    for t in range(51):
        if t==32:
            if case=="foldable": pose[0,8]=2/8
            if case=="full": pose[0,8]=13/8
            if case=="heading": pose[0,2:4]=[0.,1.]
            if case=="loading": pose[0,8]+=1/8
            if case=="gap": continue
        if case=="peer": pose[1,:2]=[1.125/8,1.5/8]
        if case=="motion": pose[0,4]=.4/4
        if case=="override": mask[0]=True
        if case=="elsewhere": pose[0,0]=1.6/8
        if case=="intake": cmd[0,3]=-1.
        if case=="feed": slots[0].controller._feed=True
        if case=="retreat": cmd[0,1]=-.5
        assert not step(t)
