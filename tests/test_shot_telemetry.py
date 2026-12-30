"""CPU-only traces using the actual controller status and HUB router fields."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from frc_rebuilt.competition_robot import HUB_TARGETS, CompetitionRobotController
from frc_rebuilt.isaac_scene import HubRouter
from frc_rebuilt.shot_telemetry import ShotTelemetry


@pytest.fixture
def trace(tmp_path):
    path = tmp_path / "logs" / "shots.jsonl"
    recorder = ShotTelemetry(path)
    controller = CompetitionRobotController()
    controller.chassis_pose = lambda: (
        np.array([3.5, HUB_TARGETS["blue"][1], 0.0]),
        np.array([1.0, 0.0, 0.0, 0.0]),
    )
    controller.chassis_velocity = lambda: (np.zeros(3), 0.0)
    controller.magazine = [0, 1, 2]
    status = controller.update(None, 0.0, "blue", allow_drive=False)
    router = HubRouter(None, 4)
    router._previous_positions = np.ones((4, 3))
    # The observer must work with only cached values, after control has finished.
    controller.chassis_pose = controller.chassis_velocity = None

    def tick(now, **changes):
        recorder.update(now, controller, {**status, **changes}, router)

    def rows(event):
        data = [json.loads(line) for line in path.read_text().splitlines()]
        return [row for row in data if row["event"] == event]

    return controller, router, tick, rows


def test_trigger_inventory_and_coasting_exits(trace):
    robot, _, tick, rows = trace
    tick(0)
    tick(0.03)
    tick(0.1, request_mode="HOLD", should_feed=True, feeding=False)
    robot.magazine = [3]
    tick(0.2, fired_indices=[0, 1], fired_modes=["score", "ferry"])
    control = rows("control")
    assert len(control) == 3
    assert control[1]["trigger"] == "HOLD"
    assert control[1]["should_feed"] and not control[1]["feeding"]
    assert control[1]["distance_m"] == 3.5
    assert control[1]["tilt_deg"] == control[1]["yaw_error_deg"] == 0
    assert [(row["id"], row["mode"]) for row in rows("muzzle")] == [(0, "score"), (1, "ferry")]
    assert rows("inventory")[0]["left_without_muzzle"] == [2]
    assert rows("inventory")[0]["entered"] == [3]


def test_credited_and_inactive_hubs_match_ids_once_without_consuming_events(trace):
    robot, router, tick, rows = trace
    robot.magazine = []
    tick(0.1, fired_indices=[1, 0], fired_modes=["score", "ferry"])
    router.pending = {1: (3.0, "blue", 0, 1.0), 0: (3.0, "red", 0, 1.0)}
    router.score_events.append(("blue", 1))
    tick(1.04)
    tick(1.07)
    assert router.score_events == [("blue", 1)] and set(router.pending) == {0, 1}
    assert rows("hub") == [
        {"t": 1.04, "event": "hub", "id": 0, "hub": "red", "credited": False, "mode": "ferry", "elapsed_s": 0.94},
        {"t": 1.04, "event": "hub", "id": 1, "hub": "blue", "credited": True, "mode": "score", "elapsed_s": 0.94},
    ]


def test_feeder_commands_and_pickup_clear_are_visible_in_the_next_drive(trace):
    robot, _, tick, rows = trace
    robot.intake_transit = {3: 1}
    tick(.1, clearing_pickup=True, gate_target_m=0., bed_target_deg=0.)
    tick(.2, clearing_pickup=False, gate_target_m=.087, bed_target_deg=-8.)
    assert rows("control")[0]["clearing_pickup"]
    assert rows("control")[1]["bed_target_deg"] == -8.
    assert rows("control")[1]["gate_target_m"] == .087
    assert len(rows("bridge")) == 1


def test_landing_recapture_and_clock_reset_end_attribution(trace):
    robot, router, tick, rows = trace
    robot.magazine = []
    tick(8.0, fired_indices=[0, 1, 2], fired_modes=["score"] * 3)
    router._previous_positions[0, 2] = 0.08
    robot.magazine = [1]
    tick(9.0)
    assert rows("landed")[0]["id"] == 0
    assert rows("recaptured")[0]["id"] == 1
    router.pending[0] = (11.0, "blue", 0, 1.0)
    router.score_events.append(("blue", 0))
    tick(10.0)
    router.score_events.clear()
    tick(0.0)
    router.score_events.append(("red", 2))
    tick(0.1)
    assert len(rows("reset")) == 1
    assert [(row["id"], row["elapsed_s"]) for row in rows("hub")] == [(0, None), (2, None)]


def test_optional_and_failing_output_do_not_affect_control(trace, tmp_path, caplog):
    ShotTelemetry(None).update(0.0, None, None, None)
    robot, router, _, _ = trace
    blocker = tmp_path / "file"
    blocker.touch()
    recorder = ShotTelemetry(blocker / "shots.jsonl")
    recorder.update(0.0, robot, {"fired_indices": []}, router)
    assert recorder.path is None
    recorder.update(0.1, None, None, None)
    assert len(caplog.records) == 1
    assert str(blocker) in caplog.text


def test_controller_to_hub_end_to_end_using_sampled_positions(tmp_path):
    recorder = ShotTelemetry(tmp_path / "manual.jsonl")
    robot = CompetitionRobotController()
    origin = np.array([3.5, HUB_TARGETS["blue"][1], 0.0])
    robot.chassis_pose = lambda: (origin, np.array([1.0, 0.0, 0.0, 0.0]))
    robot.chassis_velocity = lambda: (np.zeros(3), 0.0)
    positions = origin + np.array([[-0.31, 0.08, 0.44]])
    fuel = SimpleNamespace(
        get_world_poses=lambda: (positions, None),
        set_world_poses=lambda **kwargs: None,
        set_linear_velocities=lambda *args, **kwargs: None,
    )
    router = HubRouter(fuel, 1)

    def tick(now):
        router.step(now)
        robot.step_intake(fuel, set(router.pending))
        status = robot.update(fuel, now, "blue", allow_drive=False)
        recorder.update(now, robot, status, router)

    robot.state_machine.press_hold()
    tick(0.0)
    tick(0.033)
    tick(0.067)
    positions[0, 2] = 0.70
    tick(0.1)
    positions[0] = [0.0, router.HUBS["blue"]["sensor_y"], 2.0]
    tick(1.0)
    positions[0, 2] = 1.2
    tick(1.1)
    data = [json.loads(line) for line in recorder.path.read_text().splitlines()]
    assert any(row.get("feeding") for row in data)
    assert [row["local_m"] for row in data if row["event"] == "muzzle"] == [[-0.31, 0.08, 0.70]]
    assert not any(row["event"] == "inventory" for row in data)
    assert router.score_events == [("blue", 0)]
    assert data[-1] == {
        "t": 1.1, "event": "hub", "id": 0, "hub": "blue", "credited": True, "mode": "score", "elapsed_s": 1.0
    }


def test_bridge_snapshots_only_on_the_start_of_a_clearing_pulse(trace):
    robot, _, tick, rows = trace
    robot._previous_local = np.array(
        [[0.22, 0.27, 0.21], [0.25, 0.30, 0.56], [0.0, 0.0, 0.25], [0.4, 0.0, 0.18]]
    )
    robot.intake_transit = {3: 1}
    tick(0.0, clearing_bridge=True)
    tick(0.03, clearing_bridge=True)
    tick(0.15)
    tick(0.50, clearing_bridge=True)
    bridges = rows("bridge")
    assert len(bridges) == 2
    assert bridges[0]["local_m"]["1"] == [0.25, 0.30, 0.56]
    assert bridges[0]["transit_m"]["3"] == [0.4, 0.0, 0.18]


def test_idle_drum_speed_is_logged_without_a_fire_request(trace):
    robot, _, tick, rows = trace
    robot.measured_flywheel_rps = lambda: 24.75
    tick(0)
    tick(0.25)
    tick(0.5)
    records = rows("control")
    assert len(records) == 2
    assert records[-1]["spinning"] and not records[-1]["feeding"]
    assert records[-1]["flywheel_measured_rps"] == 24.75
    assert records[-1]["flywheel_command_rps"] > 0
    assert not rows("muzzle")
