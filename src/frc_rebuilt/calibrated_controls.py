"""Competition robot shooter, swerve, and moving-shot control math for Isaac.

The original calibration comes from local FRC sources via
``tools/import_robot_controls.py``. A separate curve drives the physical
rollers in Isaac. Both can be tested without WPILib.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from frc_rebuilt.rollers import (
    DRUM_RADIUS,
    GUIDE_BASE_MPS,
    GUIDE_STREAM_MPS,
    SUSTAINED_SPEED_TRIM_MPS,
    surface_speed,
)

PROJECT = Path(__file__).resolve().parents[2]
SPEC_PATH = PROJECT / "assets" / "robot_runtime" / "control_spec.json"

# Measured on the 240 Hz contact rig. Chassis-to-HUB range, nominal
# drive speed before the surface-speed ratio, hood request, flight time.
# The commanded speed is a wheel calibration input, never a ball velocity.
# Near the mechanical stop range is controlled by wheel speed alone.
_CONTACT = np.asarray([
    (1.40, 5.57, 71., .70),
    (1.65, 5.65, 71., .77),
    (2.00, 5.87, 71., .88),
    (2.46, 6.36, 71., 1.04),
    (2.83, 6.76, 71., 1.15),
    (3.00, 6.92, 70.5, 1.20),
    (3.35, 7.13, 68., 1.20),
    (3.50, 7.23, 67., 1.19),
    (4.00, 7.40, 66., 1.22),
    (4.30, 7.50, 63., 1.19),
    (4.70, 7.62, 58., 1.12),
    (5.70, 8.15, 55., 1.14),
])


def load_control_spec(path: Path = SPEC_PATH) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


@dataclass(frozen=True)
class ShooterSetpoint:
    distance_m: float
    exit_speed_mps: float
    pitch_deg: float
    motor_target_rps: float
    chassis_yaw_rad: float
    shot_yaw_rad: float
    flight_time_s: float
    clamped: bool
    guide_mps: float = GUIDE_BASE_MPS


def wrap_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


class CalibratedRobotControl:
    def __init__(self, spec: dict | None = None):
        self.spec = spec or load_control_spec()
        shooter = self.spec["shooter"]
        distance = np.asarray(shooter["distance_table"], dtype=np.float64)
        motor = np.asarray(shooter["motor_table"], dtype=np.float64)
        self.distance_m = distance[:, 0]
        self.exit_speed_mps = distance[:, 1]
        self.pitch_deg = distance[:, 2]
        self.motor_speed_axis = motor[:, 0]
        self.motor_target_rps = motor[:, 1]
        self.mount_yaw_rad = math.radians(float(shooter["mount_yaw_deg"]))

    def stationary_calibration(self, distance_m: float) -> tuple[float, float, float, bool]:
        value = float(distance_m)
        bounded = float(np.clip(value, self.distance_m[0], self.distance_m[-1]))
        speed = float(np.interp(bounded, self.distance_m, self.exit_speed_mps))
        pitch = float(np.interp(bounded, self.distance_m, self.pitch_deg))
        motor = float(np.interp(speed, self.motor_speed_axis, self.motor_target_rps))
        return speed, pitch, motor, bounded != value

    def solve_contact_shot(
        self, robot_xy, robot_velocity_xy, hub_xy, *, sustained: bool = False
    ) -> ShooterSetpoint:
        """Aim the physical rollers. The original team's lookup remains available separately."""
        delta = np.asarray(hub_xy, dtype=float) - robot_xy
        distance = math.hypot(*delta)
        lead = delta
        speed_xy = math.hypot(*robot_velocity_xy)
        # Recoil from the first row must not steer the remaining volley.
        if speed_xy > .05:
            velocity = np.asarray(robot_velocity_xy) * min(1., (speed_xy - .05) / .10)
            for _ in range(2):
                flight = np.interp(math.hypot(*lead), _CONTACT[:, 0], _CONTACT[:, 3])
                lead = delta - velocity * (flight + .10)  # feed to release, then flight
        reach = math.hypot(*lead)
        speed, pitch, flight = (
            float(np.interp(reach, _CONTACT[:, 0], column)) for column in _CONTACT.T[1:]
        )
        # Like 1678's tunnel map, use the same velocity-compensated range
        # as the hood and drum. Both endpoints were tuned on our contact rig.
        # A faster first row benefits the flatter long shots. Once the
        # packed rows clear, the remaining balls need the faster guides.
        if sustained:
            guide_mps = GUIDE_STREAM_MPS
            speed -= SUSTAINED_SPEED_TRIM_MPS
        else:
            blend = max(0., min(1., (reach - 3.35) / (3.50 - 3.35)))
            guide_mps = GUIDE_BASE_MPS + blend * (GUIDE_STREAM_MPS - GUIDE_BASE_MPS)
            speed -= .10 * blend
        # The revised feeder has a long landing group as the hood leaves
        # the upper stop and another around 4.4 m. Trim the motor command
        # continuously across those bands for both first and later rows.
        speed += float(np.interp(
            reach, [2.98, 3.15, 3.40, 3.65, 4.16, 4.40, 4.70],
            [0., -.08, -.07, 0., 0., -.12, 0.],
        ))
        bearing = math.atan2(lead[1], lead[0])
        return ShooterSetpoint(
            distance_m=distance, exit_speed_mps=speed, pitch_deg=pitch, guide_mps=guide_mps,
            motor_target_rps=surface_speed(speed) / (math.tau * DRUM_RADIUS),
            chassis_yaw_rad=wrap_angle(bearing - self.mount_yaw_rad), shot_yaw_rad=bearing,
            flight_time_s=flight, clamped=not (_CONTACT[0, 0] <= reach <= _CONTACT[-1, 0]),
        )

    def solve_shot(
        self,
        robot_xy: np.ndarray,
        robot_velocity_xy: np.ndarray,
        hub_xy: np.ndarray,
        compensate_motion: bool = True,
    ) -> ShooterSetpoint:
        robot_xy = np.asarray(robot_xy, dtype=np.float64)
        hub_xy = np.asarray(hub_xy, dtype=np.float64)
        velocity = np.asarray(robot_velocity_xy, dtype=np.float64)
        delta = hub_xy - robot_xy
        distance = float(np.linalg.norm(delta))
        if distance < 1e-9:
            direction = np.array([1.0, 0.0], dtype=np.float64)
        else:
            direction = delta / distance
        base_speed, base_pitch_deg, _, clamped = self.stationary_calibration(distance)
        base_pitch = math.radians(base_pitch_deg)
        desired_horizontal = direction * (base_speed * math.cos(base_pitch))
        relative_horizontal = desired_horizontal - velocity if compensate_motion else desired_horizontal
        vertical = base_speed * math.sin(base_pitch)
        corrected_speed = float(math.sqrt(float(relative_horizontal @ relative_horizontal) + vertical * vertical))
        corrected_pitch = math.degrees(math.atan2(vertical, float(np.linalg.norm(relative_horizontal))))
        shot_yaw = math.atan2(float(relative_horizontal[1]), float(relative_horizontal[0]))
        chassis_yaw = wrap_angle(shot_yaw - self.mount_yaw_rad)
        motor_rps = float(
            np.interp(
                corrected_speed,
                self.motor_speed_axis,
                self.motor_target_rps,
                left=self.motor_target_rps[0],
                right=self.motor_target_rps[-1],
            )
        )
        horizontal_speed = max(1e-6, float(np.linalg.norm(relative_horizontal + velocity)))
        return ShooterSetpoint(
            distance_m=distance,
            exit_speed_mps=corrected_speed,
            pitch_deg=corrected_pitch,
            motor_target_rps=motor_rps,
            chassis_yaw_rad=chassis_yaw,
            shot_yaw_rad=shot_yaw,
            flight_time_s=distance / horizontal_speed,
            clamped=clamped,
        )

    def launch_velocity_world(self, setpoint: ShooterSetpoint, chassis_velocity_xy: np.ndarray) -> np.ndarray:
        pitch = math.radians(setpoint.pitch_deg)
        relative = np.array(
            [
                setpoint.exit_speed_mps * math.cos(pitch) * math.cos(setpoint.shot_yaw_rad),
                setpoint.exit_speed_mps * math.cos(pitch) * math.sin(setpoint.shot_yaw_rad),
                setpoint.exit_speed_mps * math.sin(pitch),
            ],
            dtype=np.float32,
        )
        relative[:2] += np.asarray(chassis_velocity_xy, dtype=np.float32)
        return relative
