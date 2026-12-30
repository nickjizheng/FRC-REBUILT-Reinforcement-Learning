"""Geometry used only to assess physical high-centering in recorded trials."""
import numpy as np

from scripts.rl import underbody_probe as probe


def test_pan_contact_includes_rear_edge_but_excludes_near_misses_and_cargo():
    half, center = probe.BELLY_PAN_COLLIDER
    x = center[0] - half[0]
    z = center[2] - half[2]
    # The first center is outside the footprint, as in the batch 86 jam.
    fuel = np.array([[x-.016, 0., z-.068], [x-.05, 0., z-.068],
                     [x+.05, 0., z-.068], [x+.05, 0., z+.09],
                     [x+.05, 0., z-.10], [x-.016, center[1]+half[1]+.04, z-.068]])
    np.testing.assert_array_equal(probe.pan_contact(fuel),
                                  [True, False, True, False, False, False])


def test_detect_loaded_wheel_lift_separately_from_hopper_fuel_and_ramp_height():
    # Three 0.1 s samples above the floor. Two include a FUEL center
    # below the pan, but only the last has two elevated wheels.
    low = np.array([[.15]*4, [0, .025, 0, 0], [0, 0, .055, .065]])
    under = np.array([[False]*2, [True, False], [True, True]])
    result = probe.describe(under, low)
    assert result == dict(pan_ticks=2, max_under=2, lifted_with_fuel_ticks=1,
                          longest_lift_with_fuel_s=.1)


def test_lift_intervals_include_first_and_last_frames_without_joining_gaps():
    low = np.full((8,4), .08)
    under = np.array([[True], [True], [False], [True], [False], [True], [True], [True]])
    result = probe.describe(under, low)
    assert result["lifted_with_fuel_ticks"] == 6
    assert result["longest_lift_with_fuel_s"] == .3
    assert probe.describe(under, low*0)["longest_lift_with_fuel_s"] == 0


def test_crossing_requires_motion_past_the_crest_and_all_four_tires_back_down():
    y = np.array([-3.6, -2.7, -2.44, -2.32])
    tires = np.zeros((4, 4))
    tires[2, 3] = .04
    assert probe.clearance_time(y[:3], tires[:3], 1) is None
    assert probe.clearance_time(y, tires, 1) == .4
    assert probe.clearance_time(y, tires, -1) is None
    assert probe.clearance_time(np.array([-4.57, -4.85]), tires[:2], -1) == .2
