import numpy as np
import pytest
from types import SimpleNamespace as NS

from frc_rebuilt.rl.drive_recovery import Recovery, maneuver, vector
from scripts.rl.train_recovery import schedule, totals


def state():
    s = np.zeros(30, np.float32)
    s[2], s[8] = 1, 1
    return s


def obs():
    return np.zeros((5,160,160), np.float32)


DRIVE = np.array([0., .7, 0., 1., 1., -1., -1.], np.float32)


def test_actual_reverse_and_turn_without_overwriting_intake_or_shoot():
    s = state()
    np.testing.assert_equal(maneuver(0, 2, False, s, DRIVE), DRIVE)
    for choice in range(1, 5):
        a = maneuver(choice, 0, False, s, DRIVE)
        assert a[1] < 0 and a[0] != 0
        np.testing.assert_equal(a[3:], DRIVE[3:])
        assert abs(a).max() <= 1
        b = maneuver(choice, 0, True, s, -DRIVE)
        assert b[1] > 0
        np.testing.assert_equal(b[3:], -DRIVE[3:])
    assert maneuver(1, 2, False, s, DRIVE)[0] == -maneuver(2, 2, False, s, DRIVE)[0]
    np.testing.assert_equal(maneuver(1, 16, False, s, DRIVE), DRIVE)


def test_action_features_ignore_occluded_and_hopper_pixels():
    s, b = state(), obs()
    base = vector(s, DRIVE, b, None, 50, 0, 0)
    assert base.shape == (24,) and np.isfinite(base).all()
    b[:4,50:65,53:70] = np.asarray([1., .95, 0., .1])[:,None,None]
    np.testing.assert_equal(vector(s, DRIVE, b, None, 50, 0, 0), base)
    b[:,79:82,79:82] = 1
    np.testing.assert_equal(vector(s, DRIVE, b, None, 50, 0, 0), base)
    b[4,50:65,53:70] = 1
    assert np.any(vector(s, DRIVE, b, None, 50, 0, 0) != base)


class Trigger:
    def clear(self):
        pass

    def push(self, *args):
        return "stalled"


def forced():
    r = Recovery(lambda x: (1, "stored sample"))
    r.monitor = Trigger()
    return r


def test_recovery_only_trains_triggered_options_and_splits_handoff():
    r = forced()
    s = state()
    def step(t, phase, trip=None, load=0):
        return r.step(phase, s, DRIVE, obs(), t, trip, load)
    np.testing.assert_equal(step(0,'exit'), DRIVE)
    assert not r.events
    assert step(25,'collect')[1] < 0
    assert step(26,'collect')[1] < 0
    assert len(r.events) == 1
    # New pickups interrupt backing up immediately.
    s[8] = 11/8
    np.testing.assert_equal(step(27,'collect',load=3), DRIVE)
    trip = NS(start=4., lane=1.52, committed=True)
    s[8] = 50/8
    assert step(40,'return',trip,42)[1] > 0
    assert not trip.committed and len(r.events)==2
    np.testing.assert_equal(step(41,'shoot',trip,42), DRIVE)
    r.finish(dict(scored_new=35, crossed=True, return_success=True))
    for phase in ('collect','return'):
        [(sample, reward, elapsed)] = r.rows[phase]
        assert sample == 'stored sample' and reward > 0 and elapsed >= 1


def test_idle_spinning_and_failure_are_not_productive():
    r=forced()
    for tick in range(100,125):
        s=state()
        s[0]=(tick-100)/60
        r.step('collect',s,DRIVE,obs(),tick,None,1)
    r.step('done',state(),DRIVE,obs(),200,None,1)
    r.finish(dict(scored_new=0,crossed=False, return_success=False))
    assert all(reward < 0 for _,reward,_ in r.rows['collect'])
    assert r.rows['return'] == []


def test_only_measured_load_can_interrupt_pickup():
    r = forced()
    s = state()
    r.step("collect", s, DRIVE, obs(), 40, None, 0)
    # The training-only qualification set changed, but the sensor stayed fixed.
    assert r.step("collect", s, DRIVE, obs(), 41, None, 1)[1] < 0
    s[8] += .125
    np.testing.assert_equal(r.step("collect", s, DRIVE, obs(), 42, None, 0), DRIVE)


def test_ablation_is_passive_even_at_stall():
    r=Recovery(None)
    r.monitor=Trigger()
    for tick in range(30, 51):
        np.testing.assert_equal(r.step('collect',state(),DRIVE,obs(),tick,None,0), DRIVE)
    assert r.events and all(e['choice']==0 for e in r.events)


def test_holdouts_are_paired_and_never_seen_in_training():
    runs=list(schedule(8, 15100))
    train=[seed for tag,seed,assist in runs if tag.startswith('train')]
    base=[(seed,assist) for tag,seed,assist in runs if tag.startswith('baseline')]
    final=[(seed,assist) for tag,seed,assist in runs if tag.startswith('evaluation')]
    assert len(train)==8 and train[0] == 8206
    assert base==final and len(base)>=2
    assert not set(train).intersection(seed for seed,_ in final)
    assert {a for _,a in final}=={True,False}


def test_totals_do_not_drop_empty_or_failed_episodes():
    data=[dict(recoveries=[], scored_new=42, return_success=True, handoff=True, crossed=True,
               shots=48,verified=44,scored_preloads=2),
          dict(recoveries=[dict(phase='collect',choice=1)], scored_new=0, return_success=False,
               handoff=False,crossed=False,shots=0,verified=0,scored_preloads=0)]
    summary=totals(data)
    assert summary['trials']==2 and summary['mean_scored_new']==21
    assert summary['collect_decisions']==1 and summary['return_decisions']==0
