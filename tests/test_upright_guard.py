"""Replay measured drive samples from the two rejected seed 10346 runs."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from frc_rebuilt.rl.team_post_clearance import PostClearance


# Proprioception, drive commands and horizontal stroke immediately before
# the original trajectories converged with the far TRENCH support.
CASES = {
    731: ([-.20742,.34244,.47998,-.87728,-.26289,.03754,.14874],
          [-.4513,-.0398,.3657], -.002337,
          [-.26816,.06540,.45196,.89204,.23651,.06244,-.19621]),
    1262: ([.40858,.30078,.12227,-.99250,-.16924,.09021,-.18568],
           [-.6856,.2508,-.1866], -.000315,
           [.37413,.07687,-.98984,.14221,-.04034,-.24601,-.19140]),
}


def sweep(monkeypatch, tick, *, flag=True, mirror=1):
    monkeypatch.setenv("FRC_UPRIGHT_CLEARANCE", "1" if flag else "0")
    guard = PostClearance(3, protect_corner=True)
    state, initial, retract, peer = CASES[tick]
    pose = np.zeros((3, 30), np.float32)
    pose[0,:7] = state
    pose[1,:7] = peer
    pose[2,1] = -.55
    pose[:,[0,3,4,6]] *= mirror
    pose[0,8] = 16/8
    controls = np.zeros((3,7), np.float32)
    controls[0] = [*initial,1.,1.,-1.,-1.]
    controls[0,[0,2]] *= mirror
    slots = [NS(dumping=False,controller=NS(_feed=False,container_extension=1.+retract/.145))
             for _ in pose]
    drivers = [NS(phase="collect",path=[],events=[]) for _ in pose]
    held = np.zeros(3,bool)

    def step(t):
        cmd = controls.copy()
        result = guard.apply(slots,drivers,pose,cmd,t,held)
        np.testing.assert_array_equal(cmd[:,3:], controls[:,3:])
        np.testing.assert_array_equal(cmd[~result], controls[~result])
        assert not result[1:].any()
        return bool(result[0]), cmd[0,:3]

    return guard, pose, controls, slots, drivers, held, step


@pytest.mark.parametrize("tick",CASES)
@pytest.mark.parametrize("mirror",[-1,1])
def test_sweep_brakes_before_contact(monkeypatch,tick,mirror):
    guard, _, _, _, drivers, _, step = sweep(monkeypatch,tick,mirror=mirror)
    for t in range(tick,tick+4):
        active, drive = step(t)
        assert active
        # The first trace has a teammate on a converging course behind it.
        np.testing.assert_allclose(drive,[0.,0. if tick==731 else -.40,0.])
    for t in range(tick+4,tick+12):
        assert not step(t)[0]
    assert guard.report()["upright_starts"]==1
    assert guard.report()["upright_robot_s"]==.4
    assert [e["kind"] for e in drivers[0].events]==["upright_brake","upright_end"]


@pytest.mark.parametrize("mode",["off","folded","held","feed","dump","phase","away",
                                 "straight","slow","clear","no_intake","retreat"])
def test_no_interception(monkeypatch,mode):
    _,pose,cmd,slots,drivers,held,step = sweep(monkeypatch,1262,flag=mode!="off")
    if mode=="folded": slots[0].controller.container_extension=.25
    if mode=="held": held[0]=True
    if mode=="feed": slots[0].controller._feed=True
    if mode=="dump": slots[0].dumping=True
    if mode=="phase": drivers[0].phase="return"
    if mode=="away": cmd[0,0]=.5
    if mode=="straight": pose[0,6]=0.
    if mode=="slow": pose[0,4]=-.05
    if mode=="clear": pose[0,1]=2.03/8
    if mode=="no_intake": cmd[0,3]=-1.
    if mode=="retreat": cmd[0,1]=-.6
    assert not step(1262)[0]


@pytest.mark.parametrize("mode",["jump","override","retreat","feed","peer"])
def test_reevaluate_every_tick(monkeypatch,mode):
    _,pose,cmd,_,_,held,step=sweep(monkeypatch,1262)
    assert step(1262)[0]
    if mode=="override": held[0]=True
    if mode=="retreat": cmd[0,1]=-.65
    if mode=="feed": cmd[0,5]=1.
    if mode=="peer": pose[1,:2]=pose[0,:2]+[0.,-.18]
    active, drive=step(1264 if mode=="jump" else 1263)
    assert active==(mode=="peer")
    if active: np.testing.assert_array_equal(drive,np.zeros(3))
