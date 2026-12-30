import math
import numpy as np
import pytest

from scripts.rl.drive_recorded_route import track


def sample(x=0., y=0., heading=0., phase="collect"):
    pose=np.array([x/8,y/8,math.sin(heading),math.cos(heading),0.,0.,0.])
    row=[20,phase,x,y,51,11,10,.25,-.4,.1,1.,-1.,-1.,-1.]
    return pose,row,pose[2:].copy()


def test_identical_reference_replays_controls_and_ignores_score():
    p,r,m=sample(1.5,-3.15,.9)
    for values in ([0,0,0],[55,294,282]):
        r[4:7]=values
        cmd,dist,yaw=track(p,r,m,dumping=False,loaded=True)
        np.testing.assert_allclose(cmd,r[7:])
        assert dist==0 and yaw==0


def test_field_direction_damping_yaw_wrap_and_unchanged_mechanisms():
    p,r,m=sample(1.,2.,math.pi-.04)
    p[:2]+=np.array([.1,-.1])/8
    p[2:4]=[math.sin(-math.pi+.04),math.cos(-math.pi+.04)]
    p[4:6]=[.12,-.12]
    cmd,dist,yaw=track(p,r,m,dumping=False,loaded=True)
    assert math.isclose(dist,math.sqrt(.02)) and math.isclose(yaw,math.degrees(-.08))
    assert cmd[0]<.15 and cmd[1]>-.3 and -.1<cmd[2]<.1
    np.testing.assert_allclose(cmd[3:],r[10:])


def test_aim_and_turnaround():
    p,r,m=sample(1.,-5.55,0.2,"shoot")
    r[7:10]=[0.,0.,-.7]
    r[12]=1.
    for loaded,dumping in ((True,False),(False,True),(True,True)):
        cmd,*_=track(p,r,m,dumping=dumping,loaded=loaded)
        assert not cmd[:3].any() and cmd[5]==1.
    cmd,*_=track(p,r,m,dumping=False,loaded=False)
    assert cmd[2]==pytest.approx(-.7)


def test_handles_drift_but_never_commands_a_teleport():
    p,r,m=sample(1.,-5.55,0.2,"shoot")
    p[1]=-3.9/8
    cmd,*_=track(p,r,m,dumping=False,loaded=True)
    assert -.7<cmd[1]<0 and not cmd[2]
    assert p[1]==-3.9/8
    m[1]=np.nan
    with pytest.raises(ValueError):
        track(p,r,m,dumping=False,loaded=False)


def test_clear_post_before_turning_toward_hub():
    p,r,m=sample(-3.22,-3.20,-1.54,"return")
    r[7:10]=[.89,.82,.31]
    cmd,*_=track(p,r,m,dumping=False,loaded=True)
    assert -.2<cmd[0]<0 and cmd[1]>.3 and -.1<cmd[2]<0
    np.testing.assert_allclose(cmd[3:],r[10:])
    p[1]=-2.75/8
    r[3]=-2.75
    cmd,*_=track(p,r,m,dumping=False,loaded=True)
    np.testing.assert_allclose(cmd,r[7:])
