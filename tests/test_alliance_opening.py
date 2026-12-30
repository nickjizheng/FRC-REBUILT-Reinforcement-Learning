import math

import numpy as np

from frc_rebuilt.rl.alliance_opening import build


def pose(x=3.3582,y=-3.885,yaw=90,load=8,shots=0):
    s=np.zeros(22,np.float32)
    s[:4]=x/8,y/8,math.sin(math.radians(yaw)),math.cos(math.radians(yaw))
    s[8]=load/8
    s[13]=shots/20
    return s


def test_second_trip_needs_two_empty_samples_and_positive_shots():
    for d in build():
        d.phase = "shoot"
        x = [2.6, -2.6, .78][d.i]
        for t in (103, 104):
            d.command(t, pose(x,-5.6,load=0))
        assert d.phase == "shoot"
        assert d.command(105,pose(x,-5.6,load=1,shots=35))[5]>0
        d.command(106,pose(x,-5.6,load=0,shots=36))
        assert d.phase == "shoot"
        d.command(107,pose(x,-5.6,load=0,shots=36))
        assert d.phase == "exit" and d.again


def test_horn_and_empty_interlocks():
    for d in build():
        d.phase="shoot"
        assert d.command(198,pose(load=0))[5]<0
        assert d.command(199,pose(load=9))[5]>0
        b=d.command(200,pose(load=9))
        assert b[5]<0 and b[6]<0 and b[3]<0 and not b[:3].any()


def test_two_lane_reservations():
    from frc_rebuilt.rl.alliance_opening import commands
    trio = build()
    right, left, middle = trio
    right.phase = left.phase = "return"
    states=np.array([pose(1.6,-2.),pose(-.93,-.43),pose(0,-2.08)])
    assert commands(trio,58,states)[2,1]<.01
    assert not middle.released
    states[1] = pose(-1.6,-1.8)
    commands(trio,59,states)
    assert middle.released and not middle.bump_free
    middle.phase = "return"
    states[2] = pose(1.5,-2.0,load=40)
    assert commands(trio,84,states)[2,1] >= 0.
    states[0] = pose(2.72,-5.6)
    assert commands(trio,85,states)[2,1]<-.5 and middle.bump_free


def test_fold_waits_for_alignment_and_roller_clearance():
    wing=build()[0]
    wing.phase="shoot"
    s=pose(3.33,-5.25,30,0,57)
    for t in range(123,125):
        wing.command(t,s)
    assert wing.command(125,s)[1]<.1
    s[10]=.99
    a=wing.command(135,s)
    assert a[3]>0 and a[5]<0 and a[1]<.1
    assert wing.command(141,s)[4]<0


def test_normal_partial_fold_does_not_start_pickup_retry():
    wing=build()[0]
    wing.again=True
    wing.exit_tick=120
    s=pose(3.33,-5.25,90,0,55)
    s[10]=.5
    a=wing.command(131,s)
    assert a[3]<0 and a[4]<0 and a[5]<0


def test_short_home_brake_is_bounded_and_never_feeds_in_transit():
    wing=build(dict(short_home=True,bay_x=2.77,park=5.055))[0]
    wing.phase="return"
    s=pose(2.66,-5.5,-32,54)
    s[4]=1.15/4
    for t in range(89,92):
        a=wing.command(t,s)
        assert not a[:2].any() and a[5]<0 and wing.phase=="return"
    assert wing.command(92,s)[5]>0 and wing.phase=="shoot"


def test_return_sweep_faces_home_then_unwinds_once_while_driving():
    from frc_rebuilt.rl.auto_plan import preview
    p=preview(dict(auto_low=True,reverse=True,reach=.66,limit=.78,
                   inner=1.78,outer=2.47,arc_depth=.035,straight_end=-.625,
                   outside=3.205,end_angle=152,center_y=.55,center_end=94,
                   wing_scoop=248,wing_unwind=.28,middle_scoop=-42))
    for j in range(3):
        xyh=np.array(p['poses'])[:,j,:]
        returning=np.array([r[j]=="return" for r in p["phases"]])
        front=np.sin(np.deg2rad(xyh[:,2]))
        assert np.any(returning & (np.gradient(xyh[:,1])<-.03) & (front<-.30) & (xyh[:,1]>-1.5))
        ramp=returning & (xyh[:,1]<-2.7) & (xyh[:,1]>-3.6)
        assert ramp.any() and np.all(front[ramp]>.93)


def test_route_plan_and_failure_cases():
    from frc_rebuilt.rl.auto_plan import inspect_plan
    plan=inspect_plan()
    assert plan["passed"] and len(plan["scenarios"])>=9
    assert len(plan["poses"])==201 and plan["time"][-1]==20
    assert not inspect_plan({"wide":.40})["passed"]
    assert not inspect_plan({"pinch":.1,"offset":False})["passed"]


def test_tangent_sweep_turns_while_moving_and_waits_for_roof_clearance():
    a,b,c=build(dict(travel=.90,offset=True))
    for t,x,y,yaw in [(0,3.36,-3.89,90),(10,3.33,-2.56,90),(16,3.27,-1.25,120),(21,3.15,-.38,146)]:
        f=a.command(t,pose(x,y,yaw))
        assert f[1]>0 and f[6]<0
    assert f[0]<0 and f[2]>.08
    for d in (a,b):
        d.phase="shoot"
        s=pose(3.26*d.sign,-5.16,90,0,51)
        s[10]=.99
        d.command(145,s)
        wait=d.command(146,s)
        assert wait[1]<.10 and wait[4]<0
        s[10]=.02
        assert d.command(147,s)[1]>.80
    c.phase="shoot"
    s=pose(1.5,-5.6,-55,0,51)
    c.command(152,s)
    assert c.command(153,s)[1]>.8 and c.phase=="exit"


def test_centerline_uses_asymmetric_bumper_and_orientation():
    from scripts.rl.verify_alliance_opening import bumper_min_y
    q=math.sqrt(.5)
    r=bumper_min_y(np.array([[0,.4,.01]]*2),np.array([[q,0,0,q],[q,0,0,-q]]))
    np.testing.assert_allclose(r,[-.172,.112],atol=1e-6)


def test_return_loads_end_before_second_collection():
    from scripts.rl.verify_alliance_opening import return_loads
    a=np.zeros((6,3),dtype=[("phase","U10"),("chassis_xyz","f4",(3,)),("load","i4")])
    a["chassis_xyz"][:,:,0]=np.array([3.,.81,1.25,1.4,1.52,.2])[:,None]*[1,-1,0]
    a["chassis_xyz"][:,:,1]=np.array([-3.9,.2,.6,-2.2,-2.6,.9])[:,None]
    a["phase"][1:5]="return"
    a["phase"][:,1]="collect"
    a["load"][:]=np.array([8,45,51,53,52,4])[:,None]
    right,left,center=return_loads(a)
    assert right==dict(turn_tick=1,approach_tick=4,turn_load=45,approach_load=52)
    assert left is None
    assert center==dict(turn_tick=2,approach_tick=4,turn_load=51,approach_load=52)


def test_auto_low_arc_and_speed_rescaling():
    from frc_rebuilt.rl.alliance_opening import AutoLow
    low=AutoLow({})
    assert low.update(3.365,-3.87)==(0.,2.8,90)
    for x,y in [(3.365,-2.57),(2.565,-.80),(2.525,-.67)]:
        dx,dy,yaw=low.update(x,y)
        assert low.index==1 and yaw==180
        assert math.isclose(math.hypot(dx,dy),2.8)
    dx,dy,yaw=low.update(2.365,-.8+.4*math.sin(math.radians(60)))
    assert low.index==2 and math.isclose(math.hypot(dx,dy),1.4)
    dx,dy,yaw=low.update(1.465,0.)
    assert low.index==3 and math.isclose(math.hypot(dx,dy),2.)
    assert math.isclose(yaw,180.)
    assert low.update(1.465-.8,-.80) is not None
    assert low.update(1.465-.8*math.cos(math.radians(40)), -.8-.8*math.sin(math.radians(40))) is None


def test_8011_single_robot_placement_does_not_clear_three_robot_check():
    from frc_rebuilt.rl.auto_plan import inspect_plan
    assert not inspect_plan({"auto_low":True, "reverse":False})["passed"]


def test_8011_practice_relaxes_only_the_centerline():
    import json
    from pathlib import Path
    from frc_rebuilt.rl.auto_plan import inspect_plan
    routes = Path(__file__).resolve().parents[1]/"scripts"/"rl"/"routes"
    for filename in ("8011_wide.json", "8011_unopposed.json", "8011_early_unwind.json",
                     "8011_short_home.json"):
        cfg = json.loads((routes/filename).read_bytes())
        plan = inspect_plan(cfg)
        assert plan["unopposed"] and plan["passed"]
        assert all(r["gap_m"] >= .08 and min(r["field_gap_m"].values()) > 0.
                   for r in plan["scenarios"].values())
        assert np.min(np.max(np.asarray(plan["poses"])[:100,:,1],axis=0)) > .5
    assert not inspect_plan(dict(cfg,unopposed=False))["passed"]
    assert not inspect_plan(dict(cfg,outside=4.20))["passed"]
    assert not inspect_plan(dict(cfg,guard=0.,inner=.60))["passed"]
