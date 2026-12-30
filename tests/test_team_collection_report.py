import numpy as np
import pytest
from scripts.rl.team_collection_report import collect,summary,endgame,route_table,choice_table


@pytest.mark.parametrize("pause",[0,30])
def test_crossing_type_late_rate_and_censored_pickup(pause):
    f=np.zeros((1600+pause,3),dtype=[("phase","U10"),("load","u2"),("chassis_xyz","f4",(3,))])
    rows=f[pause:]
    rows["phase"][:]="shoot"
    rows["phase"][190:240,0]="exit"  # already in progress at handoff
    rows["phase"][240:275,0]="collect"
    rows["phase"][560:600,1]="exit"
    rows["phase"][600:715,1]="collect"
    rows["chassis_xyz"][600:615,1]=[-3.35,-2.5,0.]
    rows["load"][625:710,1]=19
    rows["load"][710:,1]=18
    rows["phase"][1100:1130,2]="exit"
    rows["phase"][1130:1160,2]="collect"
    rows["load"][1140:1161,2]=4
    rows["phase"][1550:1580,0]="exit"
    rows["phase"][1580:,0]="collect"
    rows["phase"][1550:,1]="exit"
    measures,exits=collect(f,pause)
    assert measures==[(11.5,18,1.5),(4.9,4,0.)]
    assert summary(exits,"trench")=="1 / 4.0 / 19.0"
    assert summary(exits,"bump")=="2 / 3.0 / 4.0"
    assert exits.count(("unfinished",None,None))==1


@pytest.mark.parametrize("pause",[0,30])
def test_last_fifteen_seconds_count_new_departures_and_physical_inventory(pause):
    frames=np.zeros((1600+pause,3),dtype=[("phase","U10"),("load","u2"),("goals","u2")])
    rows=frames[pause:]
    rows["phase"][1449:1460,0]="exit"
    rows["phase"][1450:1480,1]="exit"
    rows["phase"][-1,2]="exit"
    rows["goals"][1449:,0]=34
    rows["goals"][1450:,1]=4
    rows["goals"][-1,1]=6
    rows["load"][-1]=[46,22,0]
    assert endgame(frames,pause)==(2,6,68)
    with pytest.raises(ValueError):
        endgame(frames[:-1],pause)


@pytest.mark.parametrize("pause",[0,30])
def test_side_departures_include_travel_and_keep_censored_exits_visible(pause):
    frames=np.zeros((1600+pause,3),dtype=[("phase","U10"),("load","u2"),("chassis_xyz","f4",(3,))])
    rows=frames[pause:]
    rows["phase"][:]="shoot"
    rows["phase"][600:645,0]="exit"
    rows["chassis_xyz"][600,0,0]=-3.05
    rows["chassis_xyz"][645,0,0]=-3.32
    rows["phase"][645:765,0]="collect"
    rows["load"][690:730,0]=13
    rows["load"][730:766,0]=23
    rows["phase"][1400:1550,1]="exit"
    rows["chassis_xyz"][1400,1,0]=3.
    rows["phase"][1550:,1]="collect"
    rows["load"][1560:,1]=14
    rows["phase"][1380:,2]="exit"
    rows["phase"][1401:1440,0]="exit"  # below 20 seconds to go
    rows["phase"][1440:,0]="collect"
    segments=[]
    _,exits=collect(frames,pause,segments)
    assert len(exits)==4
    assert segments==[("Side","trench",4.5,13,23),("Side","bump",15.,0,None),
                      ("Inside","unfinished",None,None,None)]
    lines=route_table({"PPO":segments,"Eval":[]})
    assert "| PPO | Side | Trench | 1 | 4.5 | 13.0 | 23.0 (1) |" in lines
    assert "| PPO | Side | BUMP | 1 | 15.0 | 0.0 | – |" in lines
    assert "| PPO | Inside | Unfinished | 1 | – | – | – |" in lines


def test_departure_gain_stops_before_scoring():
    f=np.zeros((1600,3),dtype=[("phase","U10"),("load","u2"),("chassis_xyz","f4",(3,))])
    f["phase"][300:331,0]="exit"
    f["phase"][331:353,0]="collect"
    f["phase"][353:,0]="return"
    f["load"][300:330,0]=1
    f["load"][350:354,0]=8
    trips=[]
    collect(f,0,trips)
    assert trips==[("Inside","bump",3.1,7,8)]


def test_keep_a_fallback_with_the_trench_choice_and_separate_missing_offers():
    f=np.zeros((1630,3),dtype=[("phase","U10"),("load","u2"),("chassis_xyz","f4",(3,))])
    f["phase"][430:495]="exit"
    f["phase"][495:645]="collect"
    f["chassis_xyz"][430,:,0]=[3.1,-3.1,2.95]
    f["chassis_xyz"][495,:,0]=[1.52,-1.52,1.52]
    f["load"][530:645]=[10,15,20]
    paths=[{"events":[{"kind":"exit_choice","t":401,"trench":True},
                      {"kind":"exit_fallback","t":411}]},
           {"events":[{"kind":"exit_choice","t":400,"trench":False}]},
           {"events":[{"kind":"exit_choice","t":390,"trench":True}]}]
    starts=[]
    collect(f,30,[],paths,starts)
    assert starts==[("trench","bump",6.5,10),("bump","bump",6.5,15)]
    lines=choice_table({"PPO":starts})
    assert "| PPO | Trench | 1 | 0 | 1 | 0 | 6.50 | 10.0 |" in lines
    assert "| PPO | BUMP | 1 | 0 | 1 | 0 | 6.50 | 15.0 |" in lines
