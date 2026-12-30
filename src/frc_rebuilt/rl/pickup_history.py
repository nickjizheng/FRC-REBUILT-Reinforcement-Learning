"""Causal features shared by the pickup windows and the live departure actor."""
import math


def pickup_features(loads, past, x, y):
    """Current reading is included in loads. Past ends at the previous tick."""
    count = loads[-1]
    idle = 0
    for i in range(len(loads)-1,0,-1):
        if loads[i] > loads[i-1]:
            break
        idle += 1
    distance = 0.
    if len(loads)>1:
        old = past[-min(len(loads)-1,10)]
        distance = math.hypot(x-old[2],y-old[3])
    return (count/64., (count-loads[max(0,len(loads)-21)])/32.,
            idle/(idle+10.), distance/2., (count-loads[max(0,len(loads)-6)])/16.)
