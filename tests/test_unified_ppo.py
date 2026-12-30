"""CPU-only end-to-end checks for the single recurrent match learner."""
from types import SimpleNamespace as S
import copy
import json
import numpy as np
import pytest
import torch

from frc_rebuilt.rl.spatial_model import SpatialPolicy
from frc_rebuilt.rl.score_ppo import CollectionScorePolicy
from frc_rebuilt.rl.unified_model import UnifiedPolicy
from frc_rebuilt.rl.unified_ppo import MatchActor, update
from scripts.rl.overnight import Driver, COLLECTION, PARK


def make():
    torch.manual_seed(42)
    return UnifiedPolicy(SpatialPolicy(), CollectionScorePolicy())


def sequence(model, length=9):
    actor = MatchActor(model, True, unroll=4)
    rows = [[], []]
    for t in range(length):
        frames = torch.randint(0, 255, (2, 5, 160, 160), dtype=torch.uint8)
        frames[:, 4] = 255
        state = torch.zeros(2, 30)
        state[:,3] = 1
        state[:,22] = 1
        state[:,0] = t*.005
        actor.observe(frames, state, t)
        if t in (1,2,4):   # intervening frames matter even without a PPO action
            continue
        for i in range(2):
            v = np.zeros(32, np.float32)
            v[4] = 1.
            for k in (("opening",),(),(),("intent","leave","return"),(),
                      ("escape",),("fire","turn_early"),("outbound",),("collect",))[t]:
                a,s = actor.decide(v,k,i,t)
                assert s.slot==i and s.tick==t and s.kind==k
                assert torch.isfinite(s.logp)
                rows[i].append((s, float((t+1)*(i+1)), 1))
    return actor,rows


def test_full_replay_two_slots_held_commands_same_tick_and_partial_chunk():
    m = make()
    opt = torch.optim.Adam(m.parameters(), lr=1.e-5)
    actor,rows = sequence(m)
    stats = update(actor,opt,rows,epochs=1,batch_chunks=2)
    assert stats["unified"]["frames"]==18
    assert stats["unified"]["first_ratio_max_error"]<.001
    assert stats["samples"]==18
    assert stats["counts"]["leave"]==2 and stats["counts"]["return"]==2
    assert stats["clipped"]==0
    assert all(stats["unified"]["parameter_delta"][k]>0 for k in
               ("encoder","recurrent","scene","density","fusion","drive","legacy","shared"))
    assert int(opt.state[m.spatial.encoder[0][0].weight]["step"])==1
    json.dumps(stats,allow_nan=False)


def test_mismatched_slot_and_late_frame_rejected():
    m = make()
    actor,rows = sequence(m)
    opt = torch.optim.Adam(m.parameters())
    with pytest.raises(ValueError):
        update(actor,opt,rows[::-1],epochs=1)
    with pytest.raises(ValueError):
        actor.decide(np.zeros(32,np.float32),"leave",0,0)
    with pytest.raises(ValueError):
        actor.observe(torch.empty(0),torch.empty(0),12)


def test_evaluation_uses_same_memory_without_saving_replay():
    model = make().eval()
    frame = torch.randint(0,255,(2,5,160,160),dtype=torch.uint8)
    frame[:,4]=255
    state = torch.zeros(2,30)
    state[:,3] = state[:,22] = 1
    actor = MatchActor(model, False)
    first = actor.observe(frame, state, 0)
    second = actor.observe(frame, state, 1)
    assert not actor.frames and not actor.starts
    clone = MatchActor(model,False)
    np.testing.assert_array_equal(first,clone.observe(frame,state,0))
    assert not np.array_equal(first[:,:3], second[:,:3])


def test_unified_driver_has_direct_collection_and_exit_authority():
    calls = []
    class Controller:
        unified = True
        def decide(self,v,k,slot,tick):
            calls.append((k,slot,tick))
            return np.array([.95,-.85,.7],np.float32), None
    actor = Controller()
    d = Driver(S(controller=S(magazine=[])),actor,0,"official",False,99,COLLECTION)
    x = np.zeros(30,np.float32)
    x[3] = 1
    image = np.zeros((5,160,160),np.float32)
    for i,(kind,phase) in enumerate([("outbound","exit"),("collect","collect"),("outbound","exit")]):
        d.handoffs = int(i==2)
        d.enter(phase,i)
        base = PARK.copy()
        base[:3] = [-.85,.6,.2]
        base[3] = 1. if i==1 else -1.
        cmd = d.drive(kind,x,base,image,i)
        np.testing.assert_allclose(cmd[:3],[.95,-.85,.7])
        np.testing.assert_array_equal(cmd[3:],base[3:])
    assert [k for k,*_ in calls]==["opening","collect","outbound"]
