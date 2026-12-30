"""Small trainable attention residual for the full-match collection actor."""
import torch
from torch import nn


class PileAttention(nn.Module):
    """Summarize camera support in robot coordinates, then predict field corrections.

    Initial preferences favour compact patches, short trips and an aligned
    intake. PPO can change all three and can independently ignore the result
    in either actor. No point goal, simulator FUEL coordinates or load target.
    """
    def __init__(self):
        super().__init__()
        self.rank = nn.Parameter(torch.tensor([3.2, .65, -.35]))
        # Tie the two translation axes so controls rotate with field yaw.
        self.motion = nn.Parameter(torch.tensor([.9, 2.1, -1., 2., -1.2]))
        self.timing = nn.Parameter(torch.tensor([-2.2, -.55]))

    def attention(self, sectors):
        mass, front, left, distance = sectors.unbind(-1)
        logits = (self.rank[0] * torch.log1p(mass) + self.rank[1] * front
                  + self.rank[2] * distance)
        # Softmax over supported views only. A blank frame has zero signal.
        weights = logits.masked_fill(mass <= 0, -1.e4).softmax(-1)
        weights = weights * (mass / (mass + 3.))
        return ((weights * front).sum(-1), (weights * left).sum(-1),
                weights.sum(-1))

    def leave_delta(self, state, strength):
        # Soften the incentive to leave in the middle of productive pickup.
        # Idle, near-full and late-match decisions stay close to the parent.
        gain = state[...,12].clamp(0., 1.5)
        room = ((1. - state[...,8]) * 2.).clamp(0., 1.)
        time = ((1. - state[...,24]) * 10.).clamp(0., 1.)
        moving = (1. - state[...,10].clamp(0., 1.))**2
        return (self.timing[0]*gain + self.timing[1]*strength*moving) * room * time

    def forward(self, state, kind):
        sectors = state[...,32:].unflatten(-1, (16,4))
        front, left, strength = self.attention(sectors)
        if kind == "leave":
            return self.leave_delta(state,strength).unsqueeze(-1)
        sine, cosine = state[...,3], state[...,4]
        # Keep the intake pointed at the patch without saturating both drive
        # axes on the forward component of a diagonal field heading.
        f, l = self.motion[0]*front, self.motion[1]*left
        xy = torch.stack((cosine*f - sine*l, sine*f + cosine*l), -1)
        yaw = self.motion[3]*left + self.motion[4]*strength*state[...,11]
        shift = xy + self.motion[2]*strength.unsqueeze(-1)*state[...,9:11]
        return torch.cat((shift, yaw.unsqueeze(-1)), -1)


@torch.no_grad()
def pile_stats(state, kinds):
    rows = state[[i for i,k in enumerate(kinds) if k == "collect"]]
    peak = rows[:,32::4].amax(dim=-1)
    return dict(collect=len(rows), visible=int((peak > 0).sum()),
                mean_peak=float(peak.mean()) if len(rows) else 0.)
