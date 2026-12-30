"""Build an evaluation-only copy with a 20% smaller residual on the leave decision."""
import argparse
import hashlib
from pathlib import Path
import torch

from frc_rebuilt.rl.team_ppo import TeamPolicy
from frc_rebuilt.rl.team_play import WIDTH


def candidate(policy):
    result = {k:v.clone() for k,v in policy.items()}
    for key, shape in (("options.weight",(3,64)), ("options.bias",(3,))):
        if key not in policy or policy[key].shape != shape or not torch.isfinite(policy[key]).all():
            raise ValueError("Unexpected team option tensor")
        result[key][1].mul_(.8)
    return result


def build(source, dest, digest):
    import io
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=digest:
        raise ValueError("Checkpoint digest mismatch")
    packet = torch.load(io.BytesIO(raw),map_location="cpu",weights_only=True)
    if packet.get("evaluation_only") or packet["result"].get("rollout_only"):
        raise ValueError("Use an original team checkpoint")
    packet["policy"] = candidate(packet["policy"])
    TeamPolicy(WIDTH).load_state_dict(packet["policy"],strict=True)
    packet["evaluation_only"] = dict(parent_sha256=digest, leave_residual_scale=.8)
    with dest.open("xb") as stream:
        torch.save(packet,stream)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("dest",type=Path)
    parser.add_argument("--sha256",required=True)
    args = parser.parse_args()
    build(args.source,args.dest,args.sha256.lower())
