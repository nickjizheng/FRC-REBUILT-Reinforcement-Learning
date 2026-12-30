"""Re-run a two-field V5 PPO rollout from its input weights, recording real cameras.

The saved reference path is only compared to the new trajectory after the match.
The controller sees live observations. No ball poses, scores or actions are replayed.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.rl import overnight
from frc_rebuilt.rl.auxiliary_memory import check_commit


def prepare(args):
    src = args.source.resolve()
    dest = args.out = args.out.resolve()
    args.num_envs = 2
    meta = json.loads(src.read_text())
    rec = args.rec = meta["summary"]
    if (rec["stage"] != "match" or rec["kind"] != "train" or rec["trials"] != 2
            or rec["assisted"] or rec["pace"] != "neural_return_v5" or rec.get("shift_init")
            or rec.get("unified_trial") or rec.get("restart") or rec["ticks"] != 1599
            or meta["episodes"][0]["layout"] != "official" or src.stem != rec["label"]):
        raise ValueError("Expected a two-field, unassisted V5 training episode")
    args.reference = meta["paths"][0]
    args.weights = src.with_name(f"{int(src.stem.split('_')[0])-1:04d}_train.pt")
    cfg = json.loads((src.parent/"config.json").read_text())
    args.collector, args.navigator = Path(cfg["collector"]), Path(cfg["navigator"])
    args.seed = cfg["seed"]
    if (src.parent == dest or (dest/"config.json").exists() or (dest/"physical.json").exists()
            or (dest/"frames").exists() or (dest/"latest.pt").exists()):
        raise ValueError("Use a fresh replay directory separate from training")
    (dest/"frames").mkdir(parents=True)
    for name in ("cycle_plan.json", "USE_PHYSX_DISPATCHER", "match_repairs.json", "leave_trial.json"):
        if (src.parent/name).is_file():
            shutil.copyfile(src.parent/name, dest/name)
    if (dest/"leave_trial.json").exists():
        serial = json.loads((dest/"leave_trial.json").read_text(encoding="utf-8-sig"))["serial"]
        gate = src.parent/f"{serial:04d}_candidate.pt"
        if gate.exists() and serial < int(src.stem[:4]):
            shutil.copyfile(gate, dest/gate.name)
    manifest = dict(source=src.stem, original_goals=meta["episodes"][0]["verified"],
                    seed=rec["seed"], ticks=rec["ticks"], checkpoint=args.weights.name,
                    checkpoint_sha256=hashlib.sha256(args.weights.read_bytes()).hexdigest())
    overnight.write_json(dest/"physical.json", manifest)


class Capture:
    def __init__(self, env, out, count):
        from isaacsim.sensors.camera import Camera
        self.env, self.out = env, out
        self.camera = Camera(prim_path="/World/Spectator", name="spectator", resolution=(1152,576))
        self.camera.initialize()
        self.camera.set_focal_length(self.camera.get_horizontal_aperture()/1.23)
        self.focus = None
        self.fuel = np.lib.format.open_memmap(out/"fuel.npy", mode="w+", dtype="<f4",
                                              shape=(count, env.fuel_per_env, 3))
        self.pose = np.empty((count,7))
        self.rows = []

    def before(self, tick, slots, fields, proprio, commands):
        self.save(tick, slots[0], fields[0].path[-1])

    def after(self, *args):
        pass

    def save(self, tick, slot, row):
        from frc_rebuilt.competition_robot import camera_orientation_wxyz
        from PIL import Image
        assert row[0] == tick == len(self.rows)
        points, _ = slot.fuel.get_world_poses()
        xyz, quat = slot.controller.chassis_pose()
        self.fuel[tick] = np.asarray(points).reshape(-1,3)
        self.pose[tick] = np.r_[xyz,quat]
        if not np.isfinite(self.fuel[tick]).all():
            raise ValueError("Invalid physical FUEL sample")
        point = np.array(xyz[:2])
        if row[1] == "shoot":
            point = .55*point + .45*np.array([0.,-3.6449])
        self.focus = point if self.focus is None else .72*self.focus + .28*point
        x, y = self.focus
        eye = np.array([x+5.15,y-1.55,5.90])
        aim = np.array([x-.24,y+.15,.22])
        # Chassis and ball samples are field-local. GridCloner offsets both
        # two-field origins from zero, while the spectator is in /World.
        self.camera.set_world_pose(position=eye+self.env.env_origins[0], camera_axes="usd",
                                   orientation=camera_orientation_wxyz(aim-eye))
        # Render-only warmup. Subsequent frames use the normal step's render,
        # leaving the spectator one control step behind the robot in position.
        if not tick:
            for _ in range(5):
                self.env.sim.render()
        def read(camera):
            rgba = camera.get_rgba()
            if rgba is None or not rgba.size or not rgba[:,:,:3].any():
                raise ValueError(f"Empty frame at tick {tick} on {camera.name}")
            return Image.fromarray(np.ascontiguousarray(rgba[:,:,:3]))
        image = Image.new("RGB",(1152,738))
        spectator = read(self.camera)
        if not tick and max(b-a for a,b in spectator.getextrema()) < 20:
            raise ValueError("Spectator does not see the staged field")
        image.paste(spectator,(0,0))
        for i, name in enumerate(self.env.camera_names):
            tile = read(self.env.cameras[(0,name)]).resize((288,162),Image.Resampling.BILINEAR)
            image.paste(tile,(288*i,576))
        overnight.atomic(self.out/"frames"/f"{tick:04d}.jpg",
                         lambda f:image.save(f,format="JPEG",quality=91))
        self.rows.append(row)
        if tick % 10 == 0:
            overnight.write_json(self.out/"path.json", self.rows)


def run(args,env,progress):
    import torch
    from scripts.rl import match_diagnostic, train_recovery, unified_trial
    rec = args.rec
    if (args.contact_contract != rec["contact_contract"] or args.physics_threads != rec["physics_threads"]
            or args.physx_dispatcher != rec["physx_dispatcher"]):
        raise ValueError("Physics settings do not match")
    torch.manual_seed(args.seed)
    torch.set_num_threads(3)
    ck = torch.load(args.weights,map_location="cpu",weights_only=True)
    collector,navigator,origin = train_recovery.load_drivers(args)
    if (any(ck["origin"][k]!=origin[k] for k in ("contract","steps","return_update"))
            or ck["history"][-1]["label"] != args.weights.stem):
        raise ValueError("Checkpoint and dependencies disagree")
    collector.to("cuda")
    model = unified_trial.inference(ck["policy"]).train(True)
    actor = match_diagnostic.actor_for(model,True,bool(rec.get("turn_recovery")))
    actor.reward_capacity = rec.get("full_load")
    actor.sweep_exit = bool(rec.get("sweep_exit"))
    actor.train_conversions = actor.anticipate
    observer = Capture(env,args.out,rec["ticks"]+1)
    torch.set_rng_state(ck["rng"])
    with torch.no_grad():
        fields,stats = overnight.batch(env,collector,navigator,actor,rec["seed"],False,3,
                                      args.out,progress=progress,observer=observer)
    observer.save(stats["ticks"],env.slots[0],fields[0].path[-1])
    observer.fuel.flush()
    np.save(args.out/"chassis.npy",observer.pose)
    overnight.write_json(args.out/"path.json",observer.rows)
    first = next((i for i,(a,b) in enumerate(zip(observer.rows,args.reference,strict=True))
                  if a!=b),None)
    result = dict(official=stats["official"], first_changed_row=first, original=rec["official"],
                  seed=rec["seed"], seconds=stats["seconds"])
    overnight.write_json(args.out/"result.json",result)
    (args.out/"complete").write_text(str(len(observer.rows)))
    print("PHYSICAL_COMPLETE",json.dumps(result),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    check_commit(starting=True,assessment_fields=2)
    prepare(args)
    overnight.simulate(args,run)
