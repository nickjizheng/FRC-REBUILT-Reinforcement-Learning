"""Watch a frozen spatial PPO checkpoint in a separate one-field Isaac Sim GUI."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.rl.train_spatial import contract, environment_config, load
from frc_rebuilt.rl.auxiliary_memory import check_commit


def camera_tiles(rgb):
    """Downsample the exact images used for fusion. No new render products."""
    if rgb.shape != (4, 360, 640, 3) or rgb.dtype != np.uint8:
        raise ValueError(f"Unexpected camera format {rgb.shape} {rgb.dtype}")
    rgba = np.empty((4, 180, 320, 4), np.uint8)
    rgba[..., :3] = rgb[:, ::2, ::2]
    rgba[..., 3] = 255
    return rgba


def camera_health(names, cameras, rgb):
    """Sample existing camera buffers without rendering or advancing physics."""
    result = {}
    for i, name in enumerate(names):
        frame = cameras[0, name].get_current_frame()
        depth = np.asarray(frame["distance_to_image_plane"])[::8, ::8]
        pixels = rgb[i, ::8, ::8]
        result[name] = {
            "depth_pct": round(float((np.isfinite(depth) & (depth > 0)).mean()) * 100, 1),
            "mean_rgb": round(float(pixels.mean()), 2),
        }
    return result


def reset_case(env, case, seed):
    """Keep the original reset distribution, selecting random then official."""
    official = bool(case % 2)
    env.cfg.balanced_collection_layouts = official
    env.rng = np.random.default_rng([seed, 7, case])
    for _ in range(32):
        obs = env.reset_slots([0])
        if env.slots[0].cycle_v2_stats["fuel_layout"] == ("official" if official else "random"):
            return obs
    raise RuntimeError("Could not select the requested reset")


def run(app, args):
    import torch
    from frc_rebuilt.rl.spatial_model import SpatialPolicy
    from frc_rebuilt.rl.spatial_ppo import choose, History, inputs
    from frc_rebuilt.rl.vec_env import VecCompetitionEnv

    class ViewerEnv(VecCompetitionEnv):
        camera_tick = 0

        def _build_cameras(self):
            # Let Kit publish the newly loaded stage to the renderer before
            # attaching the RGB-D products. Keep the normal frame checks.
            for _ in range(8):
                self.sim.render()
            super()._build_cameras()

        def _read_surround(self, n):
            rgb, features = super()._read_surround(n)
            self.images = rgb[0]
            if self.camera_tick % 20 == 0:
                health = camera_health(self.camera_names, self.cameras, self.images)
                print("VIEW_CAMERA_HEALTH", json.dumps(health), flush=True)
            self.camera_tick += 1
            return rgb, features

    torch.set_num_threads(3)
    print("VIEW_INFERENCE", torch.__version__, "cpu", flush=True)
    check_commit()
    model = SpatialPolicy()
    load(args.checkpoint, model, None, contract())
    model.eval()
    cfg = environment_config("sustained_collect", args.seed, 1)
    cfg.defer_usd = True
    env = ViewerEnv(cfg)
    try:
        panel = Panel(env)
        case = 0
        slot = env.slots[0]
        while app.is_running() and not panel.exit and not (args.out/"STOP").exists():
            obs = reset_case(env, case, args.seed)
            history = None
            panel.command = None
            layout = slot.cycle_v2_stats["fuel_layout"]
            panel.view(obs, force=True)
            trace = []
            print("POLICY_VIEW_READY", case, layout, env.camera_names, flush=True)
            while app.is_running() and not panel.exit and not (args.out/"STOP").exists():
                check_commit()
                if panel.command is not None:
                    case = max(0, case + panel.command)
                    break
                if panel.paused:
                    panel.root.update()
                    time.sleep(.055)
                    continue
                state = obs["proprio"][0]
                stats = slot.cycle_v2_stats
                panel.view(obs)
                panel.update(case, layout, slot.clock_s, stats, env.images)
                if panel.paused or panel.command is not None or panel.exit:
                    continue
                frames, proprio = inputs(obs, "cpu")
                row, actions = choose(model, frames, proprio, history, explore=False)
                trace.append([round(slot.clock_s, 2), *[round(float(t)*8, 3) for t in state[:2]],
                              int(stats["new_held"]), actions[0, :3].tolist()])
                if len(trace) % 20 == 1:
                    print("VIEW_TICK", case, trace[-1][:4], flush=True)
                obs, _, done, info = env.step(actions)
                if info["unhealthy"]:
                    raise RuntimeError("Unhealthy viewer field")
                if done[0]:
                    event = info["episode_stats"][0]
                    panel.previous = f'Last   {layout}   +{event["new_held"]}'
                    with (args.out / "episodes.jsonl").open("a") as f:
                        f.write(json.dumps(dict(case=case, layout=layout, path=trace,
                                                terminal=event), allow_nan=False)+"\n")
                    print("VIEW_DONE", case, layout, event["new_held"], flush=True)
                    case += 1
                    break
                history = History(row.memory, proprio, torch.as_tensor(done, dtype=torch.bool))
    finally:
        env.close()


def main():
    from importlib.metadata import version

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=9216)
    args = p.parse_args()
    check_commit(starting=True, viewer_torch=version("torch"))
    args.out.mkdir(exist_ok=True, parents=True)
    os.environ["FRC_FIELD"] = "official"
    sys.argv = sys.argv[:1]
    from frc_rebuilt.rl.camera import CAMERA_KIT_ARGS
    from isaacsim import SimulationApp

    # Only the hidden Kit viewport shrinks. The spectator and all four
    # RGB-D render products keep their independent native resolutions.
    app = SimulationApp(dict(headless=True, multi_gpu=False, width=640, height=360,
                             extra_args=list(CAMERA_KIT_ARGS)))
    try:
        run(app, args)
    except Exception:
        import traceback
        traceback.print_exc()
        print("VIEW_FAILED", flush=True)
        raise
    finally:
        app.close()

class Panel:
    """The spectator camera never enters the observation or policy state."""
    def __init__(self, env):
        import tkinter as tk
        from PIL import Image, ImageTk
        from isaacsim.sensors.camera import Camera
        self.Image, self.ImageTk = Image, ImageTk
        self.env = env
        self.exit = self.paused = False
        self.command = None
        self.follow = True
        self.previous = ""
        self.focus = None
        self.camera = Camera(prim_path="/World/Spectator", name="spectator", resolution=(1152, 576))
        self.camera.initialize()
        self.camera.set_focal_length(self.camera.get_horizontal_aperture() / 1.23)
        self.root = tk.Tk()
        self.root.title("FRC   /   Isaac Sim    •    Spatial PPO")
        self.root.configure(bg="#0f1822")
        self.root.protocol("WM_DELETE_WINDOW", self.quit)
        self.root.resizable(False, False)
        bar = tk.Frame(self.root, bg="#0f1822", height=50, width=1152)
        bar.pack(fill="x", padx=6)
        bar.pack_propagate(False)
        def label(text, color):
            item = tk.Label(bar, bg="#0f1822", fg=color, font=("Segoe UI",-18,"bold"), text=text)
            item.pack(side="left", padx=8)
            return item
        self.title = label("PPO     Preparing field", "#ffd277")
        self.count = label(" ", "#ffffff")
        for text, callback in (("Exit",self.quit),("Change view",self.change_view),
                               ("Next field",lambda:self.request(1)),("Repeat",lambda:self.request(0)),
                               ("Pause",self.pause)):
            button = tk.Button(bar, text=text, command=callback, fg="white", bg="#293c4f",
                               activebackground="#41596b",activeforeground="white",relief="flat",
                               bd=0, padx=10,pady=4,cursor="hand2", font=("Segoe UI",-17))
            button.pack(side="right", padx=3)
            if text == "Pause":
                self.pause_button = button
        self.field = tk.Label(self.root, bg="#161f28", bd=0)
        self.field.pack()
        strip = tk.Frame(self.root,bg="#0f1822")
        strip.pack()
        self.feeds = []
        for name in ("INTAKE   /   FRONT", "SHOOTER   /   REAR", "NAVIGATION   /   LEFT", "RIGHT"):
            col = tk.Frame(strip,bg="#0f1822")
            col.pack(side="left",padx=1)
            tk.Label(col, text=name, fg="#d6e2ed", bg="#0f1822",font=("Segoe UI",9,"bold")).pack(pady=2)
            feed = tk.Label(col, bg="#0f1822",bd=0)
            feed.pack()
            self.feeds.append(feed)
        self.root.update()
        self.root.lift()
        self.root.bind("<space>",lambda _:self.pause())
        self.root.bind("<Right>",lambda _:self.request(1))
        self.root.bind("<r>",lambda _:self.request(0))
        self.root.bind("<v>",lambda _:self.change_view())

    def request(self, n):
        self.command = n
        self.paused = False
        self.pause_button.config(text="Pause")

    def pause(self):
        self.paused = not self.paused
        self.pause_button.config(text="Resume" if self.paused else "Pause")

    def change_view(self):
        self.follow = not self.follow
        self.focus = None

    def quit(self):
        self.exit = True

    def view(self, obs, force=False):
        from frc_rebuilt.competition_robot import camera_orientation_wxyz
        if self.follow:
            xy = obs["proprio"][0,:2] * 8
            if force or self.focus is None:
                self.focus = xy.copy()
            self.focus = .55*self.focus + .45*xy
            x,y = self.focus
            eye, aim = [x+5.9,y-1.5,6.35], [x-.45,y+.55,.14]
        else:
            if self.focus is not None and not force:
                return
            self.focus = np.zeros(2)
            eye, aim = [3.5,0.,14.2], [0.,0.,0.]
        self.camera.set_world_pose(position=np.array(eye),camera_axes="usd",
                                   orientation=camera_orientation_wxyz(np.subtract(aim,eye)))
        if force:
            for _ in range(3):
                self.env.sim.render()

    def show(self, widget, pixels, size=None):
        image = self.Image.fromarray(pixels)
        if size is not None:
            image = image.resize(size, self.Image.Resampling.BILINEAR)
        widget.frame = self.ImageTk.PhotoImage(image)
        widget.configure(image=widget.frame)

    def update(self, case, layout, seconds, stats, rgb):
        self.title.configure(text=f"PPO  {case+1:02d}   {layout.upper()}   {seconds:04.1f} / 20 s")
        self.count.configure(text=f'+{stats["new_held"]} new    {self.previous}')
        field = self.camera.get_rgba()
        if field is not None and field.size:
            self.show(self.field, field[:,:,:3])
        for label, tile in zip(self.feeds, camera_tiles(rgb)):
            self.show(label, tile, (286,161))
        self.root.update()


if __name__ == "__main__":
    main()
