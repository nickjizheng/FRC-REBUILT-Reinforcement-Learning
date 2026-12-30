"""Supervise one local sustained-collection round, starting with its running pilot.

Each block owns its output and ends with eight fixed-layout validation episodes.
A stopped process never grants permission to terminate unrelated Python jobs.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import psutil

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
TARGETS = (1760, *range(26400, 200001, 24800))
BATCH = 160


def next_target(steps):
    if steps < 0 or steps % BATCH or steps > TARGETS[-1]:
        raise ValueError(f"Invalid step counter {steps}")
    return next((end for end in TARGETS if end > steps), None)


def command(out, maps, checkpoint, steps):
    return [sys.executable, "scripts/rl/train_spatial.py", "train",
            "--stage", "sustained_collect", "--out", str(out),
            "--resume" if steps else "--init", str(checkpoint),
            "--data", str(maps), "--num-envs", "8",
            "--updates", str((next_target(steps)-steps)//BATCH),
            "--steps", "20", "--seq-len", "10", "--epochs", "2",
            "--guide-steps", "100000", "--lr", "0.00001", "--save-every", "4",
            "--seed", "7511", "--validation-seed", "8206", "--defer-usd"]


def owns(args, out):
    try:
        return (any(Path(arg).name == "train_spatial.py" for arg in args)
                and "train" in args and "sustained_collect" in args
                and Path(args[args.index("--out")+1]).resolve() == out.resolve())
    except (ValueError, IndexError):
        return False


def finished(out, target):
    log, err = (Path(str(out)+suffix).read_text(encoding="utf8", errors="replace")
                for suffix in (".log", ".err"))
    if any(term in log+err for term in ("PhysX error:", "will miss interactions",
                                         "nonfinite gradients", "Nonfinite PPO")):
        raise RuntimeError(f"Invalid physics or gradients in {out}")
    result = out/"validation.json"
    if ("SPATIAL_PASS train" not in log or "VALIDATION_PASS" not in log
            or "Traceback" in log+err or "SPATIAL_FAILED" in log or not result.is_file()):
        return False
    data = json.loads(result.read_text())
    stats = data["summary"]
    return (data["steps"] == target and data["seed"] == 8206 and stats["trials"] == 8
            and all(stats["by_layout"][key]["trials"] == 4 for key in ("official", "random")))


def checkpoint_steps(path):
    import torch
    from scripts.rl.train_spatial import contract
    torch.set_num_threads(2)
    state = torch.load(path, map_location="cpu", weights_only=True)
    tensors = [*state["policy"].values(),
               *(t for item in state["optimizer"]["state"].values()
                 for t in item.values() if isinstance(t, torch.Tensor))]
    if (not state["optimizer"]["state"] or state["contract"] != contract()
            or state["steps"] != state["updates"] * BATCH
            or not all(torch.isfinite(t).all() for t in tensors)):
        raise ValueError(f"Invalid training checkpoint {path}")
    return state["steps"]


def write_state(root, **data):
    data.update(timestamp=time.time(), supervisor=os.getpid(), target=TARGETS[-1])
    tmp = root/"state.tmp"
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(root/"state.json")
    print(json.dumps(data), flush=True)


def progress(out):
    # Windows can defer modification times until a redirected handle closes.
    files = (out/"metrics.jsonl", Path(str(out)+".log"))
    return tuple(p.stat().st_size if p.exists() else 0 for p in files)


def watch(root, out, pid):
    try:
        parent = psutil.Process(pid)
        if not owns(parent.cmdline(), out):
            raise RuntimeError("Unexpected trainer identity")
    except psutil.NoSuchProcess:
        return
    last, changed = progress(out), time.monotonic()
    while parent.is_running():
        # Allow slow startup and rendering. Only stop a hung process tree whose
        # arguments still identify the exact same run. STOP requests suppress retries.
        current = progress(out)
        if current != last:
            last, changed = current, time.monotonic()
        if time.monotonic()-changed > 600:
            family = [*parent.children(recursive=True), parent]
            matching = [p for p in family if p.is_running() and owns(p.cmdline(), out)]
            if not matching or parent not in matching:
                raise RuntimeError("Could not verify hung trainer")
            print("STALL", out, [p.pid for p in matching], flush=True)
            for p in matching:
                try:
                    p.terminate()
                except psutil.NoSuchProcess:
                    pass
            _, alive = psutil.wait_procs(matching, timeout=30)
            if alive:
                raise RuntimeError("Trainer still active after timeout")
            return True
        time.sleep(8)


def launch(root, out, maps, checkpoint, steps):
    for process in psutil.process_iter(["cmdline", "name"]):
        args = process.info["cmdline"] or []
        if ((process.info["name"] or "").lower() in ("python.exe", "pythonw.exe")
                and any(Path(a).name == "train_spatial.py" for a in args)):
            raise RuntimeError("Another spatial trainer is active")
    with Path(str(out)+".log").open("xb") as log, Path(str(out)+".err").open("xb") as err:
        process = subprocess.Popen(command(out, maps, checkpoint, steps), cwd=ROOT,
                                   stdout=log, stderr=err, stdin=subprocess.DEVNULL,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    Path(str(out)+".pid").write_text(str(process.pid))
    return process

def supervise(root, maps):
    # block_00 is the smoke run, already started with its own isolated logs.
    out, steps, checkpoint = root/"block_00", 0, root/"rehearsal/latest.pt"
    pid = int(Path(str(out)+".pid").read_text().strip())
    process = None
    failures = 0
    retries = 0
    sequence = 0
    while True:
        target = next_target(steps)
        write_state(root, status="running", block=out.name, pid=pid, resume_steps=steps,
                    block_target=target, source=str(checkpoint))
        stalled = watch(root, out, pid)
        if process is not None:
            process.wait(timeout=15)
        if (root/"STOP").exists():
            write_state(root, status="stopped", block=out.name)
            return
        complete = finished(out, target)
        saved = out/"latest.pt"
        if saved.is_file():
            count = checkpoint_steps(saved)
            if not steps < count <= target:
                raise RuntimeError("Unexpected saved step count")
            steps, checkpoint = count, saved
        if complete and steps == target:
            result = json.loads((out/"validation.json").read_text())
            with (root/"validations.jsonl").open("a") as f:
                f.write(json.dumps(dict(block=out.name, steps=steps,
                                        summary=result["summary"]))+"\n")
            failures = 0
        else:
            failures += 1
            retries += 1
            output = Path(str(out)+".log").read_text(encoding="utf8", errors="replace")
            if not stalled and "SPATIAL_FAILED" not in output:
                raise RuntimeError("Unexpected exit. Check for an intentional stop before resuming")
            if failures >= 3 or retries > 8 or steps == TARGETS[-1]:
                raise RuntimeError("Incomplete block, inspect logs before further training")
            print("RECOVERY", out.name, steps, flush=True)
        if next_target(steps) is None:
            write_state(root, status="complete", block=out.name, steps=steps, checkpoint=str(checkpoint))
            return
        if (root/"STOP").exists():
            write_state(root, status="stopped", block=out.name, steps=steps)
            return
        sequence += 1
        out = root/f"block_{sequence:02d}"
        process = launch(root, out, maps, checkpoint, steps)
        pid = process.pid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--maps", required=True, type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    # Each root owns exactly one supervisor and never overwrites a prior round.
    with (root/"supervisor.pid").open("x") as file:
        file.write(str(os.getpid()))
    try:
        supervise(root, args.maps.resolve())
    except Exception as exc:
        write_state(root, status="attention", error=str(exc))
        raise


if __name__ == "__main__":
    main()
