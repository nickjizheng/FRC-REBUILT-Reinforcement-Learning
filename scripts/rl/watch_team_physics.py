"""Attach to one local team run and retry a rejected physics rollout at most twice."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from frc_rebuilt.rl.auxiliary_memory import available_commit_mib


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").digest()


def confirmed_depth_loss(error, message, index):
    """Retry the full match only after the existing camera retries failed."""
    match = re.fullmatch(
        rb"frc_rebuilt\.rl\.camera\.EmptyDepthFrameError: No usable depth for "
        rb"([012]):(intake|shooter|navigation|right) at stride 4, finite=0/230400, in_range=0",
        message)
    log = error.with_suffix(".log")
    if not match or not log.is_file():
        return False
    with log.open("rb") as stream:
        stream.seek(max(0, log.stat().st_size-131072))
        lines = stream.read().splitlines()
    # A new programmed opening can fail before its first team-policy tick.
    # Require the latest progress marker, regardless of who owned the drive.
    prefixes = (b"TEAM_TICK ", b"TEAM_AUTO ")
    tick = next((i for i in reversed(range(len(lines))) if lines[i].startswith(prefixes)), None)
    if tick is None or lines[tick].split(maxsplit=2)[1:2] != [str(index).encode()]:
        return False
    last = next((line for line in reversed(lines[tick+1:]) if line.startswith(b"SURROUND_DEPTH_CONTEXT ")), None)
    if last is None:
        return False
    try:
        row = json.loads(last.split(b" ", 1)[1])
    except (ValueError, UnicodeError):
        return False
    return (isinstance(row, dict) and row.get("attempt")==4 and row.get("slot")==int(match[1])
            and row.get("camera")==match[2].decode() and row.get("positive_inf")==230400)


def resume_index(run, error, parent=None, *, allow_memory_stop=False, allow_depth_retry=False):
    """Require a known rollout rejection and the last complete checkpoint."""
    if (run/"complete.json").exists() or (run/"STOP").exists():
        return None
    if not error.is_file():
        return None
    with error.open("rb") as stream:
        stream.seek(max(0, error.stat().st_size-8192))
        last = stream.read().rstrip().splitlines()
    if not last:
        return None
    message = last[-1]
    # Only the night supervisor gates the new worker on a full free slot.
    # Exclude startup checks, unrecognised OOMs and unrelated exceptions.
    memory_stop = re.fullmatch(
        rb"RuntimeError: Stopping optional simulator to protect training\. "
        rb"Windows commit available ([0-9]{1,4}) MiB, need 1536 MiB\.", message)
    retry_memory = allow_memory_stop and memory_stop and int(memory_stop[1]) < 1536
    rejected = (message.startswith(b"RuntimeError: Rejected simulator step seed=")
                and b"'unhealthy'" in message and message.endswith(b"nonfinite_rewards=[]"))
    depth_loss = allow_depth_retry and message.startswith(b"frc_rebuilt.rl.camera.EmptyDepthFrameError:")
    if not rejected and not retry_memory and not depth_loss and not message.startswith((b"RuntimeError: Abnormal chassis height slot=",
                                               b"RuntimeError: FUEL floor breach: slot=")):
        return None
    index = int(json.loads((run/"progress.json").read_bytes())["index"])
    if depth_loss and not confirmed_depth_loss(error, message, index):
        return None
    before = run/f"{index-1:04}_team.pt"
    if (index < 1 or (run/f"{index:04}_team.pt").exists() or
            (run/f"{index:04}_result.json").exists()):
        return None
    if parent and not before.exists() and not (run/"latest_team.pt").exists():
        config = json.loads((run/"team_config.json").read_bytes())
        if parent.name == before.name and digest(parent).hex() == config.get("parent_sha256"):
            return index
        return None
    if (not before.is_file() or not (run/"latest_team.pt").is_file()
            or digest(before) != digest(run/"latest_team.pt")):
        return None
    return index


def is_target(args, run):
    if "--out" not in args or len(args)<=args.index("--out")+1:
        return False
    return (any(a.replace("\\","/") == "scripts/rl/train_team.py" for a in args)
            and Path(args[args.index("--out")+1]).resolve()==run)


def watch(run, pid, err):
    import psutil
    proc = psutil.Process(pid)
    args = proc.cmdline()
    if (Path(proc.cwd()).resolve()!=ROOT or Path(args[0]).resolve()!=Path(sys.executable).resolve()
            or not is_target(args,run) or err.parent!=run):
        raise ValueError("Expected the local team trainer for this directory")
    print("WATCHING",pid,run,flush=True)
    parent = Path(args[args.index("--init-from")+1]) if "--init-from" in args else None
    for attempt in range(3):
        proc.wait()
        if attempt >= 2:
            break
        index = resume_index(run,err,parent)
        if index is None:
            break
        for _ in range(60):
            if (run/"STOP").exists():
                return
            time.sleep(5)
            free = available_commit_mib()
            if free is None or free>=14720:
                break
        else:
            print("Insufficient memory for restart",flush=True)
            return
        if any(is_target(p.info.get("cmdline") or [],run)
               for p in psutil.process_iter(["cmdline"])):
            print("Trainer already running",flush=True)
            break
        if resume_index(run,err,parent)!=index:
            break
        prefix = f"retry_{index:04}_{datetime.now():%Y%m%d_%H%M%S}"
        err = run/(prefix+".err")
        with err.open("xb") as stderr, (run/(prefix+".log")).open("xb") as stdout:
            proc = subprocess.Popen(args, cwd=ROOT, stdin=subprocess.DEVNULL,
                                    stdout=stdout, stderr=stderr, creationflags=subprocess.CREATE_NO_WINDOW)
        print("RETRY",index,attempt+1,proc.pid,prefix,flush=True)
    print("WATCH_FINISHED",run,flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--pid",type=int,required=True)
    p.add_argument("--err",type=Path,required=True)
    a=p.parse_args()
    import msvcrt
    with (a.run/"physics_watch.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        watch(a.run.resolve(),a.pid,a.err.resolve())
