"""Audit the public Stage E demonstration on CPU or render the original poses in Isaac."""
from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from scripts.rl.stage_e import verify_file
from frc_rebuilt.rl.team_timing import AUTO_TICKS, HZ, PAUSE_TICKS, active_tick, frame_count

DATA = ROOT / "results/stage_e"
VIDEO = ROOT / "docs/media/stage-e/FRC-729.mp4"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_scores(info, ledger, rows):
    """Reconcile independent sensor triggers, custody credits and on-screen counters."""
    n = frame_count(PAUSE_TICKS)
    require(len(rows) == n, "Missing pose timestamps")
    deltas = np.zeros((n, 3), dtype=int)
    credited = set()
    for tick, robot, ids in ledger["goals"]:
        require(0 < tick < n and 0 <= robot < 3, "Invalid score coordinates")
        for ball in ids:
            require(0 <= ball < info["fuel"] and (tick, ball) not in credited,
                    "Duplicate or invalid FUEL credit")
            credited.add((tick, ball))
            deltas[tick, robot] += 1
    triggers = ledger["sensor_events"]
    require(len(triggers) == len(credited) and set(map(tuple, triggers)) == credited,
            "HUB triggers and credited FUEL differ")
    totals = deltas.cumsum(axis=0)
    for t, row in enumerate(rows):
        require(t == int(row["frame"]) and active_tick(t, PAUSE_TICKS) == int(row["clock_tick"]),
                f"Clock mismatch at frame {t}")
        require(totals[t].tolist() == [int(row[f"robot{k}_goals"]) for k in (1, 2, 3)]
                and int(row["score"]) == totals[t].sum(), f"Score mismatch at frame {t}")
    auto = totals[AUTO_TICKS+PAUSE_TICKS].sum()
    require(totals[-1].tolist() == info["per_robot"] and len(credited) == info["score"]
            and auto == info["auto"] and len(credited)-auto == info["teleop"], "Incorrect final score")
    require(info["capture_hz"] == HZ and n == info["video"]["source_samples"]
            and n/HZ == info["video"]["seconds"] == info["elapsed_s"] + info["pause_s"]
            and info["video"]["frames"] == n*info["video"]["fps"]//HZ, "Video duration mismatch")
    return totals


def scores():
    info = json.loads((DATA / "match_729.json").read_bytes())
    ledger = json.loads((DATA / "hub_729.json").read_bytes())
    with (DATA / info["recording"]).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    verify_scores(info, ledger, rows)
    cameras = info["vision_replay"]
    require(cameras["robot"] in range(1, info["robots"] + 1)
            and cameras["cameras"] == info["cameras_per_robot"] == 4
            and cameras["frames"] == len(rows)
            and cameras["seconds"] == info["video"]["seconds"]
            and cameras["fps"] == HZ
            and cameras["file"] in info["assets"], "Vision replay is out of sync")
    verify_file(VIDEO, info["web_sha256"])
    return info, ledger, rows


def solo_scores():
    """Check the original 10 Hz route and counters independently of the route rerun."""
    meta = json.loads((DATA / "solo_282.json").read_bytes())
    name = "FRC-282-telemetry.mp4"
    verify_file(VIDEO.parent / name, meta["assets"][name]["sha256"])
    rerun = meta["physics_rerun"]
    movie = rerun["video"]
    verify_file(VIDEO.parent / "FRC-282.mp4", movie["web_sha256"])
    require(rerun["score"] == rerun["hub_entries"] == meta["score"]
            and movie["source_samples"] == meta["ticks"]
            and movie["source_fps"] == HZ
            and movie["frames"] == movie["seconds"] * movie["fps"]
            and movie["seconds"] == meta["ticks"] / HZ
            and movie["score_mismatches"] == 0, "Solo rerun metadata mismatch")
    with (DATA / "solo_282.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == meta["ticks"] == 160 * HZ, "Solo duration mismatch")
    goals = shots = 0
    for t, row in enumerate(rows):
        count, launched = int(row["goals"]), int(row["shots"])
        require(int(row["tick"]) == t and goals <= count <= launched and shots <= launched,
                f"Solo counter mismatch at frame {t}")
        goals, shots = count, launched
    require(goals == meta["score"] == meta["hub"] and shots == meta["shots"],
            "Solo score or shot mismatch")
    cumulative = 0
    for trip in meta["trips"]:
        cumulative += trip["goals"]
        start = round(trip["first_goal_s"] * HZ)
        end = round(trip["last_goal_s"] * HZ)
        require(int(rows[end]["goals"]) == cumulative == trip["cumulative"]
                and int(rows[start-1]["goals"]) == cumulative - trip["goals"], "Solo trip mismatch")
    require(cumulative == goals and sum(v["shots"] for v in meta["trips"]) == shots,
            "Incomplete solo trip totals")
    return goals, shots


def verify_rgbd(path, info):
    """Recompute the five-plane map using only pixels, depth and slide encoders."""
    from frc_rebuilt.rl.surround import reconstruct
    from frc_rebuilt.competition_robot import CAMERA_SURROUND_NAMES
    verify_file(path, info["assets"]["stage-e-rgbd.zip"]["sha256"])
    with zipfile.ZipFile(path) as archive:
        meta = json.loads(archive.read("observation.json"))
        require(meta == json.loads((DATA / "observation_tick_0282.json").read_bytes())
                and tuple(meta["camera_order"]) == CAMERA_SURROUND_NAMES, "Sensor identity mismatch")
        with np.load(io.BytesIO(archive.read("sensors.npz")), allow_pickle=False) as inputs:
            _, _, indices, fused = reconstruct(inputs["rgb"], inputs["depth"], meta["slides"],
                                                 stride=meta["stride"], require_depth_for_slot=0)
            require(np.bincount(indices, minlength=4).tolist() == meta["point_counts"]
                    and int(fused.observed.sum()) == meta["observed_cells"], "Camera coverage mismatch")
            np.testing.assert_allclose(fused.features(), inputs["grid"], atol=1e-5, rtol=0)
    return meta["observed_cells"]


def restore(path, folder, info, ledger, rows):
    """Stage the recording under local paths without extracting arbitrary files."""
    from scripts.rl import render_team_record, export_team_video
    verify_file(path, info["assets"]["stage-e-729-replay.zip"]["sha256"])
    run, out = folder / "team", folder / "video"
    audit = folder / "team-audit/full_physics"
    for d in (run, out, audit):
        d.mkdir(parents=True, exist_ok=False)
    track = audit / info["archive"]
    with zipfile.ZipFile(path) as archive:
        track.write_bytes(archive.read(track.name))
        capture = json.loads(archive.read("0229_capture.json"))
        report = archive.read("0229_result.json")
    verify_file(track, info["source_sha256"])
    require(capture["archive"] == track.name and capture["sensor_events"] == ledger["sensor_events"]
            and [[e["tick"], e["robot"], e["goal"]] for e in capture["events"] if e["goal"]]
            == ledger["goals"], "Recording and published ledger differ")
    capture["archive"] = str(track.resolve())
    (run / "0229_result.json").write_bytes(report)
    (run / "0229_capture.json").write_text(json.dumps(capture), encoding="utf-8")
    render_team_record.prepare(track, out, field_only=True)
    data, _, _, proof = export_team_video.read(run, info["index"], out)
    for k in ("goals", "load", "shots"):
        expected = [[int(row[f"robot{i}_{k}"]) for i in (1, 2, 3)] for row in rows]
        np.testing.assert_array_equal(data[k], expected)
    require(proof["verified_goal_events"] == info["score"] and proof["seed"] == info["seed"]
            and proof["raw_triggers_checked"], "Physical verification failed")
    return dict(run=str(run), out=str(out), archive=str(track), index=info["index"],
                sha256=info["source_sha256"], score=info["score"], pause_ticks=PAUSE_TICKS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rgbd", type=Path, help="Optional stage-e-rgbd.zip")
    parser.add_argument("--replay", type=Path, help="Optional stage-e-729-replay.zip")
    parser.add_argument("--render", type=Path, help="New folder for Isaac's original 10 Hz field replay")
    args = parser.parse_args()
    if args.render and not args.replay:
        parser.error("--render requires --replay")
    info, ledger, rows = scores()
    goals, shots = solo_scores()
    print("SOLO_TELEMETRY_OK", goals, "goals on", shots, "shots")
    if args.rgbd:
        print("RGB-D grid verified, observed cells", verify_rgbd(args.rgbd, info))
    if args.render:
        from scripts.rl.team_highlights import render
        args.render.mkdir(parents=True, exist_ok=False)
        match = restore(args.replay, args.render.resolve(), info, ledger, rows)
        print("Rendered", render(match))
    elif args.replay:
        with TemporaryDirectory() as tmp:
            restore(args.replay, Path(tmp), info, ledger, rows)
        print("All three pose streams and 504 FUEL tracks loaded. HUB credits match the record.")
    print("STAGE_E_SCORE_OK", info["score"], "AUTO", info["auto"], "TELEOP", info["teleop"])


if __name__ == "__main__":
    main()
