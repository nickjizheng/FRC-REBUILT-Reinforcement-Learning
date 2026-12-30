"""Extract recorded 10 Hz frames from the overnight worker's physical ring buffer.

Each sample is the pre-step pose and last router observation at that tick.
Keep body order and all coordinates, including balls queued outside the arena.
The terminal JSON counter row has no corresponding physical step.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np


@dataclass
class CapturedTail:
    rows: list
    ticks: np.ndarray
    xyz: np.ndarray
    wxyz: np.ndarray
    fuel: np.ndarray
    intake_rad: np.ndarray
    metadata: dict

    def save(self, out):
        """Export raw arrays and the corresponding path for an isolated viewer."""
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out/"original_tail.npz", ticks=self.ticks, xyz=self.xyz,
                            wxyz=self.wxyz, fuel=self.fuel, intake_rad=self.intake_rad)
        (out/"path.json").write_text(json.dumps(self.rows, allow_nan=False), encoding="utf8")
        (out/"original_tail.json").write_text(
            json.dumps(self.metadata, indent=2, allow_nan=False), encoding="utf8")


def load_tail(trace_path, sidecar_path, slot=0):
    """Pair a 504-FUEL physical capture with its own completed match log."""
    trace_path, sidecar_path = Path(trace_path), Path(sidecar_path)
    data = json.loads(trace_path.read_bytes())
    meta = data["summary"]
    if not sidecar_path.name.startswith(f"seed_{meta['seed']}_"):
        raise ValueError("Capture seed does not match the episode")
    if not 0 <= slot < len(data["episodes"]) or data["episodes"][slot]["slot"] != slot:
        raise ValueError("Unknown capture slot")
    episode = data["episodes"][slot]
    path, motion = data["paths"][slot], data["motion"][slot]
    end = meta["ticks"]
    ring = np.load(sidecar_path, allow_pickle=False)
    if (ring.shape != (40, len(data["episodes"])) or end < 40
            or len(path) != end+1 or len(motion) != len(path)):
        raise ValueError("Expected a full match and its 40-step diagnostic capture")
    required = {"tick", "phase", "state", "drive", "load", "shots", "pending", "released",
                "height_m", "chassis_wxyz", "fuel", "intake_rad"}
    if not required.issubset(ring.dtype.names or ()):
        raise ValueError("Incomplete physical capture schema")
    # Index by the writer's actual ring offset. Never substitute a neighbouring
    # frame for a missing or partially written tick.
    ticks = np.arange(end-len(ring), end)
    rec = ring[ticks % len(ring), slot]
    if not np.array_equal(rec["tick"], ticks):
        raise ValueError("Capture does not contain all final pre-step ticks")
    for key, dims in (("fuel", (504, 3)), ("chassis_wxyz", (4,)), ("height_m", ()),
                      ("intake_rad", ()), ("state", (7,)), ("drive", (3,))):
        if rec[key].shape != (len(ticks), *dims) or not np.isfinite(rec[key]).all():
            raise ValueError(f"Missing or invalid measured {key}")
    if not np.allclose(np.linalg.norm(rec["chassis_wxyz"], axis=1), 1., atol=1e-4):
        raise ValueError("Invalid measured chassis orientation")
    rows = path[end-len(ring):end]
    if any(len(row) != 14 for row in rows):
        raise ValueError("Invalid command row")
    for recorded, column in ((ticks, 0), (rec["phase"], 1), (rec["load"], 4),
                             (rec["shots"], 5), (rec["pending"]+rec["released"], 6)):
        if not np.array_equal(recorded, [row[column] for row in rows]):
            raise ValueError(f"Match and capture disagree at path column {column}")
    # The JSON rounds XY and drive to four decimals and motion to five.
    # Compare at that precision, then return the unrounded physical samples.
    xy = rec["state"][:, :2]*8
    for values, reference, tol in (
            (xy, [r[2:4] for r in rows], 5.01e-5),
            (rec["drive"], [r[7:10] for r in rows], 5.01e-5),
            (rec["state"][:, 2:], motion[end-len(ring):end], 5.01e-6)):
        if not np.allclose(values, reference, rtol=0., atol=tol):
            raise ValueError("Match and capture disagree on pose, motion or drive")
    if path[end][6] != episode["verified"]:
        raise ValueError("Terminal score does not match the completed episode")
    metadata = dict(label=meta["label"], seed=meta["seed"], slot=slot, layout=episode["layout"],
                    start_tick=int(ticks[0]), end_tick=int(ticks[-1]), match_ticks=end, hz=10,
                    original_goals=episode["verified"], start_goals=rows[0][6],
                    end_goals=rows[-1][6], source=trace_path.name, sidecar=sidecar_path.name)
    return CapturedTail(rows, rec["tick"], np.column_stack((xy, rec["height_m"])),
                        rec["chassis_wxyz"], rec["fuel"], rec["intake_rad"], metadata)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--sidecar", type=Path, required=True)
    parser.add_argument("--slot", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    tail = load_tail(args.trace, args.sidecar, args.slot)
    tail.save(args.out)
    print(json.dumps(tail.metadata))


if __name__ == "__main__":
    main()
