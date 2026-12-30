"""Pair a whole solo match with recorded bodies. Never interpolate a missing tick."""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np


@dataclass
class MatchRecording:
    rows: list
    xyz: np.ndarray
    wxyz: np.ndarray
    fuel: np.ndarray
    intake_rad: np.ndarray
    slides: np.ndarray
    metadata: dict

    def save(self, out):
        (out/"path.json").write_text(json.dumps(self.rows,allow_nan=False))
        (out/"recorded.json").write_text(json.dumps(self.metadata,indent=2))


def load_match(trace_path, capture_path, slot=0):
    """The same seed may have several attempts. Check every time, pose and command."""
    trace_path, capture_path = Path(trace_path), Path(capture_path)
    trace = json.loads(trace_path.read_bytes())
    meta = trace["summary"]
    archive = np.load(capture_path, mmap_mode="r", allow_pickle=False)
    n = meta["ticks"] + 1
    if (not capture_path.name.startswith(f"seed_{meta['seed']}_")
            or meta["stage"] != "match" or n != 1600 or not 0 <= slot < len(trace["episodes"])
            or archive.shape != (n,len(trace["episodes"]))):
        raise ValueError("Expected the full physical recording of the same match")
    data = archive[:,slot]
    rows = trace["paths"][slot]
    episode = trace["episodes"][slot]
    if len(rows) != n or len(trace["motion"][slot]) != n or episode["slot"] != slot:
        raise ValueError("Missing trajectory")
    if not np.array_equal(data["tick"],np.arange(n)):
        raise ValueError("Incomplete physical recording")
    for key,column in (("tick",0),("phase",1),("load",4),("shots",5),("goals",6)):
        if not np.array_equal(data[key],[r[column] for r in rows]):
            raise ValueError(f"Wrong match or retry, {key} differs")
    if rows[-1][6] != episode["verified"]:
        raise ValueError("Terminal score differs")
    slides = np.column_stack([data[key] for key in
                              ("horizontal_retract", "vertical_lower", "shooter_lower")])
    if (data["fuel"].shape != (n,504,3) or not np.isfinite(slides).all()
            or not np.allclose(np.linalg.norm(data["chassis_wxyz"],axis=1),1.,atol=1.e-4)
            or any(not np.isfinite(data[k]).all() for k in
                   ("fuel","intake_rad","chassis_xyz","chassis_wxyz","state"))):
        raise ValueError("Invalid measured body pose")
    for measured,ref,tol in (
            (data["state"][:,:2]*8, [r[2:4] for r in rows], 5.01e-5),
            (data["action"][:-1], [r[7:14] for r in rows[:-1]], 5.01e-5),
            (data["state"][:,2:7], trace["motion"][slot], 5.01e-6)):
        if not np.allclose(measured,ref,rtol=0,atol=tol):
            raise ValueError("Wrong match or retry, pose or command differs")
    info=dict(seed=meta["seed"],slot=slot,source=trace_path.name,
              archive=capture_path.name,layout=episode["layout"])
    if meta.get("control") == "route":
        if (episode["verified"] != episode["hub_count"]
                or episode["shots"] != rows[-1][5]
                or not np.all(data["goals"]<=data["shots"])
                or np.any(np.diff(data["goals"])<0) or np.any(np.diff(data["shots"])<0)):
            raise ValueError("Rerun sensor count or shot history differs")
        info.update(control="route",reference=meta["reference"],original_goals=meta["original_goals"])
    return MatchRecording(rows,data["chassis_xyz"],data["chassis_wxyz"],data["fuel"],
                          data["intake_rad"],slides,info)
