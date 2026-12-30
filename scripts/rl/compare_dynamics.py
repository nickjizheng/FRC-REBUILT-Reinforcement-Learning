"""Compare two completed benchmark_dynamics runs and reject bad physics logs."""
import argparse
import json
from pathlib import Path
import re

import numpy as np


def check_log(log):
    problem = re.search(
        r"^.*(?:PhysX error:|will miss interactions|DYNAMICS_FAILED|GPU fallback|"
        r"overflow|\[Error\].*(?:physx|cuda)|out of memory|Traceback).*$",
        log, re.IGNORECASE | re.MULTILINE,
    )
    if problem:
        raise ValueError(f"Invalid simulation: {problem.group()[:400]}")
    if "DYNAMICS_PASS " not in log:
        raise ValueError("Incomplete simulation")


def read_run(folder, gpu):
    # PhysX may emit an error without raising a Python exception or failing
    # the Isaac process. Always check both streams from the finished process.
    check_log("\n".join(Path(str(folder) + suffix).read_text(
        encoding="utf-8", errors="replace") for suffix in (".log", ".err")))
    result = json.loads((folder / "result.json").read_text())
    solver = result["solver"]
    if (solver["gpu"] != gpu or (solver["solver_bytes"] > 0) != gpu
            or solver["hz"] != 240 or solver["solver"] != "TGS"
            or not solver["readback"] or solver["ccd"] == gpu):
        raise ValueError(f"Unexpected solver in {folder}: {solver}")
    with np.load(folder / "trace.npz") as data:
        states, times = data["states"], data["times"]
    if (states.shape[:2] != (result["ticks"] + 1, result["fields"])
            or len(times) != result["ticks"] or len(result["drives"]) != result["fields"]
            or not np.isfinite(states).all() or not np.isfinite(times).all()):
        raise ValueError(f"Invalid trace in {folder}")
    result.update(
        ms_per_tick_median=float(np.median(times[3:]) * 1000),
        cleared=sum(x["clear_s"] is not None for x in result["drives"]),
        reached_15=sum(x["success_tick"] is not None for x in result["drives"]),
        held_total=sum(x["held"] for x in result["drives"]),
    )
    return result, states


def compare(cpu_path, gpu_path):
    cpu, cs = read_run(cpu_path, False)
    gpu, gs = read_run(gpu_path, True)
    if (any(cpu[k] != gpu[k] for k in ("seed", "fields", "ticks"))
            or cpu["solver"]["bodies"] != gpu["solver"]["bodies"]
            or cpu["impacts"]["speed_m_s"] != gpu["impacts"]["speed_m_s"]
            or cs.shape != gs.shape or np.max(np.abs(cs[0, :, :2]-gs[0, :, :2])) > .001):
        raise ValueError("Mismatched benchmark settings or initial poses")
    pairs = []
    for i, (a, b) in enumerate(zip(cpu["drives"], gpu["drives"])):
        if a["layout"] != b["layout"]:
            raise ValueError(f"Mismatched layout in field {i}")
        # Terminal observations already describe a freshly reset field.
        end = min(a["success_tick"] or len(cs), b["success_tick"] or len(gs))
        # The first two proprioception values are XY in units of 8 m.
        d = np.linalg.norm((cs[:end, i, :2] - gs[:end, i, :2]) * 8, axis=1)
        pairs.append(dict(field=i, layout=a["layout"], tick_limit=end-1,
                          held_cpu=a["held"], held_gpu=b["held"],
                          max_xy_delta_m=float(d.max()),
                          xy_delta_1s_m=float(d[10]) if end > 10 else None))

    def difference_mm(metric):
        delta = np.subtract(cpu["impacts"][metric], gpu["impacts"][metric])
        return 1000 * float(np.abs(delta).max())

    return dict(cpu=cpu, gpu=gpu,
                gpu_throughput_change_pct=100*(gpu["steps_s"]/cpu["steps_s"]-1),
                max_min_z_difference_mm=difference_mm("min_center_z"),
                max_post_impact_difference_mm=difference_mm("peak_after_impact"),
                before_first_reset=pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cpu", type=Path)
    parser.add_argument("gpu", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.cpu, args.gpu), indent=2, allow_nan=False))
