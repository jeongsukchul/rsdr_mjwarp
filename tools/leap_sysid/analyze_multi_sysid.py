"""Inspect a completed 16-axis run and fit a diagnostic held-out linear model."""

import argparse
import json
from pathlib import Path

import numpy as np


def analyze(path):
    events = [json.loads(line) for line in path.read_text().splitlines()]
    pre = next(e for e in events if e["event"] == "pre")
    design = next(e for e in events if e["event"] == "design")
    samples = [e for e in events if e["event"] == "hold"]
    post = next(e for e in events if e["event"] == "post")
    if (events[-1]["event"] != "complete" or not post.get("restored")
            or len(samples) != len(design["offsets"]) or len(samples) != 800):
        raise ValueError("Incomplete run or settings not restored")
    center = np.asarray(design["center"], dtype=float)
    cmd = np.asarray([s["target"] for s in samples], dtype=float)
    q = np.asarray([[r["q"] for r in s["rows"]] for s in samples], dtype=float)
    traj = np.asarray([[r["traj"] for r in s["rows"]] for s in samples], dtype=float)
    cur = np.asarray([[r["cur"] for r in s["rows"]] for s in samples], dtype=float)
    if (cmd.shape != (800, 16) or q.shape != (800, 16)
            or not np.array_equal(cmd-center, np.asarray(design["offsets"]))
            or any(s.get("step") != i for i, s in enumerate(samples))
            or any(r["goal"] != s["target"][i] for s in samples
                   for i, r in enumerate(s["rows"]))):
        raise ValueError("Command or sample sequence mismatch")

    # One-step state prediction diagnostic, evaluated on a later time segment.
    x = np.column_stack((q[:-1]-center, cmd[:-1]-center, np.ones(len(q)-1)))
    y = q[1:]-center
    split = int(len(x)*0.7)
    rank = int(np.linalg.matrix_rank(x[:split]))
    result = {"log": str(path), "seed": pre["seed"], "samples": len(samples),
              "amplitudes_ticks": pre.get("amplitudes_ticks", [pre["amplitude"]]*16),
              "duration_seconds": samples[-1]["t"]-samples[0]["t"],
              "input_rank": int(np.linalg.matrix_rank(cmd-center)),
              "input_condition": float(np.linalg.cond(cmd-center)),
              "regression_rank": rank, "regression_columns": x.shape[1],
              "command_position_rmse_ticks": np.sqrt(np.mean((cmd-q)**2, axis=0)).tolist(),
              "trajectory_position_rmse_ticks": np.sqrt(np.mean((traj-q)**2, axis=0)).tolist(),
              "peak_abs_current_raw": np.max(np.abs(cur), axis=0).astype(int).tolist(),
              "min_current_raw": np.min(cur, axis=0).astype(int).tolist(),
              "max_current_raw": np.max(cur, axis=0).astype(int).tolist(),
              "peak_abs_trajectory_offset_ticks": np.max(np.abs(traj-center), axis=0).tolist(),
              "position_range_ticks": (np.max(q, axis=0)-np.min(q, axis=0)).tolist(),
              "peak_abs_position_offset_ticks": np.max(np.abs(q-center), axis=0).tolist(),
              "peak_temperature_c": max(r["temp"] for s in samples for r in s["rows"]),
              "model": None}
    for key in ("pwm", "gv"):
        if all(key in row for sample in samples for row in sample["rows"]):
            values = np.asarray([[row[key] for row in s["rows"]] for s in samples])
            result["peak_abs_" + key + "_raw"] = np.max(np.abs(values), axis=0).astype(int).tolist()
    result["at_extreme_commands"] = []
    for i in range(16):
        axis_rows = []
        for value in (np.min(cmd[:, i]), np.max(cmd[:, i])):
            mask = cmd[:, i] == value
            axis_rows.append({"command_offset_ticks": float(value-center[i]),
                              "samples": int(np.sum(mask)),
                              "mean_current_raw": float(np.mean(cur[mask, i])),
                              "mean_trajectory_offset_ticks": float(np.mean(traj[mask, i]-center[i])),
                              "mean_position_offset_ticks": float(np.mean(q[mask, i]-center[i]))})
        result["at_extreme_commands"].append(axis_rows)
    if rank == x.shape[1]:
        weights = np.linalg.lstsq(x[:split], y[:split], rcond=None)[0]
        pred = x[split:] @ weights
        result["model"] = {"type": "linear_one_step_diagnostic", "train_fraction": 0.7,
                           "heldout_rmse_ticks": np.sqrt(np.mean((pred-y[split:])**2, axis=0)).tolist(),
                           "coefficients": weights.tolist()}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    output = json.dumps(analyze(args.log), ensure_ascii=False, indent=2, allow_nan=False)
    if args.out:
        args.out.write_text(output + "\n")
    print(output)
