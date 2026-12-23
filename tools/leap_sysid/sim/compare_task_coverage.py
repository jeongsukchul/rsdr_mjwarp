"""Compare cube-rotation telemetry with the motion excited by the real hand SysID."""

import argparse
import json
from pathlib import Path

import numpy as np

from collision_model import JOINTS
from fit_staged_mujoco import TICK_RAD, read_capture


def load_trial(folder):
    with np.load(folder / "actuators.npz") as d:
        result = {name: d[name] for name in d.files}
    if tuple(result["names"]) != JOINTS or result["q"].shape[:2] != result["valid"].shape:
        raise ValueError(f"unexpected trace schema in {folder.name}")
    meta = json.loads((folder / "eval.json").read_text())
    return result, meta


def extract(data, only_success):
    valid = data["valid"].copy()
    if only_success:
        valid &= data["success"][None]
    stride = int(data["decimation"])
    command = data["goal"][::stride]
    slew = np.abs(np.diff(command, axis=0)) / (float(data["dt"]) * stride)
    valid_slew = valid[::stride][1:] & valid[::stride][:-1]
    return data["q"][valid], np.abs(data["velocity"][valid]), data["goal"][valid], slew[valid_slew]


def task_stats(runs, sysid_bounds, sysid_p95, profile_cap, success_only):
    slices = [extract(data, success_only) for data, _ in runs]
    q, speed, goal, slew = (np.concatenate(x, axis=0) for x in zip(*slices, strict=True))
    inside = (q >= sysid_bounds[0]) & (q <= sysid_bounds[1])
    q_interval = np.quantile(q, [0.01, 0.99], axis=0)
    p95 = np.quantile(speed, 0.95, axis=0)
    summary = {"success_only": success_only, "samples": len(q), "command_changes": len(slew),
               "within_sysid_position_per_axis": inside.mean(axis=0).tolist(),
               "within_sysid_position_all_axes": float(inside.all(axis=1).mean()),
               "within_sysid_position_pooled": float(inside.mean()),
               "within_sysid_position_by_seed": [float(np.all((part[0] >= sysid_bounds[0])
                                                             & (part[0] <= sysid_bounds[1]), axis=1).mean())
                                                 if len(part[0]) else None for part in slices],
               "q01_q99_deg": np.rad2deg(q_interval).tolist(),
               "q01_q99_width_deg": np.rad2deg(np.ptp(q_interval, axis=0)).tolist(),
               "q01_q99_width_over_sysid_full_width": (np.ptp(q_interval, axis=0)
                                                       / np.ptp(sysid_bounds, axis=0)).tolist(),
               "abs_speed_p95_rad_s": p95.tolist(),
               "abs_speed_p95_over_sysid_p95": (p95/sysid_p95).tolist(),
               "goal_min_max_deg": np.rad2deg([goal.min(axis=0), goal.max(axis=0)]).tolist(),
               "demanded_goal_slew_p95_rad_s": np.quantile(slew, 0.95, axis=0).tolist(),
               "demanded_goal_slew_exceeds_fitted_firmware_cap": (slew > profile_cap).mean(axis=0).tolist()}
    return summary


def summarize_runs(runs):
    metrics = [dict(sha256=m["checkpoint_sha256"], worlds=m["worlds"],
                    success=m["survive_and_one_turn"], survival=m["survival"],
                    mean_turns=m["mean_signed_z_turns"], successes=m["successful_worlds"])
               for _, m in runs]
    success = np.asarray([row["success"] for row in metrics])
    return {"by_seed": metrics, "success_mean": float(success.mean()),
            "success_sd": float(success.std(ddof=1)),
            "mean_turns_across_seeds": float(np.mean([x["mean_turns"] for x in metrics])),
            "successes": sum(x["successes"] for x in metrics)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    fit = json.loads(args.fit.read_text())
    reports = [fit["train"][name] for name in ("5pct", "75pct")] + [fit["validation"]]
    captures = [read_capture(args.logs / d["log"], fit["model_source_sha256"], d["base_frequency_hz"])
                for d in reports]
    if any(c.sha256 != d["log_sha256"] for c, d in zip(captures, reports, strict=True)):
        raise ValueError("SysID capture does not match the fitted model report")
    sysid_q = np.concatenate([c.position*TICK_RAD for c in captures])
    sysid_bounds = np.stack((sysid_q.min(axis=0), sysid_q.max(axis=0)))
    sysid_speed = np.abs(np.concatenate([c.velocity for c in captures]))
    sysid_p95 = np.quantile(sysid_speed, .95, axis=0)
    cap = fit["motor_fit"]["profile_rate_ticks_s"] * TICK_RAD
    original = [load_trial(args.runs / f"original_s{i}") for i in range(3)]
    profile = [load_trial(args.runs / f"profile_s{i}") for i in range(3)]
    if len({m["checkpoint_sha256"] for _, m in original}) != 3:
        raise ValueError("expected three distinct teacher checkpoints")
    for (_, left), (_, right) in zip(original, profile, strict=True):
        for field in ("checkpoint_sha256", "eval_seed", "worlds", "horizon_s", "control_dt"):
            if left[field] != right[field]:
                raise ValueError(f"unmatched task conditions: {field}")
    report = {"joints": list(JOINTS), "sysid_logs": [c.name for c in captures],
              "sysid_position_range_deg": np.rad2deg(sysid_bounds).tolist(),
              "sysid_position_width_deg": np.rad2deg(np.ptp(sysid_bounds, axis=0)).tolist(),
              "sysid_abs_speed_p95_rad_s": sysid_p95.tolist(),
              "fitted_firmware_slew_rad_s": cap, "original_policy": summarize_runs(original),
              "with_firmware_slew": summarize_runs(profile),
              "original_successful_operating_range": task_stats(original, sysid_bounds, sysid_p95, cap, True)}
    baseline, _ = original[0]
    limited, _ = profile[0]
    survivors = np.flatnonzero(baseline["success"] & limited["valid"][-1])
    if len(survivors):
        turns = baseline["turns"][survivors]
        index = int(survivors[np.argmin(np.abs(turns - np.median(turns)))])
        report["video_example"] = {"training_seed": 0, "world": index,
                                   "original_turns": float(baseline["turns"][index]),
                                   "profile_turns": float(limited["turns"][index])}
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: report[k] for k in ("original_policy", "with_firmware_slew")}, indent=2))


if __name__ == "__main__":
    main()
