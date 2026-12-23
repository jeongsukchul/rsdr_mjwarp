"""Replay a torque-off starting pose, a slow ramp, and a planned stage in MuJoCo."""

import argparse
import json
import math
from pathlib import Path

import mujoco as mj
import numpy as np

from collision_model import ROOT, load_hand_model
from inspect_collisions import make_pairs
from plan_collision_screen import candidate_target, closest


def screen(model, start_ticks, zero, config, candidate, margin, velocity_stop, ramp):
    scale = math.tau / config["ticks_per_turn"]
    start = (start_ticks - zero) * scale
    amp, harmonics, phase, anchor = (
        np.asarray(candidate[name], dtype=float)
        for name in ("amplitude_rad", "frequency_multipliers", "phase_rad", "anchor_rad")
    )
    base_hz = candidate["base_frequency_hz"]
    duration = math.ceil((1 / base_hz + 8) * 10) / 10
    lower, upper = model.jnt_range.T
    pairs = make_pairs(model)
    model.opt.timestep = 0.01
    data, target_pose = mj.MjData(model), mj.MjData(model)
    data.qpos[:] = start
    data.ctrl[:] = start
    minima = dict(measured_model_m=0.2, applied_goal_m=0.2)
    peak_speed = 0.0
    out_of_range = {}
    first_failure = None
    applied = []
    ramp_steps = round(100 * ramp)
    goal = start
    for step in range(ramp_steps + round(100 * duration) + 1):
        t = step / 100
        mj.mj_forward(model, data)
        if step % 10 == 0:
            if step < ramp_steps:
                u = t / ramp
                requested = start * (1 - u*u*(3 - 2*u))
            else:
                requested = candidate_target((step-ramp_steps) / 100, amp, harmonics,
                                             phase, anchor, base_hz)
            measured_ticks = np.rint(data.qpos / scale)
            goal_ticks = np.clip(np.rint(requested / scale), measured_ticks - 97,
                                 measured_ticks + 97)
            goal = goal_ticks * scale
            data.ctrl[:] = goal
            target_pose.qpos[:] = goal
            mj.mj_forward(model, target_pose)
            if step >= ramp_steps:
                applied.append(goal.copy())
            goal_dist, goal_pair = closest(model, target_pose, pairs)
            minima["applied_goal_m"] = min(goal_dist, minima["applied_goal_m"])
        actual_dist, actual_pair = closest(model, data, pairs)
        minima["measured_model_m"] = min(actual_dist, minima["measured_model_m"])
        speed = float(np.max(np.abs(data.qvel))) / (0.229 * math.tau / 60)
        peak_speed = max(peak_speed, speed)
        outside = np.flatnonzero((data.qpos < lower) | (data.qpos > upper)
                                 | (goal < lower) | (goal > upper)).tolist()
        for i in outside:
            out_of_range[i] = out_of_range.get(i, 0) + 1
        if first_failure is None and (outside or min(actual_dist, goal_dist) < margin
                                      or speed > velocity_stop):
            first_failure = {"time_s": t, "outside_ids": outside, "speed_raw_equivalent": speed,
                             "measured_model_clearance_m": actual_dist, "measured_pair": actual_pair,
                             "applied_goal_clearance_m": goal_dist, "applied_pair": goal_pair}
        if step < ramp_steps + round(100 * duration):
            mj.mj_step(model, data)
    inputs = np.asarray(applied)
    rank = int(np.linalg.matrix_rank(inputs - inputs.mean(axis=0)))
    warnings = sum(int(w.number) for w in data.warning)
    return {"start_ticks": start_ticks.tolist(), "transition_seconds": ramp,
            "excitation_seconds": duration, "minimum_clearance_m": minima,
            "peak_speed_raw_equivalent": peak_speed, "joint_limit_violation_counts": out_of_range,
            "first_failure": first_failure, "input_rank": rank, "warnings": warnings,
            "passes": first_failure is None and warnings == 0 and rank == 16}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path, help="Torque-off capture in read_only.py JSONL format")
    parser.add_argument("plan", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--span", type=float, default=0.05)
    parser.add_argument("--base-hz", type=float, default=0.01)
    parser.add_argument("--inward-margin-rad", type=float,
                        help="Also test a hypothetical pose shifted inside the model bounds")
    args = parser.parse_args()
    events = [json.loads(line) for line in args.snapshot.read_text().splitlines()]
    samples = [event["rows"] for event in events if event["event"] == "sample"]
    if (not samples or events[-1]["event"] != "end"
            or any(len(rows) != 16 or any(row["torque"] or row["hw"] for row in rows)
                   for rows in samples)):
        raise ValueError("expected a completed torque-off capture")
    model, model_hash = load_hand_model(args.model)
    config = json.loads((ROOT / "tools/leap_sysid/model_joint_limits.json").read_text())
    plan = json.loads(args.plan.read_text())
    if config["source_sha256"] != model_hash or plan["model_source_sha256"] != model_hash:
        raise ValueError("plan, model and mapping must match")
    candidate = next((stage for stage in plan["stages"]
                      if stage["span_fraction_requested"] == args.span
                      and stage["base_frequency_hz"] == args.base_hz
                      and stage.get("simulation", {}).get("passes")), None)
    if candidate is None:
        raise ValueError("requested stage did not pass the nominal plan")
    start = np.asarray([row["q"] for row in samples[-1]], dtype=int)
    zero = np.asarray(config["zero_ticks"], dtype=int)
    turn = config["ticks_per_turn"]
    zero[13] = ((start[13] + turn // 2) // turn) * turn
    margin = plan["minimum_clearance_m"]
    velocity_stop = candidate["simulation"]["velocity_stop_raw"]
    output = {"model_source_sha256": model_hash, "snapshot": args.snapshot.name,
              "span_fraction": args.span, "base_hz": args.base_hz, "nominal_zero_ticks": zero.tolist(),
              "clearance_threshold_m": margin, "velocity_stop_raw": velocity_stop,
              "measured_start": screen(model, start, zero, config, candidate, margin, velocity_stop, 60)}
    if args.inward_margin_rad is not None:
        lower, upper = model.jnt_range.T
        scale = math.tau / turn
        correction = args.inward_margin_rad
        if not 0 < correction < min(upper - lower) / 2:
            raise ValueError("invalid inward margin")
        proposed = np.clip(start, zero + np.ceil((lower + correction)/scale),
                           zero + np.floor((upper-correction)/scale)).astype(int)
        output["hypothetical_start"] = screen(model, proposed, zero, config, candidate,
                                              margin, velocity_stop, 60)
    args.out.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: val for key, val in output.items() if key.endswith("_start")}))


if __name__ == "__main__":
    main()
