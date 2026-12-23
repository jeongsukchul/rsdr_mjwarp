"""Replay new task-pose logs with the previously frozen servo parameters."""

import argparse
import json
from pathlib import Path

import numpy as np

from fit_task_pose import Simulator, analyze, get_parameters, load_hand_model, read_task_capture
from summarize_task_pose import summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--previous-report", type=Path, required=True)
    parser.add_argument("--reference-capture", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--capture", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--waveforms", type=Path)
    args = parser.parse_args()
    model, model_hash = load_hand_model(args.model)
    model.opt.timestep = .005
    prior = json.loads(args.previous_report.read_text())["large_excitation"]
    plan = json.loads(args.plan.read_text())
    if (prior["model_source_sha256"] != model_hash or not prior["reversed_id14"]
            or plan["model_source_sha256"] != model_hash):
        parser.error("previous fit and selected pose must use the same model and thumb convention")
    reference, _, _ = read_task_capture(args.reference_capture, model_hash, reversed_id14=True)
    if reference.sha256 not in {row["sha256"] for row in prior["training"]}:
        parser.error("reference capture was not part of the frozen fit")
    frozen = np.asarray(prior["task_fit"]["fitted"])
    nominal = get_parameters(model)
    sim = Simulator(model)
    modes = dict(nominal_goal=(nominal, "goal"),
                 nominal_profile=(nominal, "calculated_profile"),
                 frozen_profile=(frozen, "calculated_profile"),
                 nominal_measured_profile=(nominal, "measured_profile"),
                 frozen_measured_profile=(frozen, "measured_profile"))
    if args.waveforms:
        args.waveforms.mkdir(parents=True, exist_ok=True)
    results = []
    seen = {row["sha256"] for row in prior["training"] + prior["validation"]}
    for path in args.capture:
        cap, duration, frequency = read_task_capture(path, model_hash, reversed_id14=True)
        if (cap.sha256 in seen or cap.servo_settings != reference.servo_settings
                or cap.profile_acceleration_raw != reference.profile_acceleration_raw):
            parser.error("overlapping data, or changes to motor gains, current, or profile acceleration")
        seen.add(cap.sha256)
        rate, delay = prior["firmware_profile"]
        speed_ratio = cap.profile_velocity_raw / reference.profile_velocity_raw
        profile_params = [rate * speed_ratio, delay]
        waveform = args.waveforms / f"{path.stem}.npz" if args.waveforms else None
        metrics = analyze(cap, duration, frequency, sim, model, modes, profile_params, waveform)
        capture_report = summarize(path)
        results.append(dict(profile_speed_raw=cap.profile_velocity_raw,
                            firmware_profile=profile_params, capture=capture_report, metrics=metrics))
        print(path.name, {k: round(r["rmse_ticks"], 3) for k, r in metrics["errors"].items()}, flush=True)
    data = dict(model_source_sha256=model_hash, selection=plan, prior_training=prior["training"],
                original_validation=prior["validation"], original_capture=prior["task_captures"][-1],
                new_pose_trials=results)
    with args.out.open("x") as out:
        print(json.dumps(data, indent=2, allow_nan=False), file=out)


if __name__ == "__main__":
    main()
