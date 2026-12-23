"""Increase the SysID band from measured response and update a local servo fit."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from fit_staged_mujoco import (
    TICK_RAD, VELOCITY_RAD_S, Simulator, calibrate, get_parameters, load_hand_model,
    profile_fit, simulation_inputs,
)
from fit_task_pose import analyze, read_task_capture
from summarize_task_pose import summarize

ACCELERATION_RAD_S2 = 214.577 * math.tau / 3600


def next_motion(previous, ceiling, speed_raw, accel_raw, command_hz=20):
    design = previous["simulation"]["design"]
    old_freq = np.asarray(design["frequencies_hz"])
    limit = 9 if command_hz == 40 else 3
    if not old_freq.max() < ceiling <= limit:
        raise ValueError(f"frequency ceiling must increase and stay at or below {limit} Hz")
    frequencies = np.rint(24 * ceiling * old_freq / old_freq.max()) / 24
    if len(np.unique(frequencies)) != 16:
        raise ValueError("frequency bins must remain distinct")
    command = np.asarray(previous["excitation"]["goal_ticks"])
    measured = np.asarray(previous["excitation"]["measured_ticks"])
    gain = np.clip(measured / np.maximum(command, 1), .25, 1.15)
    high_axes = np.argsort(old_freq)[-4:]
    top = high_axes[-1]
    strongest = high_axes[np.argmax(gain[high_axes])]
    if measured[top] < 3 and measured[strongest] >= 3:
        frequencies[[top, strongest]] = frequencies[[strongest, top]]
    old_amplitude = np.asarray(design["amplitudes_ticks"])
    desired = np.clip(np.maximum(.9 * old_amplitude, 8 / gain), .8 * old_amplitude, 1.25 * old_amplitude)
    omega = math.tau * frequencies
    velocity_cap = .85 * speed_raw * VELOCITY_RAD_S / (omega * TICK_RAD)
    acceleration_cap = .88 * accel_raw * ACCELERATION_RAD_S2 / (omega ** 2 * TICK_RAD)
    amplitudes = np.floor(np.minimum.reduce((desired, velocity_cap, acceleration_cap,
                                            np.full(16, 54)))).astype(int)
    if min(amplitudes) < 2:
        raise ValueError("motion budget falls below encoder resolution")
    return dict(frequencies_hz=frequencies.tolist(), amplitudes_ticks=amplitudes.tolist(),
                profile_speed_raw=speed_raw, profile_acceleration_raw=accel_raw,
                command_hz=command_hz,
                previous_capture=previous["capture"], previous_response_gain=gain.tolist(),
                velocity_cap_ticks=velocity_cap.tolist(), acceleration_cap_ticks=acceleration_cap.tolist())


def evaluate_stage(args):
    model, hash_id = load_hand_model(args.model)
    model.opt.timestep = .005
    reference = json.loads(args.frozen_report.read_text())["large_excitation"]
    if reference["model_source_sha256"] != hash_id or not reference["reversed_id14"]:
        raise ValueError("reference motor fit uses a different model or thumb mapping")
    stages = [read_task_capture(p, hash_id, reversed_id14=True) for p in args.capture]
    current, duration, frequencies = stages[-1]
    earlier = [c for c, _, _ in stages[:-1]]
    if len({c.sha256 for c, _, _ in stages}) != len(stages):
        raise ValueError("duplicate captures in adaptive fit")
    if len({c.servo_settings for c, _, _ in stages}) != 1:
        raise ValueError("adaptive captures use different gains or current limits")
    frozen = np.asarray(reference["task_fit"]["fitted"])
    rolling = frozen
    ref_speed = reference["task_captures"][0]["simulation"]["profile_speed_raw"]
    rate, delay = reference["firmware_profile"]
    if args.prior_update:
        previous = json.loads(args.prior_update.read_text())
        if previous["training"] != [c.sha256 for c in earlier]:
            raise ValueError("previous update does not match the earlier captures")
        rolling = np.asarray(previous["motor_fit"]["fitted"])
        ref_speed = previous["capture"]["simulation"]["profile_speed_raw"]
        rate, delay = previous["profiles"]["estimated"]
    nominal = get_parameters(model)
    profile_params = [rate * current.profile_velocity_raw / ref_speed, delay]
    modes = dict(nominal=(nominal, "measured_profile"), frozen=(frozen, "measured_profile"),
                 previous_update=(rolling, "measured_profile"),
                 previous_update_predicted_profile=(rolling, "calculated_profile"))
    sim = Simulator(model)
    before = analyze(current, duration, frequencies, sim, model, modes, profile_params, None)
    firmware, firmware_diagnostics = profile_fit([current])
    train = earlier if args.holdout else [*earlier, current]
    fit = None
    if not args.holdout:
        controls = [simulation_inputs(model, cap, firmware)[1]["measured_profile"] for cap in train]
        _, fit = calibrate(sim, model, train, controls)
    capture = summarize(args.capture[-1])
    amplitude = np.asarray(capture["excitation"]["measured_ticks"])
    high = amplitude[np.argsort(frequencies)[-4:]]
    signal = dict(highest_frequency_hz=float(max(frequencies)), highest_axis_amplitude_ticks=float(high[-1]),
                  upper_band_median_ticks=float(np.median(high)), axes_at_least_3_ticks=int(np.sum(amplitude >= 3)))
    return dict(capture=capture, before_update=before, signal=signal, holdout=args.holdout,
                profiles=dict(predicted=profile_params, estimated=firmware.tolist(), diagnostics=firmware_diagnostics),
                training=[c.sha256 for c in train], motor_fit=fit)


def report_stage(path):
    result = json.loads(path.read_text())
    capture = result["capture"]
    metrics = result["before_update"]
    design = capture["simulation"]["design"]
    signal = result.get("signal")
    if signal is None:
        frequency = np.asarray(design["frequencies_hz"])
        amplitude = np.asarray(capture["excitation"]["measured_ticks"])
        high = amplitude[np.argsort(frequency)[-4:]]
        signal = dict(highest_frequency_hz=float(max(frequency)), highest_axis_amplitude_ticks=float(high[-1]),
                      upper_band_median_ticks=float(np.median(high)),
                      axes_at_least_3_ticks=int(np.sum(amplitude >= 3)))
    return dict(
        source_log=capture["capture"], sha256=capture["sha256"], signal=signal,
        profile_speed_raw=capture["simulation"]["profile_speed_raw"],
        profile_acceleration_raw=capture["simulation"]["profile_acceleration_raw"],
        minimum_clearance_m=capture["minimum_clearance_after_preparation_m"],
        peak_current_raw=capture["max_abs_current_raw"], torque_off_verified=capture["torque_off_verified"],
        id14_motor=capture["motor_id14"], design=design,
        errors=metrics["errors"], measured_amplitudes=capture["excitation"], firmware=result["profiles"],
        motor_fit_training_sha256=result["training"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    plan = commands.add_parser("plan")
    plan.add_argument("--previous", type=Path, required=True)
    plan.add_argument("--ceiling", type=float, required=True)
    plan.add_argument("--speed-raw", type=int, choices=range(7, 12), required=True)
    plan.add_argument("--acceleration-raw", type=int, choices=range(4, 33), required=True)
    plan.add_argument("--command-hz", type=int, choices=(20, 40), default=20)
    plan.add_argument("--out", type=Path, required=True)
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("--model", type=Path, required=True)
    evaluate.add_argument("--frozen-report", type=Path, required=True)
    evaluate.add_argument("--capture", type=Path, nargs="+", required=True)
    evaluate.add_argument("--prior-update", type=Path)
    evaluate.add_argument("--holdout", action="store_true", help="Score without updating the local motor fit")
    evaluate.add_argument("--out", type=Path, required=True)
    report = commands.add_parser("report")
    report.add_argument("--stage", type=Path, nargs="+", required=True)
    report.add_argument("--holdout", type=Path, nargs="*", default=())
    report.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "plan":
        result = next_motion(summarize(args.previous), args.ceiling, args.speed_raw,
                             args.acceleration_raw, args.command_hz)
    elif args.mode == "evaluate":
        result = evaluate_stage(args)
        print(result["capture"]["capture"],
              {k: round(x["rmse_ticks"], 3) for k, x in result["before_update"]["errors"].items()},
              flush=True)
    else:
        final_update = json.loads(args.stage[-1].read_text())
        result = dict(stages=[report_stage(path) for path in args.stage],
                      holdouts=[report_stage(path) for path in args.holdout],
                      final_motor_fit=final_update["motor_fit"], training=final_update["training"])
    with args.out.open("x") as dst:
        print(json.dumps(result, indent=2, allow_nan=False), file=dst)


if __name__ == "__main__":
    main()
