"""Fit LEAP servo dynamics using task-pose captures and a held-out waveform."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from fit_staged_mujoco import (
    Capture, Simulator, VELOCITY_RAD_S, calibrate, get_parameters, goal_at,
    load_hand_model, profile_fit, read_capture, simulation_inputs,
)
from summarize_task_pose import fit_amplitude, summarize


def read_task_capture(path, model_hash, reversed_id14=None):
    raw = path.read_bytes()
    events = [json.loads(line) for line in raw.splitlines()]
    pre = events[0]
    if (pre["event"] != "pre" or pre["model_hash"] != model_hash
            or events[-1]["event"] != "complete"
            or not any(e["event"] == "off" and e["verified"] for e in events)
            or not any(e["event"] == "post" and e["restored"] for e in events)):
        raise ValueError(f"incomplete or mismatched capture: {path.name}")
    if reversed_id14 is not None and pre.get("reversed_id14", False) != reversed_id14:
        raise ValueError(f"inconsistent ID 14 sign convention: {path.name}")
    hz, guard_hz = pre["command_hz"], pre["guard_hz"]
    design = pre["simulation"]["design"]
    start = round((design["excitation_start_s"] - 1) * hz)
    stop = start + round((design["excitation_seconds"] + 2) * hz)
    stride = guard_hz // hz
    commands = [e for e in events if e["event"] == "command"][start:stop]
    frames = [e for e in events if e["event"] == "hold"][start * stride:stop * stride]
    if len(commands) != stop - start or len(frames) != len(commands) * stride:
        raise ValueError(f"unexpected command/sample count: {path.name}")
    settings = {tuple(r[k] for k in ("speed", "acc", "p", "i", "d", "gc"))
                for e in frames for r in e["rows"]}
    if len(settings) != 1:
        raise ValueError(f"inconsistent servo settings: {path.name}")
    speed, acc, *servo = settings.pop()
    zero = np.full(16, 2048)
    zero[13] = ((pre["rows"][13]["q"] + 2048) // 4096) * 4096
    origin = frames[0]["t"]
    command_time = np.array([e["t"] - origin for e in commands])
    time = np.array([e["t"] - origin for e in frames])
    goal = np.asarray([e["target"] for e in commands])
    if (min(np.diff(time)) <= 0 or min(np.diff(command_time)) <= 0
            or not np.array_equal(np.repeat(goal, stride, axis=0),
                                  [[r["goal"] for r in e["rows"]] for e in frames])):
        raise ValueError(f"inconsistent command timing or goal readback: {path.name}")
    trajectory = np.asarray([[r["traj"] for r in e["rows"]] for e in frames]) - zero
    position = np.asarray([[r["q"] for r in e["rows"]] for e in frames]) - zero
    velocity = np.asarray([[r["v"] for r in e["rows"]] for e in frames]) * VELOCITY_RAD_S
    capture = Capture(path.name, hashlib.sha256(raw).hexdigest(), time, command_time,
                      goal - zero, trajectory, position, velocity, speed, acc, tuple(servo), 0)
    return capture, design["excitation_seconds"], np.asarray(design["frequencies_hz"])


def analyze(capture, duration, frequencies, sim, model, modes, profile_params, waveforms,
            *, core_start=2, core_stop=None):
    t, controls = simulation_inputs(model, capture, profile_params)
    goal = goal_at(capture, capture.time)
    profile = np.column_stack([np.interp(capture.time, t, col)
                               for col in controls["calculated_profile"].T])
    core = (capture.time >= core_start) & (capture.time < (duration if core_stop is None else core_stop))
    traces = dict(measured=capture.position, measured_profile=capture.trajectory,
                  command=goal, predicted_profile=profile)
    wave = {name: fit_amplitude(capture.time[core], data[core], frequencies)
            for name, data in traces.items()}
    errors = {}
    for name, (params, control) in modes.items():
        prediction = sim.predict(params[None], capture, controls[control])[0]
        error = prediction[core] - capture.position[core]
        traces[name] = prediction
        wave[name] = fit_amplitude(capture.time[core], prediction[core], frequencies)
        errors[name] = dict(rmse_ticks=float(np.sqrt(np.mean(error ** 2))),
                            centered_rmse_ticks=float(np.sqrt(np.mean(np.var(error, axis=0)))),
                            axis_rmse_ticks=np.sqrt(np.mean(error ** 2, axis=0)).tolist(),
                            axis_mean_error_ticks=np.mean(error, axis=0).tolist(),
                            axis_centered_rmse_ticks=np.std(error, axis=0).tolist())
    if waveforms:
        np.savez_compressed(waveforms, time=capture.time, **traces)
    return dict(log=capture.name, sha256=capture.sha256, axis_frequency_hz=frequencies.tolist(),
                duration_s=duration, amplitude_ticks=wave, errors=errors,
                profile_rmse_ticks=float(np.sqrt(np.mean((profile[core] - capture.trajectory[core]) ** 2))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--old-fit", type=Path, required=True)
    parser.add_argument("--task-train", type=Path, nargs="+", required=True)
    parser.add_argument("--task-validation", type=Path, nargs="+", default=())
    parser.add_argument("--zero-train", type=Path, nargs=2, default=())
    parser.add_argument("--zero-validation", type=Path)
    parser.add_argument("--contact-log", type=Path, nargs="*", default=(),
                        help="Record diagnostics for runs excluded due to observed contact")
    parser.add_argument("--frozen-fit", type=Path,
                        help="Reuse previously fitted parameters with the same training inputs")
    parser.add_argument("--reversed-id14", action="store_true",
                        help="Fit only task captures taken with the corrected ID 14 mapping")
    parser.add_argument("--fit-profile", action="store_true",
                        help="Estimate firmware speed and delay from the new training captures")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--waveforms", type=Path)
    args = parser.parse_args()
    if args.reversed_id14 and (args.zero_train or args.zero_validation):
        parser.error("legacy zero captures use the original ID 14 convention")
    if args.fit_profile and args.frozen_fit:
        parser.error("a frozen fit already specifies the firmware profile")
    paths = [*args.task_train, *args.task_validation, *args.zero_train, *args.contact_log]
    if args.zero_validation:
        paths.append(args.zero_validation)
    if len({p.resolve() for p in paths}) != len(paths):
        parser.error("training and validation paths must be distinct")
    if args.waveforms:
        args.waveforms.mkdir(parents=True, exist_ok=True)
    model, hash_id = load_hand_model(args.model)
    model.opt.timestep = .005
    old = json.loads(args.old_fit.read_text())
    if old["model_source_sha256"] != hash_id:
        parser.error("old fit model does not match")
    old_parameters = np.asarray(old["motor_fit"]["fitted"])
    if args.reversed_id14:
        old_parameters[3, 14] *= -1
    profile_params = [old["motor_fit"][key] for key in ("profile_rate_ticks_s", "profile_delay_s")]
    nominal = get_parameters(model)
    task_train = [read_task_capture(path, hash_id, args.reversed_id14)[0] for path in args.task_train]
    zero_train = [read_capture(path, hash_id, .01) for path in args.zero_train]
    train = [*task_train, *zero_train]
    if len({(c.profile_velocity_raw, c.profile_acceleration_raw, c.servo_settings) for c in train}) != 1:
        parser.error("training runs use different motor settings")
    profile_info = None
    if args.fit_profile:
        profile_params, profile_info = profile_fit(train)
        profile_params = profile_params.tolist()
        print("Estimated firmware profile", profile_params, flush=True)
    training = [dict(log=c.name, sha256=c.sha256) for c in train]
    sim = Simulator(model)
    if args.frozen_fit:
        frozen = json.loads(args.frozen_fit.read_text())
        if (frozen["model_source_sha256"] != hash_id or frozen["training"] != training
                or frozen.get("reversed_id14", False) != args.reversed_id14):
            parser.error("frozen fit does not match model, firmware profile, or training captures")
        profile_params, profile_info = frozen["firmware_profile"], frozen.get("profile_fit")
        local_fit, pooled_fit = frozen["task_fit"], frozen["pooled_fit"]
        local = np.asarray(local_fit["fitted"])
        pooled = np.asarray(pooled_fit["fitted"]) if pooled_fit else None
    else:
        profiles = [simulation_inputs(model, cap, profile_params)[1]["measured_profile"] for cap in train]
        print("Fit task-pose data", flush=True)
        local, local_fit = calibrate(sim, model, task_train, profiles[:len(task_train)])
        pooled = pooled_fit = None
        if zero_train:
            print("Fit task-pose and near-zero data", flush=True)
            pooled, pooled_fit = calibrate(sim, model, train, profiles)
    modes = dict(nominal_goal=(nominal, "goal"), nominal_profile=(nominal, "calculated_profile"),
                 zero_fit=(old_parameters, "calculated_profile"),
                 task_fit=(local, "calculated_profile"),
                 zero_fit_measured_profile=(old_parameters, "measured_profile"),
                 task_fit_measured_profile=(local, "measured_profile"))
    if pooled is not None:
        modes["pooled_fit"] = (pooled, "calculated_profile")
        modes["pooled_fit_measured_profile"] = (pooled, "measured_profile")
    print("Parameters frozen before reading validation logs", flush=True)
    validation = [read_task_capture(path, hash_id, args.reversed_id14) for path in args.task_validation]
    zero_freq = .015
    zero_validation = None
    if args.zero_validation:
        zero_validation = read_capture(args.zero_validation, hash_id, zero_freq)
        validation.append((zero_validation, 1 / zero_freq, zero_freq * np.arange(1, 17)))
    all_captures = [*train, *(entry[0] for entry in validation)]
    if (len({c.sha256 for c in all_captures}) != len(all_captures)
            or len({(c.profile_velocity_raw, c.profile_acceleration_raw, c.servo_settings)
                    for c in all_captures}) != 1):
        parser.error("overlapping data or inconsistent motor settings")
    results = []
    for cap, duration, frequencies in validation:
        path = args.waveforms / f"{Path(cap.name).stem}.npz" if args.waveforms else None
        core = dict(core_start=4, core_stop=4 + duration) if cap is zero_validation else {}
        result = analyze(cap, duration, frequencies, sim, model, modes, profile_params, path, **core)
        results.append(result)
        print(cap.name, {k: round(v["rmse_ticks"], 3) for k, v in result["errors"].items()}, flush=True)
    excluded = []
    for path in args.contact_log:
        cap, duration, frequencies = read_task_capture(path, hash_id)
        diagnostic = analyze(cap, duration, frequencies, sim, model, modes, profile_params, None)
        excluded.append(dict(capture=summarize(path), diagnostic_only=diagnostic))
    output = dict(model_source_sha256=hash_id, reversed_id14=args.reversed_id14,
                  firmware_profile=profile_params, profile_fit=profile_info, task_fit=local_fit,
                  pooled_fit=pooled_fit, training=training,
                  validation=results,
                  task_captures=[summarize(path) for path in (*args.task_train, *args.task_validation)],
                  excluded_contact=excluded)
    with args.out.open("x") as out:
        print(json.dumps(output, indent=2, allow_nan=False), file=out)


if __name__ == "__main__":
    main()
