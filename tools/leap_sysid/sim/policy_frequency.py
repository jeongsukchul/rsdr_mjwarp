"""Characterize CubeRotateZ inputs, produce scaled replay plans, and test servo fits."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt, welch

from fit_staged_mujoco import (
    TICK_RAD, Simulator, band_component, calibrate, get_parameters, load_hand_model,
    profile_fit, simulation_inputs, uniform_band,
)
from fit_task_pose import read_task_capture
from summarize_task_pose import summarize

BAND = (3, 9)
SUB_BANDS = ((3, 5), (5, 7), (7, 9))


def spectrum(values, hz):
    frequency, density = welch(values, fs=hz, nperseg=min(128, len(values)), axis=0)
    power = density.reshape(len(frequency), -1).sum(axis=1)
    power[0] = 0
    cumulative = np.cumsum(power) / power.sum()
    return dict(p90_hz=float(frequency[np.searchsorted(cumulative, .90)]),
                p95_hz=float(frequency[np.searchsorted(cumulative, .95)]),
                p99_hz=float(frequency[np.searchsorted(cumulative, .99)]),
                fraction_above_3hz=float(power[frequency > 3].sum() / power.sum()))


def policy_spectrum(run):
    rows = []
    for seed in range(3):
        path = run / f"original_s{seed}" / "actuators.npz"
        with np.load(path) as trace:
            dt, every = float(trace["dt"]), int(trace["decimation"])
            keep = trace["success"].astype(bool)
            start, stop = round(5 / dt), round(24 / dt)
            hz = 1 / (dt * every)
            report = {key: spectrum(trace[key][start:stop:every, keep, :], hz)
                      for key in ("goal", "q")}
            step = np.diff(trace["goal"][start:stop:every, keep, :], axis=0)
            report["goal_step_rate_p95_rad_s"] = float(np.quantile(np.abs(step) * hz, .95))
            rows.append(dict(seed=seed, command_hz=hz, successful_worlds=int(keep.sum()), **report))
    return rows


def replay_plan(run, seed, scale_factor, tail=False):
    path = run / f"original_s{seed}" / "actuators.npz"
    blocks, windows = [], []
    with np.load(path) as trace:
        dt, every = float(trace["dt"]), int(trace["decimation"])
        hz = round(1 / (dt * every))
        count = 12 * hz
        goal = trace["goal"][::every]
        valid = trace["valid"][::every]
        success = trace["success"].astype(bool)
        for start_sec, fraction in ((5, 1 / 3), (11.5, 2 / 3)):
            start = int(start_sec * hz)
            ids = np.flatnonzero(success & valid[start:start + count].all(axis=0))
            if tail:
                probe = goal[start:start + count, ids]
                frequency, density = welch(probe, fs=hz, nperseg=128, axis=0)
                energy = density.sum(axis=-1)
                share = energy[frequency >= 7].sum(axis=0) / energy[frequency > 0].sum(axis=0)
                ids = ids[np.argsort(share)]
                fraction = .9 if fraction > .5 else .8
            world = int(ids[int(len(ids) * fraction)])
            block = np.asarray(goal[start:start + count, world], dtype=float) / TICK_RAD
            block -= block.mean(axis=0)
            low = sosfiltfilt(butter(3, 3, fs=hz, output="sos"), block, axis=0)
            high = block - low
            if tail:
                high += sosfiltfilt(butter(3, 7, fs=hz, btype="highpass", output="sos"), block, axis=0)
            low *= np.minimum(1, (15 if tail else 22) / np.maximum(np.abs(low).max(axis=0), 1))
            high *= np.minimum(1, 6 / np.maximum(np.abs(high).max(axis=0), 1))
            shaped = low + high
            fade = np.clip(np.minimum(np.arange(count), count - 1 - np.arange(count)) / hz, 0, 1)
            shaped *= fade[:, None]
            shaped *= np.minimum(1, 6.5 / np.maximum(np.abs(np.diff(shaped, axis=0)).max(axis=0), 1))
            blocks.append(shaped)
            windows.append(dict(world=world, start_s=start_sec, duration_s=12))
    original = np.rint(np.concatenate(blocks) * scale_factor).astype(int)
    return dict(command_hz=40, profile_speed_raw=11, profile_acceleration_raw=32,
                offsets_ticks=np.repeat(original, 40 // hz, axis=0).tolist(), source_seed=seed,
                source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), windows=windows,
                source_command_hz=hz, scale_factor=scale_factor, tail_enriched=tail,
                commanded_spectrum=spectrum(original, hz))


def evaluate(model, parameters, profile, capture):
    sim = Simulator(model)
    _, control = simulation_inputs(model, capture, profile)
    core = (capture.time >= 2) & (capture.time < 24)
    interpolation = uniform_band(capture.time, BAND)
    sub_bands = {f"{lo}-{hi}_hz": uniform_band(capture.time, (lo, hi)) for lo, hi in SUB_BANDS}
    result = {}
    for name, fit in parameters.items():
        result[name] = {}
        for value in ("measured_profile", "calculated_profile"):
            position = sim.predict(fit[None], capture, control[value])[0]
            error = position - capture.position
            band_error = band_component(error, interpolation)
            result[name][value] = dict(position_rmse_ticks=float(np.sqrt(np.mean(error[core] ** 2))),
                                       band_rmse_ticks=float(np.sqrt(np.mean(band_error[core] ** 2))),
                                       sub_band_rmse_ticks={
                                           k: float(np.sqrt(np.mean(band_component(error, band)[core] ** 2)))
                                           for k, band in sub_bands.items()
                                       })
    return result


def fit(args):
    model, hash_id = load_hand_model(args.model)
    model.opt.timestep = .005
    prior = json.loads(args.previous.read_text())
    if prior["stages"][-1]["id14_motor"]["center_ticks"] != 1911:
        raise ValueError("unexpected reference thumb center")
    original = np.asarray(prior["final_motor_fit"]["fitted"])
    paths = [*args.harmonic, args.train_replay]
    train = [read_task_capture(path, hash_id, reversed_id14=True)[0] for path in paths]
    if len({(c.sha256) for c in train}) != len(train) or len({c.servo_settings for c in train}) != 1:
        raise ValueError("duplicate training data or inconsistent servo gains")
    training_replay = train[-1]
    training_replay_report = summarize(args.train_replay)
    replay_train_source = training_replay_report["simulation"]["design"]["replay"]["source_seed"]
    profile, profile_info = profile_fit([training_replay])
    controls = [simulation_inputs(model, cap, profile)[1]["measured_profile"] for cap in train]
    sim = Simulator(model)
    print("Fit broadband dynamics", flush=True)
    updated, update = calibrate(sim, model, train, controls, warm_start=original)
    print("Fit policy-band dynamics", flush=True)
    weighted, weighted_fit = calibrate(sim, model, train, controls, band=BAND, band_weight=20,
                                       warm_start=updated)
    print("Freeze both fits before opening policy replay holdout", flush=True)
    holdout, _, frequency = read_task_capture(args.holdout, hash_id, reversed_id14=True)
    holdout_report = summarize(args.holdout)
    if (len(frequency) or holdout.servo_settings != training_replay.servo_settings
            or holdout.profile_velocity_raw != training_replay.profile_velocity_raw
            or holdout.profile_acceleration_raw != training_replay.profile_acceleration_raw
            or holdout_report["simulation"]["design"]["replay"]["source_seed"] == replay_train_source
            or holdout.sha256 in {cap.sha256 for cap in train}):
        raise ValueError("holdout must be a distinct policy replay with matched servo settings")
    models = dict(nominal=get_parameters(model), previous_3hz=original, broadband=updated,
                  policy_band=weighted)
    errors = evaluate(model, models, profile, holdout)
    use = (holdout.time >= 2) & (holdout.time < 24)
    interp = uniform_band(holdout.time, BAND)
    band_signal = {
        k: float(np.sqrt(np.mean(band_component(values, interp)[use] ** 2)))
        for k, values in (("position", holdout.position), ("internal_trajectory", holdout.trajectory))
    }
    print(json.dumps(errors), flush=True)
    return dict(model_source_sha256=hash_id, band_hz=list(BAND), firmware_fit=profile.tolist(),
                firmware_diagnostics=profile_info, training=[summarize(path) for path in args.harmonic]
                + [training_replay_report],
                broadband_fit=update, policy_band_fit=weighted_fit,
                holdout=holdout_report, holdout_errors=errors, holdout_band_signal_ticks=band_signal)


def score(args):
    model, hash_id = load_hand_model(args.model)
    model.opt.timestep = .005
    fitted = json.loads(args.fitted.read_text())
    previous = json.loads(args.previous.read_text())
    reference, _, _ = read_task_capture(args.reference_capture, hash_id, reversed_id14=True)
    test, _, frequencies = read_task_capture(args.holdout, hash_id, reversed_id14=True)
    design = summarize(args.holdout)
    seed = design["simulation"]["design"]["replay"]["source_seed"]
    used = [*fitted["training"], fitted["holdout"]]
    used_seeds = {r["simulation"]["design"]["replay"]["source_seed"] for r in used
                  if "replay" in r["simulation"]["design"]}
    if (hash_id != fitted["model_source_sha256"] or len(frequencies) or seed in used_seeds
            or test.sha256 in {r["sha256"] for r in used}
            or reference.sha256 != fitted["training"][-1]["sha256"]
            or test.servo_settings != reference.servo_settings
            or test.profile_velocity_raw != reference.profile_velocity_raw
            or test.profile_acceleration_raw != reference.profile_acceleration_raw):
        raise ValueError("tail holdout must use distinct policy data and the fitted controller settings")
    models = dict(nominal=get_parameters(model),
                  previous_3hz=np.asarray(previous["final_motor_fit"]["fitted"]),
                  broadband=np.asarray(fitted["broadband_fit"]["fitted"]),
                  policy_band=np.asarray(fitted["policy_band_fit"]["fitted"]))
    if "policy_local_fit" in fitted:
        models["policy_local"] = np.asarray(fitted["policy_local_fit"]["fitted"])
    errors = evaluate(model, models, fitted["firmware_fit"], test)
    use = (test.time >= 2) & (test.time < 24)
    interp = uniform_band(test.time, BAND)
    signal = {key: float(np.sqrt(np.mean(band_component(values, interp)[use] ** 2)))
              for key, values in (("position", test.position), ("internal_trajectory", test.trajectory))}
    print(json.dumps(errors), flush=True)
    return dict(capture=design, errors=errors, band_signal_ticks=signal)


def refine(args):
    model, hash_id = load_hand_model(args.model)
    model.opt.timestep = .005
    existing = json.loads(args.fitted.read_text())
    if existing["model_source_sha256"] != hash_id:
        raise ValueError("refinement model mismatch")
    train = [read_task_capture(path, hash_id, reversed_id14=True)[0] for path in args.training]
    if len(train) < 2 or [c.sha256 for c in train] != [r["sha256"] for r in existing["training"]]:
        raise ValueError("refinement must use the same calibration inputs")
    profile = existing["firmware_fit"]
    controls = [simulation_inputs(model, cap, profile)[1]["measured_profile"] for cap in train]
    weights = [.35 / (len(train) - 1)] * (len(train) - 1) + [.65]
    sim = Simulator(model)
    refined, statistics = calibrate(sim, model, train, controls, band=BAND, band_weight=40,
                                    warm_start=existing["policy_band_fit"]["fitted"],
                                    capture_weights=weights)
    existing["policy_local_fit"] = dict(statistics, capture_weights=weights, band_weight=40)
    holdout, _, frequencies = read_task_capture(args.holdout, hash_id, reversed_id14=True)
    if len(frequencies) or holdout.sha256 != existing["holdout"]["sha256"]:
        raise ValueError("refinement comparison must use the previously recorded development replay")
    existing["holdout_errors"].update(evaluate(model, {"policy_local": refined}, profile, holdout))
    print("Policy-local development replay", json.dumps(existing["holdout_errors"]["policy_local"]), flush=True)
    return existing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    for mode in ("spectrum", "plan"):
        command = commands.add_parser(mode)
        command.add_argument("--run", type=Path, required=True)
        command.add_argument("--out", type=Path, required=True)
        if mode == "plan":
            command.add_argument("--seed", type=int, choices=(0, 1, 2), required=True)
            command.add_argument("--scale", type=float, default=1)
            command.add_argument("--tail", action="store_true",
                                 help="Use policy windows with more high-frequency demand")
    calibrate_parser = commands.add_parser("fit")
    for key in ("model", "previous", "train-replay", "holdout", "out"):
        calibrate_parser.add_argument(f"--{key}", type=Path, required=True)
    calibrate_parser.add_argument("--harmonic", type=Path, nargs="+", required=True)
    score_parser = commands.add_parser("score")
    for key in ("model", "previous", "fitted", "reference-capture", "holdout", "out"):
        score_parser.add_argument(f"--{key}", type=Path, required=True)
    refinement = commands.add_parser("refine")
    for key in ("model", "fitted", "holdout", "out"):
        refinement.add_argument(f"--{key}", type=Path, required=True)
    refinement.add_argument("--training", type=Path, nargs="+", required=True)
    report_parser = commands.add_parser("report")
    for key in ("spectrum", "fitted", "tail-score", "out"):
        report_parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "spectrum":
        data = policy_spectrum(args.run)
    elif args.mode == "plan":
        if not 0 < args.scale <= 1:
            parser.error("replay scale must be in (0, 1]")
        data = replay_plan(args.run, args.seed, args.scale, args.tail)
    elif args.mode == "fit":
        data = fit(args)
    elif args.mode == "score":
        data = score(args)
    elif args.mode == "refine":
        data = refine(args)
    else:
        data = dict(policy_spectrum=json.loads(args.spectrum.read_text()),
                    calibration=json.loads(args.fitted.read_text()),
                    tail_holdout=json.loads(args.tail_score.read_text()))
    with args.out.open("x") as out:
        print(json.dumps(data, indent=2, allow_nan=False), file=out)


if __name__ == "__main__":
    main()
