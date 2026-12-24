"""Calibrate the staged LEAP servo from two low-frequency captures, offline."""

import argparse
import copy
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import mujoco as mj
import numpy as np
from mujoco.rollout import Rollout
from scipy.optimize import minimize
from scipy.signal import butter, sosfiltfilt

from collision_model import JOINTS, ROOT, load_hand_model

TICK_RAD = math.tau / 4096
VELOCITY_RAD_S = 0.229 * math.tau / 60
SPEC = mj.mjtState.mjSTATE_FULLPHYSICS


@dataclass
class Capture:
    name: str
    sha256: str
    time: np.ndarray
    command_time: np.ndarray
    goal: np.ndarray
    trajectory: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    profile_velocity_raw: int
    profile_acceleration_raw: int
    servo_settings: tuple
    base_frequency_hz: float

    @property
    def initial_velocity(self):
        return self.velocity[0]


def read_capture(path, model_hash, base_frequency_hz):
    raw = path.read_bytes()
    events = [json.loads(line) for line in raw.splitlines()]
    pre = events[0]
    if (pre["event"] != "pre" or pre["model_hash"] != model_hash or pre["stage"] != "excitation"
            or events[-1]["event"] != "complete"
            or not any(e["event"] == "off" and e["verified"] for e in events)
            or not any(e["event"] == "post" and e["restored"] for e in events)):
        raise ValueError(f"expected a completed capture with verified OFF and matching model: {path.name}")
    if pre.get("base_frequency_hz", base_frequency_hz) != base_frequency_hz:
        raise ValueError(f"unexpected frequency in {path.name}")
    hz = pre["command_hz"]
    first_command = round((pre["simulation"]["preparation"].get("duration_seconds", 20)
                           + pre["simulation"]["trial"]["transition_seconds"]) * hz)
    stride = pre["guard_hz"] // hz
    commands, frames = [], []
    for event in events:
        if event["event"] == "command":
            commands.append(event)
        elif event["event"] == "hold" and len(commands) > first_command:
            if "clearance_m" not in event or len(event["rows"]) != 16:
                raise ValueError(f"incomplete sample in {path.name}")
            frames.append(event)
    commands = commands[first_command:]
    if len(frames) != len(commands) * stride or not frames:
        raise ValueError(f"unexpected command/sample count in {path.name}")
    origin = frames[0]["t"]
    t = np.array([x["t"] - origin for x in frames])
    tc = np.array([x["t"] - origin for x in commands])
    if min(np.diff(t)) <= 0 or min(np.diff(tc)) <= 0:
        raise ValueError(f"non-monotonic timestamps in {path.name}")
    if abs(len(commands) / hz - (1 / base_frequency_hz + 8)) > 0.2:
        raise ValueError(f"capture duration does not match stated frequency: {path.name}")
    zero = np.full(16, 2048)
    zero[13] = ((int(pre["rows"][13]["q"]) + 2048) // 4096) * 4096
    position = np.array([[r["q"] for r in x["rows"]] for x in frames])
    trajectory = np.array([[r["traj"] for r in x["rows"]] for x in frames])
    expected = np.asarray([x["target"] for x in commands])
    readback = np.array([[r["goal"] for r in x["rows"]] for x in frames])
    if not np.array_equal(readback, np.repeat(expected, stride, axis=0)):
        raise ValueError(f"goal readback differs from dispatched commands: {path.name}")
    speeds = {r["speed"] for x in frames for r in x["rows"]}
    accel = {r["acc"] for x in frames for r in x["rows"]}
    settings = {tuple(r[k] for k in ("p", "i", "d", "gc")) for x in frames for r in x["rows"]}
    if len(speeds) != 1 or len(accel) != 1 or len(settings) != 1:
        raise ValueError(f"firmware profile settings changed in {path.name}")
    return Capture(path.name, hashlib.sha256(raw).hexdigest(), t, tc, expected - zero,
                   trajectory - zero, position - zero,
                   np.asarray([[r["v"] for r in frame["rows"]] for frame in frames]) * VELOCITY_RAD_S,
                   speeds.pop(), accel.pop(), settings.pop(), base_frequency_hz)


def goal_at(capture, times):
    return capture.goal[np.maximum(0, np.searchsorted(capture.command_time, times, side="right") - 1)]


def firmware_profile(capture, times, speed_ticks_s, delay_s):
    """Piecewise exact slew limiter at the recorded command timestamps."""
    switches = capture.command_time + delay_s
    levels = capture.goal
    state = capture.trajectory[0].astype(float)
    output = np.empty((len(times), 16))
    cursor, active, t0 = 0, 0, 0.0
    for index in range(1, len(levels) + 1):
        stop_time = switches[index] if index < len(levels) else math.inf
        if stop_time <= t0:
            active = index
            continue
        end = np.searchsorted(times, stop_time, side="left")
        limit = (times[cursor:end, None] - t0) * speed_ticks_s
        error = levels[active] - state
        output[cursor:end] = state + np.clip(error, -limit, limit)
        if index == len(levels):
            break
        span = (stop_time - t0) * speed_ticks_s
        state += np.clip(error, -span, span)
        cursor, active, t0 = end, index, stop_time
    return output


def profile_fit(train):
    nominal = train[0].profile_velocity_raw * VELOCITY_RAD_S / TICK_RAD

    def loss(params):
        residuals = [firmware_profile(c, c.time, *params) - c.trajectory for c in train]
        return float(np.mean([np.mean(r*r) for r in residuals]))

    result = minimize(loss, [nominal, 0.010], method="Powell",
                      bounds=[(0.7*nominal, 1.3*nominal), (0, 0.060)],
                      options={"xtol": 0.0002, "maxfev": 200})
    if not np.isfinite(result.fun):
        raise RuntimeError("non-finite firmware profile loss")
    return result.x, {"nominal_rate_ticks_s": nominal, "training_mse_ticks2": result.fun,
                      "nominal_rate_zero_delay_training_mse_ticks2": loss([nominal, 0]),
                      "optimizer_success": bool(result.success), "evaluations": int(result.nfev)}


def initial_state(model, capture):
    data = mj.MjData(model)
    data.qpos[:] = capture.position[0] * TICK_RAD
    data.qvel[:] = capture.initial_velocity
    state = np.empty(mj.mj_stateSize(model, SPEC))
    mj.mj_getState(model, data, state, SPEC)
    return state


def simulation_inputs(model, capture, profile_params):
    dt = model.opt.timestep
    t = np.arange(math.ceil(capture.time[-1] / dt)) * dt
    measured = np.column_stack([np.interp(t, capture.time, col) for col in capture.trajectory.T])
    return t, {"goal": goal_at(capture, t), "calculated_profile": firmware_profile(capture, t, *profile_params),
               "measured_profile": measured}


def get_parameters(model):
    return np.stack([model.actuator_gainprm[:, 0], model.dof_damping,
                     model.dof_frictionloss, model.actuator_biasprm[:, 0]])


def apply_parameters(model, parameters):
    kp, damping, friction, torque_bias = parameters
    model.actuator_gainprm[:, 0] = kp
    model.actuator_biasprm[:, 1] = -kp
    model.actuator_biasprm[:, 0] = torque_bias
    model.dof_damping[:] = damping
    model.dof_frictionloss[:] = friction


class Simulator:
    def __init__(self, model, parallel_count=3):
        self.models = [copy.copy(model) for _ in range(parallel_count)]
        self.data = [mj.MjData(model) for _ in range(parallel_count)]
        self.runner = Rollout(nthread=parallel_count)

    def predict(self, parameters, capture, control):
        models = self.models[:len(parameters)]
        for model, p in zip(models, parameters, strict=True):
            apply_parameters(model, p)
        state = initial_state(models[0], capture)
        inputs = np.ascontiguousarray(control[None] * TICK_RAD)
        result, _ = self.runner.rollout(models, self.data, np.tile(state, (len(models), 1)), inputs)
        dt = models[0].opt.timestep
        if (not np.all(np.isfinite(result))
                or not np.allclose(result[:, :, 0], dt * np.arange(1, len(control) + 1), atol=1e-8)):
            raise RuntimeError("MuJoCo rollout diverged or did not advance through the full input")
        grid = np.arange(len(control) + 1) * models[0].opt.timestep
        pos = np.concatenate([np.tile(capture.position[0], (len(models), 1, 1)),
                              result[:, :, 1:17] / TICK_RAD], axis=1)
        index = np.minimum(np.searchsorted(grid, capture.time, side="right") - 1, len(grid)-2)
        alpha = (capture.time - grid[index]) / models[0].opt.timestep
        return pos[:, index] + (pos[:, index + 1] - pos[:, index]) * alpha[None, :, None]


def uniform_band(time, band):
    grid = np.linspace(time[0], time[-1], len(time))
    index = np.clip(np.searchsorted(time, grid, side="right") - 1, 0, len(time) - 2)
    mix = (grid - time[index]) / (time[index + 1] - time[index])
    sos = butter(3, band, btype="bandpass", fs=1 / (grid[1] - grid[0]), output="sos")
    return index, mix[:, None], sos


def band_component(values, interpolation):
    index, mix, sos = interpolation
    uniform = (1 - mix) * values[..., index, :] + mix * values[..., index + 1, :]
    return sosfiltfilt(sos, uniform, axis=-2)


def calibrate(sim, model, train, inputs, band=None, band_weight=0, warm_start=None, capture_weights=None, *, freeze_bias=False):
    initial = get_parameters(model)
    # Retain armature, effort limits, link inertias and gravity. A small per-axis
    # torque bias absorbs static assembly/gravity discrepancies around this pose.
    limits = np.array([[0.6, 8.0], [0.015, 0.45], [0.0005, 0.06], [-0.065, 0.065]])
    unit = np.array([1.25, 0.11, 0.014, 0.025])[:, None]

    bands = [uniform_band(capture.time, band) if band else None for capture in train]

    def score(population):
        losses = []
        for capture, control, interpolation in zip(train, inputs, bands, strict=True):
            predictions = sim.predict(population, capture, control)
            residual = predictions - capture.position
            loss = np.square(residual).mean(axis=1)
            if interpolation is not None:
                loss += band_weight * np.square(band_component(residual, interpolation)).mean(axis=1)
            losses.append(loss)
        prior = np.square((population - initial) / unit).sum(axis=1) * 0.15
        return np.average(losses, axis=0, weights=capture_weights) + prior

    baseline = score(initial[None])[0]
    best = initial.copy() if warm_start is None else np.asarray(warm_start).copy()
    best_loss = baseline.copy() if warm_start is None else score(best[None])[0]
    history = []
    for fraction in (1.0, 0.65, 0.40, 0.23, 0.13, 0.075):
        for index in ((0, 2, 1) if freeze_bias else (3, 0, 2, 1)):
            pop = np.repeat(best[None], 3, axis=0)
            pop[1:, index] += unit[index] * fraction * np.array([-1, 1])[:, None]
            pop[:, index] = np.clip(pop[:, index], limits[index, 0], limits[index, 1])
            losses = score(pop)
            axis = np.arange(best.shape[-1])
            selected = np.argmin(losses, axis=0)
            fused = best.copy()
            fused[index] = pop[selected, index, axis]
            fused_loss = score(fused[None])[0] if np.any(selected) else best_loss
            pick = int(np.argmin(np.r_[losses.mean(axis=1), fused_loss.mean()]))
            if pick < 3:
                best, best_loss = pop[pick], losses[pick]
            else:
                best, best_loss = fused, fused_loss
        step = {"step_fraction": fraction, "training_penalized_rms_ticks": float(np.sqrt(best_loss.mean()))}
        history.append(step)
        print("motor fit", json.dumps(step), flush=True)
    return best, {"parameter_names": ["kp_Nm_rad", "damping_Nm_s_rad", "frictionloss_Nm", "torque_bias_Nm"],
                  "parameter_bounds": limits.tolist(), "baseline": initial.tolist(), "fitted": best.tolist(),
                  "trace": history, "initial_penalized_rms_ticks": float(np.sqrt(baseline.mean()))}


def metrics(capture, position, profile):
    err = position - capture.position
    rms = np.sqrt(np.mean(err ** 2, axis=0))
    # Exclude the four-second entrance/exit envelope for a full sinusoidal period.
    t = capture.time
    core = (t >= 4) & (t < 4 + 1 / capture.base_frequency_hz)
    goal = goal_at(capture, t)
    amplitudes, gains, phases = [], [], []
    for i, f in enumerate(capture.base_frequency_hz * np.arange(1, 17)):
        x = t[core]
        argument = math.tau * f * x
        basis = np.column_stack((np.ones(len(x)), np.sin(argument), np.cos(argument)))
        coefficients = np.linalg.lstsq(basis, np.column_stack((goal[core, i], position[core, i])), rcond=None)[0]
        phasors = coefficients[1] + 1j * coefficients[2]
        response = phasors[1] / phasors[0]
        amplitudes.append(float(abs(phasors[1])))
        gains.append(float(abs(response)))
        phases.append(float(-np.angle(response, deg=True)))
    return {"pooled_rmse_ticks": float(np.sqrt(np.mean(err ** 2))), "rmse_ticks": rms.tolist(),
            "mean_error_ticks": err.mean(axis=0).tolist(),
            "centered_rmse_ticks": np.std(err, axis=0).tolist(),
            "pooled_centered_rmse_ticks": float(np.sqrt(np.mean((err-err.mean(axis=0))**2))),
            "span_ticks": np.ptp(position, axis=0).tolist(), "amplitude_ticks": amplitudes,
            "harmonic_gain": gains, "harmonic_lag_deg": phases,
            "internal_profile_span_ticks": np.ptp(profile, axis=0).tolist(),
            "internal_profile_rmse_ticks": np.sqrt(np.mean((profile-capture.trajectory)**2, axis=0)).tolist()}


def evaluate(sim, model, params, fit_profile, capture, raw_out):
    t, inputs = simulation_inputs(model, capture, fit_profile)
    initial = get_parameters(model)
    raw = {"measured": capture.position}
    profiles = {"measured": capture.trajectory}
    for setting, parameters, control_name in (
        ("nominal_goal", initial, "goal"),
        ("nominal_profile", initial, "calculated_profile"),
        ("fitted_profile", params, "calculated_profile"),
        ("nominal_measured_profile", initial, "measured_profile"),
        ("fitted_measured_profile", params, "measured_profile"),
    ):
        control = inputs[control_name]
        raw[setting] = sim.predict(parameters[None], capture, control)[0]
        profiles[setting] = np.column_stack([np.interp(capture.time, t, col) for col in control.T])
    if raw_out:
        np.savez_compressed(raw_out, time=capture.time, goal=goal_at(capture, capture.time),
                            real_profile=capture.trajectory, predicted_profile=profiles["fitted_profile"], **raw)
    return {"log": capture.name, "log_sha256": capture.sha256, "frames": len(capture.time),
            "base_frequency_hz": capture.base_frequency_hz, "axis_frequency_hz": (
                capture.base_frequency_hz * np.arange(1, 17)).tolist(),
            "command_span_ticks": np.ptp(capture.goal, axis=0).tolist(),
            "modes": {name: metrics(capture, q, profiles[name]) for name, q in raw.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-5", type=Path, required=True)
    parser.add_argument("--train-75", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--waveforms-dir", type=Path)
    parser.add_argument("--check-half-timestep", action="store_true",
                        help="replay validation at half the timestep with parameters frozen")
    args = parser.parse_args()
    paths = [p.resolve() for p in (args.train_5, args.train_75, args.validation)]
    if len(set(paths)) != 3:
        parser.error("training and validation paths must be distinct")
    model, model_hash = load_hand_model(args.model)
    model.opt.timestep = 0.005
    train = [read_capture(p, model_hash, 0.01) for p in paths[:2]]
    def settings(c):
        return c.profile_velocity_raw, c.profile_acceleration_raw, c.servo_settings

    if len({settings(c) for c in train}) != 1:
        raise ValueError("training firmware settings differ")
    speed_delay, profile_info = profile_fit(train)
    print("profile fit", speed_delay.tolist(), profile_info, flush=True)
    sim = Simulator(model)
    # Fit the plant with recorded internal reference trajectories. The final
    # deployable comparison replaces those references with the fitted profile.
    motor_inputs = [simulation_inputs(model, c, speed_delay)[1]["measured_profile"] for c in train]
    parameters, fit = calibrate(sim, model, train, motor_inputs)
    fit["profile_rate_ticks_s"], fit["profile_delay_s"] = speed_delay.tolist()
    print("Model frozen before loading the high-frequency validation capture", flush=True)
    validation = read_capture(paths[2], model_hash, 0.015)
    if settings(validation) != settings(train[0]):
        raise ValueError("validation firmware settings differ from training")
    if validation.sha256 in {c.sha256 for c in train}:
        raise ValueError("training and validation data overlap")
    if args.waveforms_dir:
        args.waveforms_dir.mkdir(parents=True, exist_ok=True)
    result = {"model_source_sha256": model_hash, "mujoco_version": mj.__version__,
              "simulation_dt_s": model.opt.timestep, "names": list(JOINTS),
              "profile_velocity_raw": validation.profile_velocity_raw,
              "profile_acceleration_raw": validation.profile_acceleration_raw,
              "servo_settings_raw": dict(zip(("p", "i", "d", "goal_current"), validation.servo_settings, strict=True)),
              "profile_fit": profile_info, "motor_fit": fit, "train": {}}
    for name, capture in zip(("5pct", "75pct", "75pct_f24"), (*train, validation), strict=True):
        path = args.waveforms_dir / f"{name}.npz" if args.waveforms_dir else None
        report = evaluate(sim, model, parameters, speed_delay, capture, path)
        if capture is validation:
            result["validation"] = report
        else:
            result["train"][name] = report
        print(name, {k: round(v["pooled_rmse_ticks"], 3) for k, v in report["modes"].items()}, flush=True)
    if args.check_half_timestep:
        model.opt.timestep *= 0.5
        finer = evaluate(Simulator(model), model, parameters, speed_delay, validation, None)
        result["validation_fixed_parameters_dt_0p0025"] = {
            name: {k: mode[k] for k in ("pooled_rmse_ticks", "span_ticks", "rmse_ticks")}
            for name, mode in finer["modes"].items()
        }
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
