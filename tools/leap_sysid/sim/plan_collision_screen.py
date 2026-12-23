"""Find and simulate staged, simultaneous LEAP motions entirely offline.

This produces candidate trajectories, never motor commands. Clearance is
checked against the repository's approximate collision primitives; it cannot
establish physical safety or validate the motor-to-model mapping.
"""

import argparse
import json
import math
from pathlib import Path

import mujoco as mj
import numpy as np

from collision_model import load_hand_model
from inspect_collisions import make_pairs

STAGES = tuple(("coverage", span, 0.01) for span in (0.05, 0.075, 0.10, 0.15, 0.20, 0.30)) + tuple(
    ("frequency", 0.05, hz) for hz in (0.01, 0.015, 0.02, 0.025, 0.05, 0.075, 0.10, 0.125, 0.1875)
)


def closest(model, data, pairs, cutoff=None):
    minimum, pair = 0.2, None
    for left, right, _ in pairs:
        dist = float(mj.mj_geomDistance(model, data, left[0], right[0], 0.2, None))
        if dist < minimum:
            minimum, pair = dist, [left[1], right[1]]
            if cutoff is not None and dist < cutoff:
                break
    return minimum, pair


def search(model, pairs, span_fraction, seed, trials, margin):
    """Conservative finite phase search; failure is not proof no path exists."""
    lo, hi = model.jnt_range.T
    # The symmetric excitation stays about zero even for asymmetric joints.
    amp = np.minimum((hi - lo) * span_fraction / 2, 0.9 * np.minimum(-lo, hi))
    frequencies = np.arange(1, 17)
    rng = np.random.default_rng(seed)
    probe = mj.MjData(model)
    anchor = np.zeros(16)
    transition_clearance = 0.2
    for attempt in range(trials):
        if attempt % 8 == 0:
            anchor = (np.zeros(16) if attempt == 0 else
                      np.clip(rng.uniform(-0.15, 0.15, 16), lo + amp, hi - amp))
            transition_clearance = 0.2
            n_transition = max(2, math.ceil(float(np.max(np.abs(anchor))) / 0.01) + 1)
            for fraction in np.linspace(0, 1, n_transition):
                probe.qpos[:] = anchor * fraction
                mj.mj_forward(model, probe)
                distance, _ = closest(model, probe, pairs, cutoff=margin)
                transition_clearance = min(transition_clearance, distance)
                if distance < margin:
                    break
        if transition_clearance < margin:
            continue
        phase = rng.uniform(0, 2 * math.pi, 16)
        best = transition_clearance
        n = max(361, math.ceil(2 * math.pi * 16 * float(np.max(amp)) / 0.01) + 1)
        for angle in np.linspace(0, 2 * math.pi, n):
            probe.qpos[:] = anchor + amp * np.sin(frequencies * angle + phase)
            mj.mj_forward(model, probe)
            distance, _ = closest(model, probe, pairs, cutoff=margin)
            best = min(best, distance)
            if distance < margin:
                break
        if best >= margin:
            return amp, frequencies, phase, attempt, best, anchor
    return None


def candidate_target(t, amp, harmonics, phase, anchor, base_hz):
    """Command at time t, with two-second ramps and one unattenuated base cycle."""
    excitation_duration = 1 / base_hz + 4.0
    if t < 2.0:
        return anchor * (t / 2.0)
    if t <= 2.0 + excitation_duration:
        elapsed = t - 2.0
        fade = min(1.0, elapsed / 2.0, (excitation_duration - elapsed) / 2.0)
        return anchor + amp * max(0.0, fade) * np.sin(
            2 * math.pi * base_hz * harmonics * elapsed + phase)
    return anchor * max(0.0, (excitation_duration + 4.0 - t) / 2.0)


def simulate(model, pairs, amp, harmonics, phase, anchor, base_hz, margin, velocity_stop_raw):
    """Replay the command envelope using the model's original PD actuators."""
    data, target_data = mj.MjData(model), mj.MjData(model)
    model.opt.timestep = 0.01
    dt = model.opt.timestep
    # Two-second zero/anchor transitions and a faded full base cycle.
    duration = 1 / base_hz + 8.0
    steps = int(math.ceil(duration / dt))
    min_cmd = min_sim = 0.2
    cmd_pair = sim_pair = None
    max_err = max_speed = 0.0
    lower, upper = model.jnt_range.T
    bounds_violations = 0
    targets, actual, applied = [], [], []
    target = np.zeros(16)
    for step in range(steps + 1):
        t = min(duration, step * dt)
        if step % 10 == 0:
            target = candidate_target(t, amp, harmonics, phase, anchor, base_hz)
            # The collector refreshes its 97-tick lead-limited target at 10 Hz.
            data.ctrl[:] = np.clip(target, data.qpos - 97 * math.tau / 4096,
                                   data.qpos + 97 * math.tau / 4096)
        target_data.qpos[:] = target
        mj.mj_forward(model, target_data)
        value, pair = closest(model, target_data, pairs)
        if value < min_cmd:
            min_cmd, cmd_pair = value, pair
        mj.mj_forward(model, data)
        value, pair = closest(model, data, pairs)
        if value < min_sim:
            min_sim, sim_pair = value, pair
        bounds_violations += bool(np.any(data.qpos < lower) or np.any(data.qpos > upper))
        max_err = max(max_err, float(np.max(np.abs(target - data.qpos))))
        max_speed = max(max_speed, float(np.max(np.abs(data.qvel))))
        targets.append(target.copy())
        actual.append(data.qpos.copy())
        if step % 10 == 0:
            applied.append(data.ctrl.copy())
        mj.mj_step(model, data)
    targets, actual = np.asarray(targets), np.asarray(actual)
    applied = np.asarray(applied)
    centered = applied - np.mean(applied, axis=0)
    rank = int(np.linalg.matrix_rank(centered))
    condition = float(np.linalg.cond(centered)) if rank == 16 else None
    joint_span = upper - lower
    warnings = {str(i): int(w.number) for i, w in enumerate(data.warning) if w.number}
    speed_raw = max_speed / (0.229 * math.tau / 60)
    collision_pass = bool(min_cmd >= margin and min_sim >= margin and not bounds_violations
                          and not warnings and rank == 16)
    velocity_pass = speed_raw <= velocity_stop_raw
    return {"duration_s": duration, "timestep_s": dt, "command_hz": 10, "steps": steps,
            "minimum_command_clearance_m": min_cmd, "minimum_sim_clearance_m": min_sim,
            "closest_command_pair": cmd_pair, "closest_sim_pair": sim_pair,
            "max_tracking_error_rad": max_err, "max_sim_speed_rad_s": max_speed,
            "max_sim_speed_raw_equivalent": speed_raw, "velocity_stop_raw": velocity_stop_raw,
            "within_velocity_guard": bool(velocity_pass), "passes_collision_and_rank": collision_pass,
            "applied_input_rank": rank, "applied_input_condition": condition,
            "target_span_fraction_per_joint": (np.ptp(targets, axis=0) / joint_span).tolist(),
            "sim_span_fraction_per_joint": (np.ptp(actual, axis=0) / joint_span).tolist(),
            "joint_limit_violating_steps": bounds_violations, "mujoco_warnings": warnings,
            "passes": bool(collision_pass and velocity_pass)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--trials", type=int, default=128)
    p.add_argument("--clearance-m", type=float, default=0.005)
    p.add_argument("--model", type=Path, help="verified compiled MJB (requires .mjb.json metadata)")
    p.add_argument("--velocity-stop-raw", type=int, default=20)
    args = p.parse_args()
    if args.trials < 1 or args.clearance_m <= 0 or args.velocity_stop_raw <= 0:
        p.error("trials, clearance and velocity stop must be positive")
    model, model_hash = load_hand_model(args.model)
    pairs = make_pairs(model)
    out = {"model_source_sha256": model_hash,
           "minimum_clearance_m": args.clearance_m, "trials_per_stage": args.trials,
           "geometry_pairs": len(pairs), "start_joint_rad": [0.0] * 16, "stages": [],
           "limitations": ["Simulation only; not a physical safety certification",
                           "Motor mapping, physical geometry, servo dynamics and real initial state unverified",
                           "10 ms sampling and approximate collision primitives may miss contacts",
                           "Does not test the real current pose to model-zero transition"]}
    for i, (suite, span, frequency) in enumerate(STAGES):
        seed = 20261223 if suite == "frequency" else 20261223 + i
        found = search(model, pairs, span, seed, args.trials, args.clearance_m)
        item = {"suite": suite, "span_fraction_requested": span, "base_frequency_hz": frequency,
                "maximum_frequency_hz": 16 * frequency}
        if found is None:
            item["status"] = "no_candidate_found"
        else:
            amp, harmonics, phase, attempt, clearance, anchor = found
            item.update({"status": "simulated", "candidate_index": attempt,
                         "amplitude_rad": amp.tolist(), "frequency_multipliers": harmonics.tolist(),
                         "phase_rad": phase.tolist(), "anchor_rad": anchor.tolist(),
                         "search_minimum_clearance_m": clearance,
                         "simulation": simulate(model, pairs, amp, harmonics, phase, anchor, frequency,
                                                args.clearance_m, args.velocity_stop_raw)})
        out["stages"].append(item)
        print(json.dumps({"stage": i, "suite": suite, "span": span, "base_hz": frequency,
                          "status": item["status"],
                          "passes": item.get("simulation", {}).get("passes")}), flush=True)
    args.out.write_text(json.dumps(out, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
