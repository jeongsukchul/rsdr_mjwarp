"""Inspect a completed 16-axis run and fit a diagnostic held-out linear model."""

import argparse
import json
from pathlib import Path

import numpy as np


def analyze(path, allow_partial=False):
    events = [json.loads(line) for line in path.read_text().splitlines()]
    pre = next(e for e in events if e["event"] == "pre")
    design = next(e for e in events if e["event"] == "design")
    all_samples = [e for e in events if e["event"] == "hold"]
    post = next(e for e in events if e["event"] == "post")
    steps = pre.get("steps", 800)
    complete = events[-1]["event"] == "complete"
    off_verified = any(e["event"] == "off" and e.get("verified") for e in events)
    if not complete and allow_partial and events[-1]["event"] == "abort":
        samples = []
        for event in all_samples:
            if event.get("step") != len(samples):
                break
            samples.append(event)
    else:
        samples = all_samples
    if (not post.get("restored") or not off_verified or len(design["offsets"]) != steps
            or (not complete and not allow_partial)
            or (not complete and events[-1]["event"] != "abort")
            or (complete and len(samples) != steps) or len(samples) < 100):
        raise ValueError("Incomplete run or settings not restored")
    center = np.asarray(design["center"], dtype=float)
    cmd = np.asarray([s["target"] for s in samples], dtype=float)
    q = np.asarray([[r["q"] for r in s["rows"]] for s in samples], dtype=float)
    traj = np.asarray([[r["traj"] for r in s["rows"]] for s in samples], dtype=float)
    cur = np.asarray([[r["cur"] for r in s["rows"]] for s in samples], dtype=float)
    planned = center + np.asarray(design["offsets"][:len(samples)])
    if "lead_limit_ticks" in pre:
        requested = np.asarray([s["requested_target"] for s in samples], dtype=float)
        reference = np.asarray([s["command_reference_q"] for s in samples], dtype=float)
        bounds = np.asarray(pre["bounds_ticks"], dtype=float)
        lead = pre["lead_limit_ticks"]
        lower = np.maximum(bounds[:, 0], reference-lead)
        upper = np.minimum(bounds[:, 1], reference+lead)
        if (requested.shape != planned.shape or reference.shape != planned.shape
                or np.any(lower > upper) or not np.array_equal(requested, planned)
                or not np.array_equal(cmd, np.minimum(np.maximum(requested, lower), upper))):
            raise ValueError("Lead-limited command or planned input mismatch")
    else:
        requested = cmd
    if (cmd.shape != (len(samples), 16) or q.shape != (len(samples), 16)
            or not np.array_equal(requested, planned)
            or any(s.get("step") != i for i, s in enumerate(samples))
            or any(r["goal"] != s["target"][i] for s in samples
                   for i, r in enumerate(s["rows"]))):
        raise ValueError("Command or sample sequence mismatch")
    if pre.get("coverage") == 0.5:
        bounds = np.asarray(pre["bounds_ticks"], dtype=float)
        if (bounds.shape != (16, 2) or np.any(q < bounds[:, 0])
                or np.any(q > bounds[:, 1]) or np.any(traj < bounds[:, 0])
                or np.any(traj > bounds[:, 1]) or np.any(cmd < bounds[:, 0])
                or np.any(cmd > bounds[:, 1])):
            raise ValueError("Recorded sample outside nominal model bounds")

    # One-step state prediction diagnostic, evaluated on a later time segment.
    x = np.column_stack((q[:-1]-center, cmd[:-1]-center, np.ones(len(q)-1)))
    y = q[1:]-center
    split = int(len(x)*0.7)
    rank = int(np.linalg.matrix_rank(x[:split]))
    input_rank = int(np.linalg.matrix_rank(cmd-center))
    result = {"log": str(path), "seed": pre["seed"], "samples": len(samples),
              "status": "complete" if complete else "partial",
              "expected_samples": steps,
              "abort_reason": None if complete else events[-1].get("reason"),
              "excluded_failed_frames": len(all_samples)-len(samples),
              "off_verified": off_verified, "settings_restored": bool(post.get("restored")),
              "failed_frame_read_ms": (all_samples[len(samples)].get("read_ms")
                                       if len(samples) < len(all_samples) else None),
              "amplitudes_ticks": pre.get("amplitudes_ticks", [pre["amplitude"]]*16),
              "recording_hz": pre["hz"], "guard_hz": pre.get("guard_hz", pre["hz"]),
              "duration_seconds": samples[-1]["t"]-samples[0]["t"],
              "max_read_ms": max(s["read_ms"] for s in samples),
              "max_sample_gap_ms": max((b["t"]-a["t"])*1000
                                       for a, b in zip(samples, samples[1:])),
              "input_rank": input_rank,
              "input_condition": float(np.linalg.cond(cmd-center)) if input_rank == 16 else None,
              "regression_rank": rank, "regression_columns": x.shape[1],
              "regression_condition": float(np.linalg.cond(x[:split])) if rank == x.shape[1] else None,
              "heldout_persistence_rmse_ticks": np.sqrt(np.mean(
                  (q[split:-1]-q[split+1:])**2, axis=0)).tolist(),
              "heldout_center_rmse_ticks": np.sqrt(np.mean(
                  (center-q[split+1:])**2, axis=0)).tolist(),
              "command_position_rmse_ticks": np.sqrt(np.mean((cmd-q)**2, axis=0)).tolist(),
              "requested_applied_differing_frames": int(np.any(cmd != requested, axis=1).sum()),
              "peak_abs_command_position_error_ticks": np.max(np.abs(cmd-q), axis=0).tolist(),
              "trajectory_position_rmse_ticks": np.sqrt(np.mean((traj-q)**2, axis=0)).tolist(),
              "peak_abs_current_raw": np.max(np.abs(cur), axis=0).astype(int).tolist(),
              "min_current_raw": np.min(cur, axis=0).astype(int).tolist(),
              "max_current_raw": np.max(cur, axis=0).astype(int).tolist(),
              "peak_abs_trajectory_offset_ticks": np.max(np.abs(traj-center), axis=0).tolist(),
              "position_range_ticks": (np.max(q, axis=0)-np.min(q, axis=0)).tolist(),
              "peak_abs_position_offset_ticks": np.max(np.abs(q-center), axis=0).tolist(),
              "peak_temperature_c": max(r["temp"] for s in samples for r in s["rows"]),
              "model": None, "regularized_diagnostic": None}
    if len(samples) < len(all_samples):
        failed = all_samples[len(samples)]
        result["failed_frame"] = {"t": failed["t"], "read_ms": failed["read_ms"],
                                  "voltage_dV": [r["voltage"] for r in failed["rows"]],
                                  "current_raw": [r["cur"] for r in failed["rows"]],
                                  "velocity_raw": [r["v"] for r in failed["rows"]],
                                  "q": [r["q"] for r in failed["rows"]],
                                  "traj": [r["traj"] for r in failed["rows"]],
                                  "target": failed["target"]}
        if pre.get("coverage") == 0.5:
            result["failed_frame_model_violations"] = [
                {"id": i, "field": key, "value": value}
                for i, row in enumerate(failed["rows"])
                for key, value in (("q", row["q"]), ("traj", row["traj"]),
                                   ("target", failed["target"][i]))
                if not bounds[i, 0] <= value <= bounds[i, 1]]
    if pre.get("coverage") == 0.5:
        middle = np.asarray(pre["central_50_ticks"], dtype=float)
        low = np.maximum(np.min(q, axis=0), middle[:, 0])
        high = np.minimum(np.max(q, axis=0), middle[:, 1])
        result["observed_position_span_fraction_of_model"] = (
            (np.max(q, axis=0)-np.min(q, axis=0)) / (bounds[:, 1]-bounds[:, 0])).tolist()
        result["observed_middle_span_fraction_of_model"] = (
            np.maximum(0, high-low) / (bounds[:, 1]-bounds[:, 0])).tolist()
    epoch_steps = pre["epoch_steps"]
    hz = pre["hz"]
    if epoch_steps >= hz:
        dwell_mask = np.asarray([s["step"] % epoch_steps >= epoch_steps-hz for s in samples])
        if np.any(dwell_mask):
            result["last_second_per_epoch_samples"] = int(np.sum(dwell_mask))
            result["last_second_per_epoch_command_position_rmse_ticks"] = np.sqrt(
                np.mean((cmd[dwell_mask]-q[dwell_mask])**2, axis=0)).tolist()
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
    result["mean_heldout_persistence_rmse_ticks"] = float(np.mean(
        result["heldout_persistence_rmse_ticks"]))
    if rank == x.shape[1]:
        weights = np.linalg.lstsq(x[:split], y[:split], rcond=None)[0]
        ols_weights = weights.copy()
        pred = x[split:] @ weights
        model_rmse = np.sqrt(np.mean((pred-y[split:])**2, axis=0))
        result["model"] = {"type": "linear_one_step_diagnostic", "train_fraction": 0.7,
                           "heldout_rmse_ticks": model_rmse.tolist(),
                           "mean_heldout_rmse_ticks": float(np.mean(model_rmse)),
                           "coefficients": weights.tolist()}
        # Predict change from persistence; select regularization on a later
        # portion of training, leaving the final 30% untouched for evaluation.
        val_start = int(split*0.8)
        delta = y - x[:, :16]
        x_fit, y_fit = x[:val_start], delta[:val_start]
        best = np.mean(delta[val_start:split]**2, axis=0)
        selected = [None] * 16  # No correction is the persistence baseline.
        for alpha in (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0):
            weights = np.linalg.solve(x_fit.T @ x_fit + alpha*np.eye(x.shape[1]),
                                      x_fit.T @ y_fit)
            mse = np.mean((x[val_start:split] @ weights-delta[val_start:split])**2, axis=0)
            for i in range(16):
                if mse[i] < best[i]:
                    best[i] = mse[i]
                    selected[i] = alpha
        weights = np.zeros((x.shape[1], 16))
        for alpha in {a for a in selected if a is not None}:
            candidate = np.linalg.solve(x[:split].T @ x[:split] + alpha*np.eye(x.shape[1]),
                                        x[:split].T @ delta[:split])
            for i, value in enumerate(selected):
                if value == alpha:
                    weights[:, i] = candidate[:, i]
        prediction = x[split:, :16] + x[split:] @ weights
        ridge_rmse = np.sqrt(np.mean((prediction-y[split:])**2, axis=0))
        result["regularized_diagnostic"] = {
            "type": "ridge_delta_or_persistence", "selected_alpha": selected,
            "validation_fraction_of_training": 0.2,
            "heldout_rmse_ticks": ridge_rmse.tolist(),
            "mean_heldout_rmse_ticks": float(np.mean(ridge_rmse)),
            "coefficients": weights.tolist()}
        result["multi_step_diagnostic"] = {}
        horizons = (round(0.1*hz), round(0.5*hz))
        result["prediction_horizons_seconds"] = {str(h): h/hz for h in horizons}
        for horizon in horizons:
            errors = {"persistence": [], "linear": [], "ridge_delta": []}
            for t in range(split, len(q)-horizon):
                initial = q[t]-center
                ols_state = initial.copy()
                ridge_state = initial.copy()
                for j in range(horizon):
                    u = cmd[t+j]-center
                    ols_state = np.r_[ols_state, u, 1.0] @ ols_weights
                    ridge_state = ridge_state + np.r_[ridge_state, u, 1.0] @ weights
                expected = q[t+horizon]-center
                errors["persistence"].append(initial-expected)
                errors["linear"].append(ols_state-expected)
                errors["ridge_delta"].append(ridge_state-expected)
            item = {}
            for name, values in errors.items():
                rmse = np.sqrt(np.mean(np.asarray(values)**2, axis=0))
                item[name] = {"axis_rmse_ticks": rmse.tolist(),
                              "mean_axis_rmse_ticks": float(np.mean(rmse))}
            result["multi_step_diagnostic"][str(horizon)] = item
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--allow-partial", action="store_true",
                        help="diagnose valid prefix of an aborted run after verified OFF")
    args = parser.parse_args()
    output = json.dumps(analyze(args.log, args.allow_partial), ensure_ascii=False, indent=2, allow_nan=False)
    if args.out:
        args.out.write_text(output + "\n")
    print(output)
