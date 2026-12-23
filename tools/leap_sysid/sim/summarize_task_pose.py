"""Summarize a guarded task-pose pilot and its per-axis excitation."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def fit_amplitude(time, values, frequencies):
    angles = 2 * np.pi * time[:, None] * frequencies
    amplitude = []
    for i, column in enumerate(values.T):
        design = np.column_stack((np.ones(len(time)), time, np.sin(angles[:, i]), np.cos(angles[:, i])))
        coefficients = np.linalg.lstsq(design, column, rcond=None)[0]
        amplitude.append(float(np.linalg.norm(coefficients[-2:])))
    return amplitude


def summarize(path):
    raw = path.read_bytes()
    events = [json.loads(line) for line in raw.splitlines()]
    pre = next(e for e in events if e["event"] == "pre")
    sim = pre["simulation"]
    frames = [e for e in events if e["event"] == "hold"]
    commands = [e for e in events if e["event"] == "command"]
    off = next((e for e in reversed(events) if e["event"] == "off"), {})
    result = dict(capture=path.name, sha256=hashlib.sha256(raw).hexdigest(), simulation=sim,
                  command_hz=pre["command_hz"], guard_hz=pre["guard_hz"],
                  completed=events[-1]["event"] == "complete",
                  torque_off_verified=off.get("verified", False),
                  abort=next((e.get("reason") for e in events if e["event"] == "abort"), None),
                  hold_frames=len(frames), commands=len(commands))
    good_frames = [e for e in frames if "clearance_m" in e]
    if not good_frames or not commands:
        return result
    time = np.array([e["t"] - commands[0]["t"] for e in good_frames])
    rows = [e["rows"] for e in good_frames]
    result.update(minimum_clearance_m=min(e["clearance_m"] for e in good_frames),
                  minimum_clearance_after_preparation_m=min(
                      (e["clearance_m"] for e, t in zip(good_frames, time, strict=True) if t >= 20),
                      default=None),
                  max_abs_current_raw=max(abs(row["cur"]) for frame in rows for row in frame),
                  max_abs_speed_raw=max(abs(row["v"]) for frame in rows for row in frame))
    design = sim["design"]
    start = design["excitation_start_s"]
    duration = design["excitation_seconds"]
    use = (time >= start + 1) & (time < start + duration - 1)
    if not result["completed"]:
        return result
    freqs = np.asarray(design["frequencies_hz"])
    measured = np.asarray([[r["q"] for r in frame] for frame in rows])
    result["excitation_center_measured_ticks"] = np.median(measured[use], axis=0).tolist()
    if pre.get("reversed_id14"):
        thumb = pre["rows"][14]
        twice_zero = thumb["q"] + thumb["motor_q"]
        result["motor_id14"] = dict(start_ticks=thumb["motor_q"],
                                    center_ticks=twice_zero - design["center_ticks"][14],
                                    measured_center_ticks=twice_zero - result["excitation_center_measured_ticks"][14])
    if design.get("waveform") == "policy_replay":
        result["position_std_ticks"] = np.std(measured[use], axis=0).tolist()
        return result
    result["excitation"] = {
        key: fit_amplitude(time[use] - start, np.asarray(values)[use], freqs)
        for key, values in (
            ("goal_ticks", [[r["goal"] for r in frame] for frame in rows]),
            ("profile_ticks", [[r["traj"] for r in frame] for frame in rows]),
            ("measured_ticks", measured),
        )
    }
    measured_amplitude = np.asarray(result["excitation"]["measured_ticks"])
    result["excitation_median_ticks"] = float(np.median(measured_amplitude))
    result["excitation_axes_at_least_5_ticks"] = int(np.sum(measured_amplitude >= 5))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--anchors", type=Path, required=True)
    parser.add_argument("--second-screen", type=Path, required=True)
    parser.add_argument("--larger-signal-screen", type=Path)
    parser.add_argument("--observed-contact", choices=("none_seen", "seen", "partially_observed"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = dict(first=summarize(args.capture), anchors=json.loads(args.anchors.read_text()),
                second=json.loads(args.second_screen.read_text()))
    data["first"]["observed_contact"] = args.observed_contact
    if args.larger_signal_screen:
        data["second_larger_signal"] = json.loads(args.larger_signal_screen.read_text())
    with args.out.open("x") as out:
        print(json.dumps(data, indent=2, allow_nan=False), file=out)


if __name__ == "__main__":
    main()
