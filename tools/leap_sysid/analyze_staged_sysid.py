"""Extract SysID coverage and limit diagnostics from a staged hand capture."""

import argparse
import json
from pathlib import Path

import numpy as np


def summarize(path):
    events = [json.loads(line) for line in path.read_text().splitlines()]
    pre = events[0]
    if pre["event"] != "pre":
        raise ValueError("capture has no preflight record")
    hz = pre["command_hz"]
    code = Path(__file__).parent / "model_joint_limits.json"
    with code.open() as stream:
        config = json.load(stream)
    model_width = np.ptp(np.asarray(config["limits_rad"]), axis=1)
    samples, inputs, current = {}, {}, -1
    last = events[-1]
    have_trial = pre["stage"] == "excitation"
    transition_seconds = pre["simulation"].get("trial", {}).get("transition_seconds", 0)
    for event in events:
        if event["event"] == "command":
            current += 1
            if current < 20 * hz:
                phase = "preparation"
            elif current < (20 + transition_seconds) * hz:
                phase = "transition"
            else:
                phase = "excitation"
            inputs.setdefault(phase, []).append(event["target"])
        elif event["event"] == "hold" and "clearance_m" in event:
            samples.setdefault(phase, []).append(event)
    phases = {}
    for phase, frames in samples.items():
        cmd = np.asarray(inputs[phase])
        centered = cmd - cmd.mean(axis=0)
        rank = int(np.linalg.matrix_rank(centered))
        rows = [frame["rows"] for frame in frames]
        q = np.asarray([[row["q"] for row in frame] for frame in rows])
        phases[phase] = {
            "frames": len(frames), "commands": len(cmd), "centered_input_rank": rank,
            "centered_input_condition": float(np.linalg.cond(centered)) if rank == 16 else None,
            "elapsed_seconds": frames[-1]["t"] - frames[0]["t"],
            "end_ticks": q[-1].tolist(), "position_span_ticks": np.ptp(q, axis=0).tolist(),
            "position_span_fraction_of_model": (np.ptp(q, axis=0) * (2*np.pi/config["ticks_per_turn"])
                                                / model_width).tolist(),
            "minimum_model_clearance_m": min(frame["clearance_m"] for frame in frames),
            "peak_abs_speed_raw": max(abs(row["v"]) for frame in rows for row in frame),
            "peak_abs_current_raw": max(abs(row["cur"]) for frame in rows for row in frame),
            "peak_temperature_c": max(row["temp"] for frame in rows for row in frame),
            "minimum_voltage_dV": min(row["voltage"] for frame in rows for row in frame),
        }
    return {"log": path.name, "trial_requested": have_trial, "outcome": last["event"],
            "abort_reason": last.get("reason"), "preflight_simulation": pre["simulation"],
            "torque_off_verified": any(e["event"] == "off" and e["verified"] for e in events),
            "settings_restored": any(e["event"] == "post" and e["restored"] for e in events),
            "phases": phases}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    output = json.dumps(summarize(args.log), indent=2, allow_nan=False)
    if args.out:
        args.out.write_text(output + "\n")
    else:
        print(output)
