"""Summarize a completed torque-off LEAP voltage readback."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "hardware"))
from model_limits import limits_for


def analyze(path):
    events = [json.loads(line) for line in path.read_text().splitlines()]
    samples = [e for e in events if e["event"] == "sample"]
    if (not events or events[-1]["event"] != "end" or not samples
            or events[-1]["frames"] != len(samples)
            or any(len(e["rows"]) != 16 for e in samples)
            or any(r["torque"] or r["hw"] for e in samples for r in e["rows"])):
        raise ValueError("Incomplete readback or non-idle actuator")
    rows = samples[-1]["rows"]
    cfg, bounds = limits_for(rows)
    return {"log": str(path), "frames": len(samples),
            "duration_seconds": samples[-1]["t"]-samples[0]["t"],
            "min_voltage_dV": [min(e["rows"][i]["voltage"] for e in samples) for i in range(16)],
            "max_voltage_dV": [max(e["rows"][i]["voltage"] for e in samples) for i in range(16)],
            "last_q": [r["q"] for r in rows],
            "last_outside_model": [{"id": i, "name": cfg["names"][i], "q": r["q"],
                                    "bounds": bounds[i]} for i, r in enumerate(rows)
                                   if not bounds[i][0] <= r["q"] <= bounds[i][1]],
            "all_torque_off": True, "all_hardware_error_clear": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    text = json.dumps(analyze(args.log), ensure_ascii=False, indent=2)
    if args.out:
        args.out.write_text(text+"\n")
    print(text)
