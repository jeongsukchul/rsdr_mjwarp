"""Re-evaluate accepted wider-span candidates at increasing frequencies, offline."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from collision_model import load_hand_model
from inspect_collisions import make_pairs
from plan_collision_screen import simulate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", type=Path)
    p.add_argument("--velocity-stop-raw", type=int, default=20)
    args = p.parse_args()
    if args.velocity_stop_raw <= 0:
        p.error("velocity stop must be positive")
    raw = args.plan.read_bytes()
    plan = json.loads(raw)
    model, model_hash = load_hand_model(args.model)
    if plan["model_source_sha256"] != model_hash:
        raise ValueError("plan and collision model hashes differ")
    margin = float(plan["minimum_clearance_m"])
    pairs = make_pairs(model)
    result = {"plan_sha256": hashlib.sha256(raw).hexdigest(), "model_source_sha256": model_hash,
              "minimum_clearance_m": margin, "velocity_stop_raw": args.velocity_stop_raw,
              "stages": [], "limitations": plan["limitations"]}
    for item in plan["stages"]:
        if (item["suite"] != "coverage" or item["span_fraction_requested"] not in (0.075, 0.10)
                or not item.get("simulation", {}).get("passes")):
            continue
        amp, anchor, phase = (np.asarray(item[key], dtype=float) for key in
                              ("amplitude_rad", "anchor_rad", "phase_rad"))
        harmonics = np.asarray(item["frequency_multipliers"], dtype=float)
        if (any(x.shape != (16,) or not np.all(np.isfinite(x)) for x in (amp, anchor, phase, harmonics))
                or np.any(amp < 0) or np.any(anchor - amp < model.jnt_range[:, 0])
                or np.any(anchor + amp > model.jnt_range[:, 1])):
            raise ValueError("invalid candidate parameters")
        for frequency in (0.015, 0.020, 0.025):
            row = {"span_fraction_requested": item["span_fraction_requested"],
                   "base_frequency_hz": frequency, "maximum_frequency_hz": float(max(harmonics) * frequency),
                   "simulation": simulate(model, pairs, amp, harmonics, phase, anchor,
                                          frequency, margin, args.velocity_stop_raw)}
            result["stages"].append(row)
            print(json.dumps({"span": row["span_fraction_requested"], "base_hz": frequency,
                              "passes": row["simulation"]["passes"]}), flush=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
