"""Compare a torque-off, operator-held pose with nominal model geometry."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import mujoco as mj
import numpy as np

from collision_model import ROOT, load_hand_model
from inspect_collisions import make_pairs
from plan_collision_screen import closest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", type=Path)
    p.add_argument("--clearance-m", type=float, default=0.005)
    p.add_argument("--operator-separated", action="store_true")
    args = p.parse_args()
    raw = args.snapshot.read_bytes()
    captured = json.loads(raw)
    frames = captured["frames"]
    if not frames or any(len(x["rows"]) != 16 for x in frames):
        raise ValueError("expected a nonempty 16-axis passive capture")
    if any(r["torque"] or r["hw"] for x in frames for r in x["rows"]):
        raise ValueError("capture contains enabled torque or hardware error")
    ts = np.asarray([x["t"] for x in frames], dtype=float)
    if np.any(np.diff(ts) <= 0):
        raise ValueError("capture timestamps not strictly increasing")
    ticks = np.asarray([[r["q"] for r in x["rows"]] for x in frames], dtype=int)
    cfg = json.loads((ROOT / "tools/leap_sysid/model_joint_limits.json").read_text())
    zero = np.asarray(cfg["zero_ticks"], dtype=int)
    turn = cfg["ticks_per_turn"]
    zero[13] = ((int(np.median(ticks[:, 13])) + turn // 2) // turn) * turn
    model, model_hash = load_hand_model(args.model)
    if model_hash != cfg["source_sha256"]:
        raise ValueError("model and mapping contract hashes differ")
    data = mj.MjData(model)
    pairs = make_pairs(model)
    distances, counts = [], np.zeros(16, dtype=int)
    for frame in ticks:
        q = (frame - zero) * math.tau / turn
        data.qpos[:] = q
        mj.mj_forward(model, data)
        dist, geoms = closest(model, data, pairs)
        distances.append((dist, geoms))
        counts += (q < model.jnt_range[:, 0]) | (q > model.jnt_range[:, 1])
    values = np.asarray([x[0] for x in distances])
    output = {
        "snapshot": args.snapshot.name, "snapshot_sha256": hashlib.sha256(raw).hexdigest(),
        "model_source_sha256": model_hash, "operator_asserted_fingers_separated": args.operator_separated,
        "frames": len(frames), "duration_seconds": float(ts[-1] - ts[0]),
        "nominal_zero_ticks": zero.tolist(), "median_position_ticks": np.median(ticks, axis=0).tolist(),
        "position_span_ticks": np.ptp(ticks, axis=0).tolist(),
        "minimum_distance_m": float(np.min(values)), "median_distance_m": float(np.median(values)),
        "closest_pair": min(distances, key=lambda x: x[0])[1],
        "frames_with_overlap": int(np.count_nonzero(values < 0)),
        "frames_below_clearance": int(np.count_nonzero(values < args.clearance_m)),
        "clearance_m": args.clearance_m, "model_limit_violation_counts": counts.tolist(),
        "model_limit_violation_ids": np.flatnonzero(counts).tolist(),
        "limitations": ["Operator-reported separation is not a full geometric measurement",
                        "Model offsets, directions, actual mechanics and collision primitives remain unverified",
                        "The hand may move after the capture when released"]}
    args.out.write_text(json.dumps(output, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(json.dumps({k: output[k] for k in ("frames", "duration_seconds", "minimum_distance_m",
                                             "frames_with_overlap", "model_limit_violation_ids")}))


if __name__ == "__main__":
    main()
