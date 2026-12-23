"""Check a recorded torque-off pose to nominal zero without commanding hardware."""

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
    p.add_argument("--clearance-m", type=float, default=0.005)
    p.add_argument("--model", type=Path, help="verified compiled MJB (requires .mjb.json metadata)")
    args = p.parse_args()
    raw = args.snapshot.read_bytes()
    snapshot = json.loads(raw)
    if "frames" in snapshot:
        frames = snapshot["frames"]
        if not frames or any(len(x["rows"]) != 16 or any(r["torque"] or r["hw"] for r in x["rows"])
                             for x in frames):
            raise ValueError("requires a nonempty torque-off capture without hardware errors")
        rows = frames[len(frames) // 2]["rows"]
    else:
        rows = snapshot["rows"]
    if len(rows) != 16 or any(r["torque"] or r["hw"] for r in rows):
        raise ValueError("requires 16 torque-off motors with no reported hardware error")
    config = json.loads((ROOT / "tools/leap_sysid/model_joint_limits.json").read_text())
    turn = config["ticks_per_turn"]
    q_ticks = np.asarray([r["q"] for r in rows], dtype=int)
    zero = np.asarray(config["zero_ticks"], dtype=int)
    zero[13] = ((q_ticks[13] + turn // 2) // turn) * turn
    start = (q_ticks - zero) * math.tau / turn
    model, model_hash = load_hand_model(args.model)
    if model_hash != config["source_sha256"]:
        raise ValueError("motor mapping contract and collision model hashes differ")
    data = mj.MjData(model)
    pairs = make_pairs(model)
    # Check at no more than 0.01 rad per joint between points.
    n = max(1, math.ceil(float(np.max(np.abs(start))) / 0.01))
    poses = []
    out_of_range = []
    for i in range(n + 1):
        q = start * (1 - i / n)
        data.qpos[:] = q
        mj.mj_forward(model, data)
        distance, pair = closest(model, data, pairs)
        poses.append({"fraction": i / n, "distance_m": distance, "geoms": pair})
        out_of_range.append(bool(np.any(q < model.jnt_range[:, 0]) or np.any(q > model.jnt_range[:, 1])))
    result = {"snapshot_sha256": hashlib.sha256(raw).hexdigest(), "model_source_sha256": model_hash,
              "snapshot_timestamp_unix": snapshot.get("timestamp_unix"),
              "q_ticks": q_ticks.tolist(), "nominal_zero_ticks": zero.tolist(),
              "sampled_poses": len(poses), "clearance_m": args.clearance_m,
              "first_pose": poses[0], "last_pose": poses[-1],
              "minimum": min(poses, key=lambda x: x["distance_m"]),
              "overlap_poses": sum(x["distance_m"] < 0 for x in poses),
              "under_clearance_poses": sum(x["distance_m"] < args.clearance_m for x in poses),
              "model_limit_violating_poses": sum(out_of_range),
              "limitations": ["Static line interpolation, not physical actuation or dynamics",
                              "Unverified coordinate mapping, geometry, and snapshot drift",
                              "Model clearance is not proof of physical clearance"]}
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(json.dumps({k: result[k] for k in ("sampled_poses", "minimum", "overlap_poses",
                                             "under_clearance_poses", "model_limit_violating_poses")}))


if __name__ == "__main__":
    main()
