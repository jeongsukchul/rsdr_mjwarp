"""Kinematic, offline collision screening of a recorded 16-axis SysID run.

Checks cross-finger collision primitives and distal finger-to-palm primitives
directly, including a thumb collision primitive disabled in the source MJCF.
This is not a physical clearance certification or a dynamics simulation.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import mujoco as mj
import numpy as np

from collision_model import ASSET, JOINTS, ROOT, load_hand_model

LOG_SCALE = math.tau / 4096


def make_pairs(model):
    fingers, palm = [], []
    for i in range(model.ngeom):
        name = mj.mj_id2name(model, mj.mjtObj.mjOBJ_GEOM, i) or ""
        body = mj.mj_id2name(model, mj.mjtObj.mjOBJ_BODY, model.geom_bodyid[i]) or ""
        collision = "collision" in name or name in ("if_tip", "mf_tip", "rf_tip", "th_tip")
        if not collision:
            continue
        entry = (i, name, body, bool(model.geom_contype[i] or model.geom_conaffinity[i]))
        if name.startswith(("if_", "mf_", "rf_", "th_")):
            fingers.append(entry)
        elif body == "palm":
            palm.append(entry)
    pairs = []
    for j, left in enumerate(fingers):
        for right in fingers[j + 1:]:
            if left[1][:2] != right[1][:2]:
                pairs.append((left, right, "cross_finger"))
        # The proximal links attach to the palm and intentionally overlap it.
        if left[2] in ("if_ds", "mf_ds", "rf_ds", "th_ds", "th_px"):
            pairs.extend((left, right, "finger_palm") for right in palm)
    if not pairs:
        raise ValueError("no hand collision geometry found")
    return pairs


def inspect(log_path, max_joint_step_rad=0.02, clearance_m=0.005, model_path=None):
    if max_joint_step_rad <= 0 or clearance_m < 0:
        raise ValueError("invalid interpolation step or clearance")
    raw = log_path.read_bytes()
    events = [json.loads(line) for line in raw.splitlines()]
    pre = next(e for e in events if e["event"] == "pre")
    model, model_hash = load_hand_model(model_path)
    if model_hash != pre.get("source_sha256"):
        raise ValueError("log and collision model XML hashes differ")
    design = next(e for e in events if e["event"] == "design")
    center = np.asarray(design["center"], dtype=float)
    frames = [e for e in events if e["event"] == "hold"]
    if center.shape != (16,) or not frames:
        raise ValueError("expected coverage log with a 16-axis center and hold frames")
    qadr = []
    for name in JOINTS:
        jid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, name)
        if jid < 0:
            raise ValueError(f"missing model joint {name}")
        qadr.append(model.jnt_qposadr[jid])
    data = mj.MjData(model)
    pairs = make_pairs(model)

    def screen(field):
        summaries = {}
        evaluated = overlaps = near = 0
        first = None
        prior_q = prior_t = None
        for frame in frames:
            ticks = ([r["q"] for r in frame["rows"]] if field == "measured"
                     else frame["target"])
            q = (np.asarray(ticks, dtype=float) - center) * LOG_SCALE
            if q.shape != (16,) or not np.all(np.isfinite(q)):
                raise ValueError("invalid 16-axis sample")
            t = float(frame["t"])
            if prior_q is None:
                points = [(t, q)]
            else:
                n = max(1, math.ceil(float(np.max(np.abs(q - prior_q))) / max_joint_step_rad))
                points = [(prior_t + (t - prior_t) * k / n,
                           prior_q + (q - prior_q) * k / n) for k in range(1, n + 1)]
            for ts, values in points:
                data.qpos[qadr] = values
                mj.mj_forward(model, data)
                evaluated += 1
                any_overlap = any_near = False
                for left, right, category in pairs:
                    dist = float(mj.mj_geomDistance(model, data, left[0], right[0], 0.2, None))
                    if not math.isfinite(dist):
                        raise ValueError("non-finite geometry distance")
                    if dist < clearance_m:
                        any_near = True
                    if dist < 0:
                        any_overlap = True
                        if first is None:
                            first = {"time_s": ts, "geoms": [left[1], right[1]],
                                     "distance_m": dist, "category": category}
                    key = (left[1], right[1])
                    if key not in summaries or dist < summaries[key]["minimum_distance_m"]:
                        summaries[key] = {"geoms": list(key), "category": category,
                                          "minimum_distance_m": dist, "time_s": ts,
                                          "disabled_in_mjcf": not (left[3] and right[3])}
                overlaps += any_overlap
                near += any_near
            prior_q, prior_t = q, t
        ranked = sorted(summaries.values(), key=lambda x: x["minimum_distance_m"])
        return {"evaluated_poses": evaluated, "poses_with_overlap": overlaps,
                "poses_under_clearance": near, "first_overlap": first,
                "minimum_distance_m": ranked[0]["minimum_distance_m"],
                "closest_pairs": ranked[:20]}

    return {
        "log": log_path.name, "log_sha256": hashlib.sha256(raw).hexdigest(),
        "model_source_sha256": model_hash,
        "conversion": "nominal model_joint_limits.json motor order and design center; no sign calibration",
        "recorded_hold_frames": len(frames), "max_joint_interpolation_step_rad": max_joint_step_rad,
        "clearance_m": clearance_m, "geometry_pairs": len(pairs),
        "disabled_geometry_included": sorted({entry[1] for p in pairs for entry in p[:2] if not entry[3]}),
        "measured": screen("measured"), "sent_targets": screen("target"),
        "limitations": ["Kinematic primitive geometry, not dynamic replay or hardware certification",
                        "10Hz recorded frames and linear interpolation may miss intermediate motion",
                        "Motor-to-model direction, offsets and physical geometry are not fully validated",
                        "Palm checks exclude attached proximal links; external objects are absent"],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("log", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--clearance-m", type=float, default=0.005)
    p.add_argument("--max-joint-step-rad", type=float, default=0.02)
    p.add_argument("--model", type=Path, help="verified compiled MJB (requires .mjb.json metadata)")
    args = p.parse_args()
    report = inspect(args.log, args.max_joint_step_rad, args.clearance_m, args.model)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(json.dumps({k: report[k] for k in ("recorded_hold_frames", "geometry_pairs", "disabled_geometry_included")}, ensure_ascii=False))
    for k in ("measured", "sent_targets"):
        print(k, json.dumps({name: report[k][name] for name in
                            ("evaluated_poses", "poses_with_overlap", "minimum_distance_m", "first_overlap")}))


if __name__ == "__main__":
    main()
