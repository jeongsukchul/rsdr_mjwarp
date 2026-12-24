"""Offline S14 applied-action check at the screened grip, including reverse playback."""

import argparse
import json
import math
from pathlib import Path

import mujoco as mj
import numpy as np
import torch

from run_s14 import Feedback, PathClearance, VELOCITY_SCALE, cfg, home
from wide_pose_sysid import ANCHOR, RATE, SCALE, VELOCITY_STOP, limits_for, load_hand_model, z


def simulate(model, weights, center, steps=40):
    zero = np.full(16, 2048)
    zero[13] = 4096
    bounds = limits_for([{"q": int(t)} for t in center])[1]
    clearance = PathClearance(model, zero, SCALE)
    policy = Feedback(weights, zero, SCALE, bounds, clearance)
    z.require(
        np.max(abs(((center - zero) * SCALE - home) / cfg["scale"])) <= 1, "start outside action range"
    )
    z.require(cfg["dt"] == 1 / RATE, "policy interval mismatch")
    data = mj.MjData(model)
    model.opt.timestep = 0.005
    data.qpos[:] = (center - zero) * SCALE
    data.ctrl[:] = data.qpos
    previous = center.copy()
    history = []
    records = []
    minimum = clearance.require_clear(center)
    peak = 0.0
    for frame in range(2 * steps + RATE * 2):
        q = zero + np.rint(data.qpos / SCALE).astype(int)
        profile = zero + np.rint(data.ctrl / SCALE).astype(int)
        rows = [
            dict(
                q=int(q[i]),
                traj=int(profile[i]),
                v=round(data.qvel[i] / VELOCITY_SCALE),
                goal=int(previous[i]),
            )
            for i in range(16)
        ]
        if frame < steps:
            history.append(previous.copy())
            goal, detail = policy.next_goal(rows, previous, frame == 0)
            z.require(detail["previous_applied_ticks"] == previous.tolist(), "applied goal mismatch")
        else:
            goal = history.pop() if history else center.copy()
            detail = {}
        policy.guard.observe(rows, goal)
        z.require(max(abs(goal - previous)) <= 7 and max(abs(goal - q)) <= 97, "following limit")
        z.require(policy.path_clear(q, goal) and policy.path_clear(profile, goal), "unsafe interpolation")
        z.require(4500 <= goal[13] <= 5060 and abs(goal[15] - q[15]) <= 36, "thumb guard")
        minimum = min(minimum, clearance.require_clear(goal))
        for _ in range(10):
            data.ctrl[:] += np.clip((goal - zero) * SCALE - data.ctrl, -0.000577625, 0.000577625)
            mj.mj_step(model, data)
            minimum = min(minimum, clearance.require_clear(data.qpos / SCALE + zero))
            peak = max(peak, float(np.max(abs(data.qvel)) / VELOCITY_SCALE))
            z.require(peak <= VELOCITY_STOP and not data.ncon, "velocity or contact")
        records.append(
            dict(
                frame=frame, goal=goal.tolist(), position=(data.qpos / SCALE + zero).tolist(), policy=detail
            )
        )
        previous = goal
    z.require(
        not any(w.number for w in data.warning) and np.array_equal(previous, center), "incomplete return"
    )
    return dict(
        minimum_mm=minimum * 1000,
        peak_speed_raw=peak,
        policy_frames=steps,
        retraced_frames=steps,
        settle_frames=2 * RATE,
        return_error_ticks=(data.qpos / SCALE + zero - center).tolist(),
        records=records,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    z.require(torch.load(args.weights, map_location="cpu", weights_only=True)["method"] == "s14", "not S14")
    center = ANCHOR.copy()
    center[13] = 4750
    model, h = load_hand_model(args.model)
    z.require(h == limits_for([{"q": int(x)} for x in center])[0]["source_sha256"], "wrong model")
    result = simulate(model, args.weights, center)
    print(result["minimum_mm"], result["peak_speed_raw"], max(map(abs, result["return_error_ticks"])))
    with args.out.open("x") as f:
        json.dump(dict(offline_only=True, center=center.tolist(), **result), f, allow_nan=False)


if __name__ == "__main__":
    main()
