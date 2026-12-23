"""Find a distinct CubeRotateZ pose that supports both SysID waveform ranges."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from task_pose_sysid import (
    Clearance, design, load_hand_model, pose_bank, predict_preparation, preparation,
    screen_motion,
)


def select_transfer(model, bank, ticks, old_center, prior):
    scale = math.tau / 4096
    zero = np.full(16, 2048)
    zero[13] = ((ticks[13] + 2048) // 4096) * 4096
    clearance = Clearance(model, zero, scale)
    low, high = model.jnt_range.T
    recovery_goal = np.maximum(ticks, zero + np.ceil((low + .05) / scale)).astype(int)
    recovery = predict_preparation(model, ticks, zero, scale, preparation(ticks, recovery_goal))
    start = np.asarray(recovery["last_ticks"])
    rng = np.random.default_rng(24)
    indices = rng.choice(len(bank), min(1800, len(bank)), replace=False)
    poses = bank[indices].copy()
    poses[:, 14] = math.radians(12)
    delta = poses - old_center
    different = (np.max(np.abs(delta), axis=1) >= math.radians(18))
    inside = np.all((poses >= low + .08) & (poses <= high - .08), axis=1)
    centers = zero + np.rint(poses / scale).astype(int)
    gaps = np.array([clearance.measure(center)[0] for center in centers])
    candidates = np.flatnonzero(different & inside & (gaps >= .007))
    for idx in candidates[np.argsort(-gaps[candidates])]:
        center = centers[idx]
        matched, design_matched = design(start, center, scale, prior, large=True,
                                         return_fraction=.25, phase_seed=21)
        if min(clearance.measure(q)[0] for q in matched[::4]) < .0053:
            continue
        for seed in (17, 21, 43, 9, 35):
            wide, design_wide = design(start, center, scale, prior, large=True, extended=True,
                                       alternate=True, return_fraction=.25, phase_seed=seed)
            if min(clearance.measure(q)[0] for q in wide[::3]) < .0053:
                continue
            try:
                nominal_matched = screen_motion(model, start, matched, zero, scale)
                profile_matched = screen_motion(model, start, matched, zero, scale, .04621 * 5 / 2)
                nominal_wide = screen_motion(model, start, wide, zero, scale)
                profile_wide = screen_motion(model, start, wide, zero, scale, .04621 * 7 / 2)
            except RuntimeError:
                continue
            return dict(
                anchors=[dict(q_rad=((center - zero) * scale).tolist(), bank_index=int(indices[idx]))],
                pose_delta_deg=np.rad2deg((center-zero)*scale - old_center).tolist(),
                matched=dict(design=design_matched, nominal=nominal_matched, profile=profile_matched),
                extended=dict(design=design_wide, nominal=nominal_wide, profile=profile_wide),
                start_ticks=ticks.tolist(),
            )
    raise RuntimeError("no distinct task pose cleared both motion designs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--previous-report", type=Path, required=True)
    parser.add_argument("--prior-summary", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    model, model_hash = load_hand_model(args.model)
    snapshot = json.loads(args.snapshot.read_text())
    if any(snapshot["torque"]) or any(snapshot["hw"]):
        parser.error("expected a fault-free, torque-off snapshot")
    previous = json.loads(args.previous_report.read_text())["large_excitation"]
    if previous["model_source_sha256"] != model_hash:
        parser.error("previous data uses a different model")
    ticks = np.asarray(snapshot["q"])
    center = np.asarray(previous["task_captures"][-1]["simulation"]["design"]["center_ticks"])
    origin = np.full(16, 2048)
    origin[13] = ((center[13] + 2048) // 4096) * 4096
    old_center = (center - origin) * (math.tau / 4096)
    prior = json.loads(args.prior_summary.read_text())["first"]["excitation"]["measured_ticks"]
    out = select_transfer(model, pose_bank(args.run), ticks, old_center, prior)
    out["model_source_sha256"] = model_hash
    with args.out.open("x") as dst:
        print(json.dumps(out, indent=2, allow_nan=False), file=dst)
    print(json.dumps({key: out[key] for key in ("pose_delta_deg", "matched", "extended")}), flush=True)


if __name__ == "__main__":
    main()
