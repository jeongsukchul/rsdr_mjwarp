"""Convert disjoint, closed-loop 7-tick S14 simulation commands into unloaded replay offsets."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from policy_frequency import spectrum


def select(goal, held):
    # Match the central 22 s exactly up to a constant per-joint translation
    # and encoder rounding. Reserve one second at each end for entry and exit.
    x = np.rint(goal[10:490].astype(float) * (2048 / np.pi)).astype(int)
    n = len(x)
    reserve = np.minimum(150, 7 * np.minimum(np.arange(n), np.arange(n)[::-1]))[:, None, None]
    low = (x[20:-20] - reserve[20:-20]).max(0)
    high = (x[20:-20] + reserve[20:-20]).min(0)
    feasible = np.flatnonzero(held & (low <= high).all(1))
    if len(feasible) == 0:
        raise ValueError("no intact S14 window")
    center = np.clip(np.rint(x.mean(0)).astype(int), low, high)
    raw = x - center
    bounded = np.clip(raw, -reserve, reserve)
    score = np.mean((raw - bounded) ** 2, axis=(0, 2))
    for idx in feasible[np.argsort(score[feasible])]:
        block = bounded[:, idx]
        if np.max(abs(np.diff(block, axis=0))) <= 7 and np.linalg.matrix_rank(block) == 16:
            assert np.array_equal(block[20:-20], raw[20:-20, idx])
            return int(idx), block, center[idx]
    raise ValueError("no full-rank replay")


def create(folder):
    windows, stats = [], []
    for seed in (122701, 122702, 122703):
        pair = {}
        for tag in ("stock", "bounded"):
            path = folder / f"{tag}_{seed}.npz"
            with np.load(path) as data:
                if int(data["seed"]) != seed or int(data["hz"]) != 20:
                    raise ValueError("unexpected policy record")
                goal, held = data["goal"], data["held"]
                if tag == "stock":
                    initial = data["q"][0]
                else:
                    np.testing.assert_array_equal(initial, data["q"][0])
                    if abs(np.diff(goal[:, held], axis=0)).max() * 2048 / np.pi > 7.001:
                        raise ValueError("invalid command slew")
                samples = goal[30:470, held].astype(float) * 2048 / np.pi
                step = abs(np.diff(samples, axis=0))
                pair[tag] = dict(success=int(data["success"].sum()), held=int(held.sum()), n=len(held),
                                 mean_turns=float(data["turns"].mean()), position=spectrum(samples, 20),
                                 change=spectrum(np.diff(samples, axis=0), 20),
                                 abs_step_percentiles=np.percentile(step, [50, 95, 99]).tolist(),
                                 fraction_above_7=float((step > 7.001).mean()))
                if tag == "bounded":
                    world, block, center = select(goal, held)
                    windows.append(dict(seed=seed, world=world, ref_ticks=center.tolist(),
                                        weights_sha=str(data["weights_sha"]), waveform_sha=hashlib.sha256(
                                            path.read_bytes()).hexdigest(), offsets=block.tolist()))
        stats.append(pair)
    return dict(method="s14", hz=20, windows=windows), stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    replay, summary = create(args.folder)
    args.out.write_text(json.dumps(replay, allow_nan=False))
    args.out.with_suffix(".spectrum.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
