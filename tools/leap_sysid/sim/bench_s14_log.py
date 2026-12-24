"""Offline timing and deterministic readback parity on an S14 feedback pilot log. No device I/O."""
import argparse
import gc
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from wide_pose_sysid import (BoundedClearance, SCALE, StrictGuard, feedback_source, limits_for,
                             load_hand_model, prepare_feedback)


def benchmark(args):
    records = list(map(json.loads, args.log.open()))
    pre = records[0]
    model, digest = load_hand_model(args.model)
    assert digest == pre["model_hash"]
    windows = pre["simulation"]
    windows["gates"] = {int(k): v for k, v in windows["gates"].items()}
    first = windows["windows"][0]["begin"]
    frames = [(records[i-1]["rows"], e) for i, e in enumerate(records) if e["event"] == "policy"]
    assert frames and all(e["frame"] == i for i, (_, e) in enumerate(frames))
    old = pre["rows"]
    preview, controller = prepare_feedback(model, args.weights, old)
    assert preview["weights_sha256"] == pre["feedback_preview"]["weights_sha256"]
    zero = np.full(16, 2048)
    zero[13] = 4096
    screen = BoundedClearance(model, zero, SCALE)
    strict = StrictGuard(limits_for(old)[1])
    reference = controller.clearance
    result = {}
    for name, geometry in (("original", reference), ("bounded", screen)):
        controller.guard.clearance = geometry
        elapsed = []
        for rep in range(args.repeats + 1):
            controller.policy.hist = None
            controller.policy.rng.manual_seed(122213)
            source = feedback_source(windows, controller)
            for i, (rows, event) in enumerate(frames):
                old_goal = event["previous_applied_ticks"]
                start = perf_counter()
                command = source(first + i, rows, old_goal, None, [])
                screen.require_clear(command)
                strict.observe(rows, command)
                duration = (perf_counter()-start)*1000
                np.testing.assert_array_equal(command, event["target_ticks"])
                if rep:
                    elapsed.append(duration)
        result[name] = dict(frames=len(elapsed), median_ms=float(np.median(elapsed)),
                            p95_ms=float(np.percentile(elapsed, 95)), max_ms=max(elapsed))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("log", "model", "weights", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    # Match staged_sysid.collect() during the bounded sampling loop.
    gc.disable()
    try:
        result = benchmark(args)
    finally:
        gc.enable()
    args.out.write_text(json.dumps(result, indent=2))
    print(result)
