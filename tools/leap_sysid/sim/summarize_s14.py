"""Audit applied-goal feedback and the encoder-step cap from an S14 pilot log."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def summarize(path, contract):
    raw = path.read_bytes()
    events = [json.loads(line) for line in raw.splitlines()]
    pre = next(e for e in events if e["event"] == "pre")
    zero = np.asarray(contract["zero"]).copy()
    zero[13] = ((pre["rows"][13]["q"] + 2048) // 4096) * 4096
    scale = math.tau / 4096
    last_command = np.asarray([r["q"] for r in pre["rows"]])
    largest_step = 0
    last_rows = None
    pending = None
    policy_samples = 0
    motion, timing, sent, policy_clearance = [], [], [], []
    digest = hashlib.sha256(raw).hexdigest()
    for event in events:
        stage = event["event"]
        if stage in ("enabled", "hold"):
            last_rows = event["rows"]
            if stage == "hold" and policy_samples:
                if "clearance_m" in event:
                    policy_clearance.append(event["clearance_m"])
                policy_samples -= 1
            if pending is not None:
                applied = [r["goal"] for r in last_rows]
                if applied != pending["target_ticks"]:
                    raise ValueError("recorded applied goal differs from filtered S14 target")
                if last_rows[14]["motor_goal"] != 2 * zero[14] - applied[14]:
                    raise ValueError("ID 14 direction proof is missing")
                motion.append([r["q"] for r in last_rows])
                timing.append(pending["compute_ms"])
                sent.append(applied)
                pending = None
        elif stage == "policy":
            applied = np.array([r["goal"] for r in last_rows])
            if not np.array_equal(applied, event["previous_applied_ticks"]):
                raise ValueError("policy observation differs from previous motor readback")
            encoded = ((applied - zero) * scale - contract["home"]) / contract["scale"]
            np.testing.assert_allclose(event["previous_action"], encoded, rtol=0, atol=1e-12)
            pending = event
            policy_samples = pre["guard_hz"] // pre["command_hz"]
        elif stage == "command":
            current = np.asarray(event["target"])
            largest_step = max(largest_step, int(np.max(np.abs(current - last_command))))
            last_command = current
    if largest_step > pre["max_step_ticks"]:
        raise ValueError("command trace exceeds the per-cycle slew cap")
    hold = [e for e in events if e["event"] == "hold" and "clearance_m" in e]
    result = dict(capture=path.name, sha256=digest, completed=events[-1]["event"] == "complete",
                  preflight=pre["preflight"], command_hz=pre["command_hz"], guard_hz=pre["guard_hz"],
                  slew_cap_ticks=pre["max_step_ticks"], largest_step_ticks=largest_step,
                  feedback_frames=sum(e["event"] == "policy" for e in events), confirmed_applied_frames=len(sent),
                  torque_off_verified=any(e["event"] == "off" and e["verified"] for e in events),
                  settings_restored=any(e["event"] == "post" and e["restored"] for e in events),
                  abort=next((e["reason"] for e in events if e["event"] == "abort"), None))
    if sent:
        result.update(position_span_ticks=np.ptp(motion, axis=0).tolist(),
                      compute_p95_ms=float(np.percentile(timing, 95)),
                      commanded_distinct_frames=len({tuple(q) for q in sent}),
                      id14_motor_goal_span_ticks=int(np.ptp(np.asarray(sent)[:, 14])))
    if hold:
        sample_times = [e["t"] for e in events if e["event"] == "hold"]
        result.update(max_abs_current_raw=max(abs(r["cur"]) for e in hold for r in e["rows"]),
                      max_abs_speed_raw=max(abs(r["v"]) for e in hold for r in e["rows"]),
                      minimum_clearance_m=min(e["clearance_m"] for e in hold),
                      minimum_policy_clearance_m=min(policy_clearance, default=None),
                      max_hold_gap_ms=float(1000 * np.max(np.diff(sample_times), initial=0)))
    return result


def benchmark(path, model_path, weights):
    import torch
    from run_s14 import Feedback, PathClearance, load_hand_model, limits_for, z

    torch.set_num_threads(1)
    events = [json.loads(line) for line in path.read_text().splitlines()]
    pre = events[0]
    model, model_hash = load_hand_model(model_path)
    if model_hash != pre["model_hash"] or hashlib.sha256(weights.read_bytes()).hexdigest() != pre["weights_sha256"]:
        raise ValueError("benchmark requires the captured collision model and weights")
    original = pre["rows"]
    _, bounds = limits_for(original)
    zero = np.asarray([z.zero(i, row["q"]) for i, row in enumerate(original)])
    scale = math.tau / 4096

    class ExactPathClearance(PathClearance):
        def safe(self, ticks):
            return self.measure(ticks)[0] >= .005

    timings = {}
    for method in (ExactPathClearance, PathClearance):
        feedback = Feedback(weights, zero, scale, bounds, method(model, zero, scale))
        times = []
        for event in events:
            if event["event"] in ("enabled", "hold"):
                rows = event["rows"]
            elif event["event"] == "policy":
                goal, stats = feedback.next_goal(rows, event["previous_applied_ticks"], event["frame"] == 0)
                if not np.array_equal(goal, event["target_ticks"]):
                    raise ValueError("collision optimization changed a recorded policy goal")
                times.append(stats["compute_ms"])
        if not times:
            raise ValueError("benchmark requires captured policy frames")
        timings[method.__name__] = float(np.percentile(times, 95))
    return dict(frames=len(times), same_applied_targets=True,
                exact_path_p95_ms=timings["ExactPathClearance"], optimized_path_p95_ms=timings["PathClearance"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--idle-snapshot", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--weights", type=Path)
    args = parser.parse_args()
    contract_path = Path(__file__).resolve().parents[1] / "results/contract.json"
    result = summarize(args.capture, json.loads(contract_path.read_text()))
    if args.idle_snapshot:
        result["post_abort_read_only"] = json.loads(args.idle_snapshot.read_text())
    if args.model and args.weights:
        result["offline_benchmark"] = benchmark(args.capture, args.model, args.weights)
    with args.out.open("x") as out:
        print(json.dumps(result, indent=2, allow_nan=False), file=out)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
