"""Recompute the coordinate baseline with identical mixed CMA inputs and held-out commands."""
import argparse
import json
from pathlib import Path

import numpy as np

from fit_wide_pose import (Capture, Simulator, VELOCITY_RAD_S, calibrate, load_hand_model,
                           load_windows, replay, require, sha, simulation_inputs, stats)


def pilot(path, digest):
    """Evaluate only recorded, readback-confirmed commands from an unloaded feedback test."""
    records = list(map(json.loads, path.open()))
    pre = records[0]
    require(pre["model_hash"] == digest and pre["reversed_id14"] and pre["reversed_id15"]
            and records[-3].get("verified") and records[-2].get("restored")
            and all(not r["torque"] for r in records[-3]["rows"]), "unexpected feedback run")
    start = next(i for i, row in enumerate(records) if row["event"] == "policy")
    samples = [records[start - 1]]
    commands = []
    for event in records[start:]:
        kind = event["event"]
        if kind == "policy":
            require(event["frame"] == len(commands), "policy frame out of order")
        elif kind == "command":
            commands.append(event)
        elif kind == "hold":
            require(all(r["torque"] and not r["hw"] and r["goal"] == t
                        for r, t in zip(event["rows"], commands[-1]["target"], strict=True)),
                    "command not confirmed")
            samples.append(event)
        elif kind != "gate":
            break
        if event.get("frame") == 39 and kind == "policy":
            raise ValueError("use the partial pilot only, exclude the return motion")
    require(0 < len(commands) < 40 and 4*(len(commands)-1) < len(samples)-1 <= 4*len(commands),
            "incomplete commands")
    def field(k):
        return np.array([[row[k] for row in s["rows"]] for s in samples])
    z = np.full(16, 2048)
    z[13] = 4096
    time = np.array([s["t"] for s in samples]) - samples[0]["t"]
    tc = np.array([0.] + [v["t"] - samples[0]["t"] for v in commands])
    goals = field("goal") - z
    require(np.array_equal(goals[1:], goals[1::4].repeat(4, axis=0)[:len(goals)-1]), "irregular pilot")
    return Capture("pilot", sha(path), time, tc, np.vstack([goals[0], goals[1::4]]), field("traj")-z,
                   field("q")-z, field("v")*VELOCITY_RAD_S, 11, 14, (600, 0, 200, 500), 0)


def compare(args):
    model, digest = load_hand_model(args.model)
    model.opt.timestep = .005
    old = json.loads(args.previous.read_text())
    runs = [json.loads(p.read_text()) for p in args.fits]
    require(len(runs) == len({r["seed"] for r in runs}) == 3, "three distinct seeds required")
    selected = min(runs, key=lambda r:r["train_rms"])["seed"]
    train, test = [], {}
    for name, path in (("S14", args.s14), ("fast", args.fast), ("sweep", args.sweep)):
        caps = load_windows(path, digest)[0]
        train.extend(caps[:2])
        test[name] = [caps[2]]
    train.append(replay(args.h2_train, digest))
    test["pooled"] = [replay(path, digest) for path in args.h2_test]
    require(len({c.sha256 for c in test["pooled"]}) == len(args.h2_test), "duplicate H2 log")
    test["live"] = [pilot(args.live, digest)]
    training = [dict(sha256=c.sha256, segment=c.name) for c in train]
    require(not any(dict(sha256=c.sha256, segment=c.name) in training
                    for group in test.values() for c in group), "train/test overlap")
    profile = old["firmware_fit"]
    weights = runs[0]["capture_weights"]
    start = np.array(old["motor_fit"]["fitted"])
    for run in runs:
        require(run["source_sha256"] == digest and run["previous_sha256"] == sha(args.previous)
                and run["training"] == training and run["capture_weights"] == weights
                and run["firmware_fit"] == profile and np.array_equal(run["motor_fit"]["fitted"][3], start[3]),
                "mismatched training conditions")
    sim = Simulator(model, parallel_count=5)
    def control(c, key):
        return simulation_inputs(model, c, profile)[1][key]
    baseline, trace = calibrate(sim, model, train, [control(c,"measured_profile") for c in train],
                                warm_start=start, capture_weights=weights, freeze_bias=True)
    params = np.stack([start, baseline]+[v["motor_fit"]["fitted"] for v in runs])
    data = {}
    for name, group in test.items():
        err = []
        for c in group:
            mask = c.time > 0 if name == "live" else (c.time >= 2) & (c.time < 24)
            pred = sim.predict(params, c, control(c,"calculated_profile"))
            err.append((pred-c.position)[:, mask])
        rmse = [stats(x)["rmse"] for x in np.concatenate(err, axis=1)]
        data[name] = dict(old=rmse[0], coordinate=rmse[1], cma=rmse[2:],
                          mean=float(np.mean(rmse[2:])), sd=float(np.std(rmse[2:], ddof=1)))
    return dict(model=digest, selected_seed=selected, training=training, weights=weights,
                validation={k:[c.sha256 for c in v] for k,v in test.items()},
                fits=[dict(seed=r["seed"], objective=r["train_rms"], generations=r["generations"],
                           population=r["population"]) for r in runs], baseline=trace, rmse_ticks=data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model","previous","s14","fast","sweep","live","h2-train","out"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--fits", type=Path, nargs=3, required=True)
    parser.add_argument("--h2-test", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    args.out.write_text(json.dumps(compare(args), indent=2, allow_nan=False)+"\n")
