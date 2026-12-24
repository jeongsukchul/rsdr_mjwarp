"""Offline bounded CMA-ES fit for S14. Requires cmaes==0.13.1 in addition to the simulator."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from cmaes import CMA

from fit_wide_pose import load_windows, replay, sha
from fit_staged_mujoco import Simulator, apply_parameters, get_parameters, load_hand_model, simulation_inputs


def fit(args):
    model, digest = load_hand_model(args.model)
    model.opt.timestep = 0.005
    original = json.loads(args.previous.read_text())
    if original["source_sha256"] != digest or args.population < 4 or args.generations < 1:
        raise ValueError("invalid model or search budget")
    caps = load_windows(args.log, digest)[0][:2]
    for extra in args.extra:
        caps.extend(load_windows(extra, digest)[0][:2])
    weights = [1 / len(caps)] * len(caps)
    if args.policy_train:
        # Balance the S14, swept SysID and H2 families independently of log count.
        h2_weight = 1 / (3 if args.extra else 2)
        weights = [h2_weight / 2] * 2
        if args.extra:
            weights.extend([h2_weight / (2 * len(args.extra))] * (2 * len(args.extra)))
        caps.append(replay(args.policy_train, digest))
        weights.append(h2_weight)
    if len({(c.sha256, c.name) for c in caps}) != len(caps):
        raise ValueError("duplicate capture")
    profile = original["firmware_fit"]
    inputs = [simulation_inputs(model, c, profile)[1]["measured_profile"] for c in caps]
    start = np.asarray(original["motor_fit"]["fitted"])
    nominal = get_parameters(model)
    # Same physical bounds, regularizer and fixed bias as fit_staged_mujoco.calibrate.
    unit = np.array([1.25, 0.11, 0.014, 0.025])[:, None]
    limits = np.array([[0.6, 8.0], [0.015, 0.45], [0.0005, 0.06]])
    bounds = ((limits[:, None, :] - start[:3, :, None]) / unit[:3, :, None]).reshape(48, 2)
    solver = CMA(mean=np.zeros(48), sigma=0.24, bounds=bounds, population_size=args.population,
                 seed=args.seed)
    sim = Simulator(model, parallel_count=args.population)

    def objective(x):
        candidates = np.repeat(start[None], len(x), axis=0)
        candidates[:, :3] += x.reshape(-1, 3, 16) * unit[:3]
        prior = np.square((candidates - nominal) / unit).sum(axis=1) * 0.15
        loss = np.average([np.mean((sim.predict(candidates, c, u) - c.position) ** 2, axis=1)
                           for c, u in zip(caps, inputs, strict=True)], axis=0, weights=weights)
        return np.mean(loss + prior, axis=1), candidates

    args.out.mkdir(exist_ok=False, parents=True)
    best = start.copy()
    score = float(objective(np.zeros((1, 48)))[0][0])
    history = [score ** 0.5]
    for generation in range(args.generations):
        x = np.stack([solver.ask() for _ in range(args.population)])
        values, params = objective(x)
        solver.tell(list(zip(x, values, strict=True)))
        index = np.argmin(values)
        if values[index] < score:
            best, score = params[index].copy(), float(values[index])
        history.append(score ** 0.5)
        if generation % 10 == 0:
            print(args.seed, generation + 1, history[-1], flush=True)
        if solver.should_stop():
            break
    values, params = objective(solver.mean[None])
    if values[0] < score:
        best, score = params[0], float(values[0])
    if not np.array_equal(start[3], best[3]) or not np.isfinite(best).all():
        raise RuntimeError("invalid fitted parameters")
    out = args.out / "refit.mjb"
    apply_parameters(model, best)
    mj.mj_saveModel(model, str(out))
    info = dict(source_sha256=digest, binary_sha256=sha(out), mujoco_version=mj.__version__,
                offline_only=True, dt_s=0.005)
    out.with_suffix(".mjb.json").write_text(json.dumps(info, indent=2))
    np.testing.assert_array_equal(get_parameters(load_hand_model(out)[0]), best)
    result = dict(**info, joints=original["joints"], training=[dict(sha256=c.sha256, segment=c.name)
                  for c in caps], previous_sha256=sha(args.previous), seed=args.seed, optimizer="CMA-ES",
                  capture_weights=weights, population=args.population, generations=len(history)-1, train_trace=history,
                  train_rms=score**0.5, firmware_fit=profile, torque_bias_fixed=True,
                  motor_fit=dict(fitted=best.tolist()))
    (args.out / "fit.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print("complete", args.seed, result["train_rms"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "log", "previous", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--extra", type=Path, action="append", default=[],
                        help="Additional SysID captures, poses 1 and 2 only")
    parser.add_argument("--policy-train", type=Path, help="Separate H2 training replay")
    parser.add_argument("--population", type=int, default=12)
    parser.add_argument("--generations", type=int, default=90)
    fit(parser.parse_args())
