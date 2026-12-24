"""Compare fixed-bias motor fits using held-out LEAP poses and historical H2 replay. Offline only."""

import argparse
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from collision_model import JOINTS, load_hand_model
from fit_staged_mujoco import (
    Capture,
    VELOCITY_RAD_S,
    Simulator,
    apply_parameters,
    calibrate,
    get_parameters,
    simulation_inputs,
)
from fit_task_pose import read_task_capture


def require(test, error):
    if not test:
        raise ValueError(error)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_windows(path, model_hash):
    with path.open() as src:
        events = list(map(json.loads, src))
    pre = events[0]
    require(
        pre["event"] == "pre"
        and pre["model_hash"] == model_hash
        and pre["reversed_id14"]
        and pre["reversed_id15"]
        and (pre["command_hz"], pre["guard_hz"]) == (20, 80),
        "unrecognized mapping or sampling rate",
    )
    # Only allow an explicitly identified retreat tracking stop after all three windows.
    status = events[-1]
    finished = status["event"] == "complete"
    if status["event"] == "abort" and status.get("reason", "").startswith(
        "RuntimeError(('stage tracking', 'retreat',"
    ):
        finished = sum(e["event"] == "command" for e in events) == pre["simulation"]["thumb_return_frame"]
    require(
        finished
        and [e["event"] for e in events[-3:-1]] == ["off", "post"]
        and events[-3]["verified"]
        and events[-2]["restored"]
        and all(not r["torque"] for r in events[-3]["rows"]),
        "incomplete run",
    )
    hold = [e for e in events if e["event"] == "hold"]
    cmds = [e for e in events if e["event"] == "command"]
    require(
        len(hold) == 4 * len(cmds) and all(e["clearance_m"] >= 0.005 for e in hold), "incomplete frames"
    )
    require(
        all(r["torque"] == 1 and not r["hw"] for e in hold for r in e["rows"]), "unpowered or faulted frame"
    )
    require(
        all(
            r[k] + r["motor_" + k] == 4096
            for e in hold
            for r in e["rows"][14:]
            for k in ("q", "goal", "traj")
        ),
        "thumb convention",
    )
    zero = np.full(16, 2048)
    zero[13] = 4096
    digest = sha(path)
    windows = pre["simulation"]["windows"]
    require(len(windows) == 3, "need three poses")
    caps = []
    for i, w in enumerate(windows):
        start, stop = w["begin"] - 20, w["end"] + 20
        require(
            start >= 0
            and stop <= len(cmds)
            and stop - start == 520
            and (not i or start >= windows[i - 1]["end"] + 20),
            "invalid or overlapping windows",
        )
        samples = hold[4 * start : 4 * stop]

        def field(key):
            return np.array([[r[key] for r in e["rows"]] for e in samples])

        goal = np.array([c["target"] for c in cmds[start:stop]])
        t0 = samples[0]["t"]
        ts = np.array([e["t"] - t0 for e in samples])
        tc = np.array([c["t"] - t0 for c in cmds[start:stop]])
        require(
            np.all(np.diff(ts) > 0)
            and np.max(np.diff(ts)) < 0.030
            and np.all(np.diff(tc) > 0)
            and np.array_equal(goal.repeat(4, axis=0), field("goal")),
            "timing or command mismatch",
        )
        settings = {
            tuple(r[k] for k in ("speed", "acc", "p", "i", "d", "gc")) for e in samples for r in e["rows"]
        }
        require(settings == {(11, 14, 600, 0, 200, 500)}, "servo settings changed")
        caps.append(
            Capture(
                "pose" + str(i + 1),
                digest,
                ts,
                tc,
                goal - zero,
                field("traj") - zero,
                field("q") - zero,
                field("v") * VELOCITY_RAD_S,
                11,
                14,
                (600, 0, 200, 500),
                0,
            )
        )
    return caps, status


def replay(path, h):
    cap, seconds, _ = read_task_capture(path, h, True)
    with path.open() as fp:
        pre = json.loads(next(fp))
    require(
        seconds == 24 and pre["simulation"]["design"]["waveform"] == "policy_replay", "expected H2 replay"
    )
    if not pre.get("reversed_id15", False):
        for values in (cap.position, cap.goal, cap.trajectory, cap.velocity):
            values[:, 15] *= -1
    cap.name = "H2"
    return cap


def stats(error):
    require(np.isfinite(error).all(), "nonfinite comparison")
    return dict(
        rmse=float(np.sqrt(np.mean(error**2))),
        mae=float(np.mean(abs(error))),
        axis_rmse=np.sqrt(np.mean(error**2, axis=0)).tolist(),
        centered=float(np.sqrt(np.mean(np.var(error, axis=0)))),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "previous", "log", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--policy-train", type=Path)
    parser.add_argument(
        "--extra",
        type=Path,
        action="append",
        default=[],
        help="Other completed captures, poses 1 and 2 only",
    )
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    model, h = load_hand_model(args.model)
    model.opt.timestep = 0.005
    previous = json.loads(args.previous.read_text())
    require(previous["source_sha256"] == h and tuple(previous["joints"]) == JOINTS, "wrong previous model")
    old = np.asarray(previous["motor_fit"]["fitted"])
    profile = previous["firmware_fit"]
    sim = Simulator(model)
    poses, last = load_windows(args.log, h)
    train = poses[:2]
    for log in args.extra:
        train += load_windows(log, h)[0][:2]
    require(len({(c.sha256, c.name) for c in train}) == len(train), "duplicate input")
    weights = None
    if args.policy_train:
        weights = [0.35 / len(train)] * len(train) + [0.65]
        train.append(replay(args.policy_train, h))
    controls = [simulation_inputs(model, c, profile)[1]["measured_profile"] for c in train]
    fitted, details = calibrate(
        sim, model, train, controls, warm_start=old, freeze_bias=True, capture_weights=weights
    )
    require(np.array_equal(fitted[3], old[3]), "bias changed")
    baseline = get_parameters(model)
    apply_parameters(model, fitted)
    binary = out / "refit.mjb"
    mj.mj_saveModel(model, str(binary))
    meta = dict(
        source_sha256=h,
        binary_sha256=sha(binary),
        mujoco_version=mj.__version__,
        offline_only=True,
        dt_s=0.005,
    )
    (out / "refit.mjb.json").write_text(json.dumps(meta, indent=2))
    require(np.array_equal(get_parameters(load_hand_model(binary)[0]), fitted), "export mismatch")
    frozen = dict(
        **meta,
        previous_sha256=sha(args.previous),
        joints=JOINTS,
        firmware_fit=profile,
        capture_weights=weights,
        training=[dict(sha256=c.sha256, segment=c.name) for c in train],
        torque_bias_fixed=True,
        motor_fit=details,
    )
    (out / "fit.json").write_text(json.dumps(frozen, indent=2, allow_nan=False))
    if args.policy:
        policy = replay(args.policy, h)
        require(
            policy.sha256 not in {r["sha256"] for r in previous["training"] + frozen["training"]},
            "reused H2",
        )
        poses.append(policy)
    (out / "termination.json").write_text(json.dumps(last, indent=2))
    results = {}
    traces = {}
    for c in poses:
        rec = results[c.name] = dict(sha256=c.sha256, train=c.name in ("pose1", "pose2"))
        ctrl = simulation_inputs(model, c, profile)[1]
        mask = (c.time >= 2) & (c.time < 24)
        traces[c.name + "_time"] = c.time - 1
        traces[c.name + "_measured"] = c.position
        traces[c.name + "_goal"] = c.goal
        for mode in ("calculated_profile", "measured_profile"):
            rec[mode] = {}
            predictions = sim.predict(np.stack((baseline, old, fitted)), c, ctrl[mode])
            for name, q in zip(("nominal", "old", "new"), predictions, strict=True):
                rec[mode][name] = stats((q - c.position)[mask])
                if mode == "calculated_profile":
                    traces[c.name + "_" + name] = q
        print(c.name, [round(r["rmse"], 4) for r in rec["calculated_profile"].values()], flush=True)
    (out / "comparison.json").write_text(json.dumps(results, indent=2, allow_nan=False))
    np.savez_compressed(out / "traces.npz", **traces)
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained")
    for ax, c in zip(axes, poses[2:], strict=False):
        pos = np.arange(16)
        for shift, key, color in [(-0.18, "old", "#93a2b3"), (0.18, "new", "#087e78")]:
            data = results[c.name]["calculated_profile"][key]
            ax.bar(
                pos + shift, data["axis_rmse"], 0.36, color=color, label=f"{key}   {data['rmse']:.2f} ticks"
            )
        ax.set(
            xticks=pos,
            xlabel="Motor ID",
            ylabel="Position RMSE (ticks)",
            title="Held-out pose 3" if c.name == "pose3" else "Historical H2 replay",
        )
        ax.legend(frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
    if not args.policy:
        axes[1].set_visible(False)
    fig.savefig(out / "comparison.png", dpi=155)


if __name__ == "__main__":
    main()
