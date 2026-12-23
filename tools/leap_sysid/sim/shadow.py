"""CPU inference only. No serial import. Actions are never transmitted."""

import argparse, json, math, time
from pathlib import Path
import numpy as np
import torch
from student import TrialStudent

ROOT = Path(__file__).resolve().parents[1]
cfg = json.loads((ROOT / "results/contract.json").read_text())
home = np.array(cfg["home"])
limits = np.array(cfg["ctrlrange"])


def decode(rows):
    if len(rows) != 16 or any(r["hw"] for r in rows):
        raise ValueError("bus status")
    ticks = np.array([r["q"] for r in rows]) - cfg["zero"]
    ticks[13] = (ticks[13] + 2048) % 4096 - 2048
    return ticks * (math.tau / 4096), np.array([r["v"] for r in rows]) * (
        0.229 * math.tau / 60
    )


def frames(file):
    records = [json.loads(s) for s in file.open()]
    rows = [r for r in records if r["event"] == "sample"]
    if not rows or any(len(r.get("rows", [])) != 16 for r in rows):
        raise ValueError("16-axis log required")
    if file.parent == ROOT / "archive/current" and file.name.startswith("home_sync29_"):
        first = next(
            i for i, r in enumerate(rows) if all(m["torque"] for m in r["rows"])
        )
        rows = rows[first:]
        if not all(m["torque"] for r in rows for m in r["rows"]):
            raise ValueError("unexpected torque transition")
    elif records[-1]["event"] != "end" or any(
        m["torque"] for r in rows for m in r["rows"]
    ):
        raise ValueError("incomplete passive log")
    t = np.array([r["t"] for r in rows])
    if np.any(np.diff(t) <= 0) or np.max(np.diff(t), initial=0) > 0.075:
        raise ValueError("time gap")
    for ts in np.arange(t[0], t[-1], 0.05):
        r = rows[np.searchsorted(t, ts, side="right") - 1]
        yield ts - t[0], *decode(r["rows"])


class Policy:
    def __init__(self, path):
        s = torch.load(path, map_location="cpu", weights_only=True)
        self.net = TrialStudent(s["method"]).eval()
        self.net.load_state_dict(s["student"], strict=True)
        if self.net.length != s["history"] or self.net.episodes != s["episodes"]:
            raise ValueError("memory mismatch")
        self.hist = None
        self.rng = torch.Generator().manual_seed(122213)

    @torch.inference_mode()
    def step(self, q, v, prev, first):
        x = torch.tensor(np.r_[q, prev, v], dtype=torch.float32)[None]
        if x.shape != (1, 48) or not torch.isfinite(x).all():
            raise ValueError("invalid observation")
        h = self.net.append_trial(self.hist, x, torch.tensor([first]))
        z, self.hist = self.net.trial_condition(h)
        a = self.net.sample(z, self.rng).tanh()[0].numpy()
        if not np.isfinite(a).all():
            raise ValueError("invalid action")
        return a, home + cfg["scale"] * a


def main(args):
    torch.set_num_threads(1)
    policy = Policy(args.weights)
    lines = []
    rng = np.random.default_rng(122213)
    if args.sim:
        import mujoco as mj

        model = mj.MjModel.from_binary_path(str(ROOT / "results/hand.mjb"))
        model.opt.timestep = 0.01
        model.opt.integrator = mj.mjtIntegrator.mjINT_EULER
        model.opt.iterations = 5
        model.opt.ls_iterations = 8
        model.opt.disableflags |= int(mj.mjtDisableBit.mjDSBL_EULERDAMP)
        d = mj.MjData(model)
    for trial in range(args.attempts):
        prev = np.zeros(16)
        if args.sim:
            mj.mj_resetData(model, d)
            d.qpos[:16] = np.clip(
                home + rng.normal(0, 0.1, 16), *model.jnt_range[:16].T
            )
            d.qpos[16:19] = (
                [0.1, 0, 0.05] + rng.uniform(-0.01, 0.01, 3)
                if args.cube
                else [10, 10, 10]
            )
            quat = rng.normal(size=4)
            d.qpos[19:] = quat / np.linalg.norm(quat)
            angle = 0.0
            d.ctrl[:] = home
            mj.mj_forward(model, d)
            samples = (
                (i * 0.05, d.qpos[:16].copy(), d.qvel[:16].copy()) for i in range(500)
            )
        else:
            samples = frames(args.log)
        for i, (t, q, v) in enumerate(samples):
            start = time.perf_counter()
            prev, target = policy.step(q, v, prev, i == 0)
            ms = 1000 * (time.perf_counter() - start)
            outside = (target < limits[:, 0]) | (target > limits[:, 1])
            lines.append(
                dict(
                    attempt=trial + 1,
                    episode=int(policy.hist.episode.item()),
                    sec=float(t),
                    q=q.tolist(),
                    v=v.tolist(),
                    shadow=prev.tolist(),
                    target_rad=target.tolist(),
                    out_of_range=np.flatnonzero(outside).tolist(),
                    max_gap_rad=float(max(abs(target - q))),
                    ms=ms,
                )
            )
            if args.sim:
                d.ctrl[:] = target
                mj.mj_step(model, d, nstep=5)
                if any(w.number for w in d.warning):
                    raise RuntimeError("MuJoCo warning")
                if args.cube:
                    mj.mj_forward(model, d)
                    vel = np.empty(6)
                    mj.mj_objectVelocity(
                        model, d, mj.mjtObj.mjOBJ_BODY, model.body("cube").id, vel, 0
                    )
                    angle += 0.05 * vel[2]
                    drop = bool(d.qpos[18] < -0.05)
                    lines[-1].update(
                        turns=angle / math.tau,
                        drop=drop,
                        success=bool(i == 499 and not drop and angle >= math.tau),
                    )
                    if drop:
                        break
        if args.cube:
            print(
                "trial",
                trial + 1,
                "steps",
                i + 1,
                "turns",
                round(angle / math.tau, 3),
                "drop",
                drop,
            )
    if not lines:
        raise ValueError("empty")
    name = "cube" if args.cube else "sim" if args.sim else "shadow"
    out = ROOT / "results" / f"{name}_{args.weights.stem}.jsonl"
    if args.log.parent != ROOT / "archive/current" and not args.sim:
        out = out.with_name(out.stem + "_" + args.log.stem + ".jsonl")
        if out.exists():
            raise FileExistsError(out)
    out.write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in lines))
    print(
        name,
        len(lines),
        "episode IDs",
        sorted(set(r["episode"] for r in lines)),
        "outside frames",
        sum(bool(r["out_of_range"]) for r in lines),
        "max gap rad",
        round(max(r["max_gap_rad"] for r in lines), 3),
        "p95 CPU ms",
        round(np.percentile([r["ms"] for r in lines], 95), 2),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=Path, default=ROOT / "weights/s14_s0.pt")
    p.add_argument("--cube", action="store_true")
    p.add_argument("--sim", action="store_true")
    p.add_argument(
        "--log",
        type=Path,
        default=next((ROOT / "archive/current").glob("home_sync29_*.jsonl")),
    )
    p.add_argument("--attempts", type=int, choices=range(1, 5), default=1)
    args = p.parse_args()
    args.sim = args.sim or args.cube
    if not args.sim and args.attempts != 1:
        p.error("one recorded segment per log")
    main(args)
