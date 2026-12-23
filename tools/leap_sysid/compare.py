"""Compare small-motion ID3 measured response to nominal MuJoCo and fitted models."""

import numpy as np
import mujoco as mj
from audit import A, OUT, json
from fit import read, rms, simulate
import math


def replay(m, r, x, pre):
    d = mj.MjData(m)
    initial = np.array([row["q"] for row in pre["rows"]]) - 2048
    initial[13] = (initial[13] + 4096) % 4096 - 2048
    rad = math.tau / 4096
    initial = initial * rad
    initial[3] = (r["q"][0] - 2) * rad
    d.qpos[:16] = initial
    d.qpos[16:19] = [10, 10, 10]
    d.ctrl[:] = initial
    y = []
    other = np.arange(16) != 3
    for u in x:
        y.append(d.qpos[3] / rad + 2)
        d.ctrl[3] = (u - 2) * rad
        for _ in range(5):
            d.qpos[:16][other] = initial[other]
            d.qvel[:16][other] = 0
            mj.mj_step(m, d)
        if any(w.number for w in d.warning):
            raise RuntimeError("MuJoCo warning")
    return np.array(y)


def main():
    m = mj.MjModel.from_binary_path(str(OUT / "hand.mjb"))
    m.opt.timestep = 1 / 400
    model = json.loads((OUT / "model.json").read_text())
    metrics = []
    for p in sorted((A / "current/id3_sweep").glob("axis3*.jsonl")):
        r = read(p)
        if not r or p.name in model["train"]:
            continue
        pre = json.loads(p.open().readline())
        raw = replay(m, r, r["cmd"], pre)
        profile = replay(m, r, r["traj"], pre)
        local = simulate(r["cmd"], r["q"][0], model["cmd_q"])
        metrics.append(
            dict(
                file=p.name,
                hz=r["freq"],
                nominal=rms(raw - r["q"]),
                measured_profile=rms(profile - r["q"]),
                local=rms(local - r["q"]),
            )
        )
        np.savetxt(
            OUT / f"compare_{r['freq']}.csv",
            np.c_[r["sec"], r["cmd"], r["q"], raw, profile, local],
            delimiter=",",
            header="time,command,measured,nominal,profile_driven,local",
            comments="",
        )
    print(metrics)
    (OUT / "comparison.json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
