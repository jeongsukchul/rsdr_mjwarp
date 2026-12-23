"""Local, discrete closed-loop models. No device I/O."""

import json, csv, argparse
import numpy as np
from audit import A, OUT


def read(p):
    pre, start, *rows, off, post = map(json.loads, p.open())
    if (
        pre["axis"] != 3
        or pre["hz"] != 80
        or start["base"] != 2046
        or not off["verified"]
        or off["errors"]
        or len(post["rows"]) != 16
        or any(
            r["torque"]
            or r["hw"]
            or any(
                r[k] != pre["rows"][i][k]
                for k in "p i d watch speed acc gc drive offset mode".split()
            )
            for i, r in enumerate(post["rows"])
        )
    ):
        raise ValueError(f"Invalid metadata or restoration {p}")
    f = pre["freq"]
    run_settings = {entry[2]: entry[3] for entry in start["settings"]}
    for j, r in enumerate(rows):
        if (
            r["index"] != j
            or r["hw"]
            or r["goal"] != r["cmd"]
            or [r[k] for k in "torque p i d gc speed acc watch".split()]
            != [1, 600, 0, 200, run_settings["gc"], 2, 2, 5]
            or not j / 80 <= r["sec"] <= r["tx"] <= r["rx"] < r["sec"] + 0.012
            or r["sec"] - j / 80 >= 0.01
        ):
            raise ValueError((p, j))
    if off["reason"] != "complete":
        print("Excluded", p.name, off["reason"], rows[-1]["sec"])
        return None
    if len(rows) != round((3 / f + 0.5) * 80) + 1:
        raise ValueError("incomplete")
    series = {
        k: np.array([r[k] for r in rows if r["scheduled"] < 3 / f])
        for k in ["cmd", "traj", "q", "sec", "cur"]
    }
    for k in ["cmd", "traj", "q"]:
        series[k] = series[k] - 2046.0
    return dict(series, amp=pre["amp"], freq=f, name=p.name, goal_current=run_settings["gc"])


def harmonic(t, f, x):
    w = 2 * np.pi * f * t
    c, s, r = np.linalg.lstsq(np.c_[t * 0 + 1, np.sin(w), np.cos(w)], x, rcond=None)[0]
    return complex(s, r)


def simulate(x, y0, params):
    # first order autoregressive model with a delayed input, at 80 Hz
    a, b, c, d = params
    y = np.empty_like(x, dtype=float)
    y[0] = y0
    for i in range(1, len(x)):
        y[i] = a * y[i - 1] + b * x[max(0, i - d)] + c
    return y


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def fit(train, x, y):
    candidates = []
    for delay in range(21):

        def design(r):
            v = r[x][np.maximum(0, np.arange(1, len(r[x])) - delay)]
            return np.c_[r[y][:-1], v, np.ones_like(v), r[y][1:]]

        data = np.vstack([design(r) for r in train])
        a, b, c = np.linalg.lstsq(data[:, :3], data[:, 3], rcond=None)[0]
        if not 0 <= a < 1 or b <= 0:
            continue
        params = [float(a), float(b), float(c), delay]
        err = np.mean([rms(simulate(r[x], r[y][0], params) - r[y]) for r in train])
        candidates.append((err, params))
    return min(candidates)[1]


def main(path):
    data = [r for p in sorted(path.glob("axis3*.jsonl")) if (r := read(p))]
    if len({r["goal_current"] for r in data}) > 1:
        raise ValueError("Do not mix SysID logs with different Goal Current settings")
    train = [r for r in data if r["amp"] in (10, 12) and r["freq"] in (0.4, 0.6)]
    if len({(r["amp"], r["freq"]) for r in train}) < 4:
        raise ValueError("need 10/12 ticks at 0.4/0.6 Hz")
    model = {
        x + "_" + y: fit(train, x, y)
        for x, y in [("cmd", "traj"), ("traj", "q"), ("cmd", "q")]
    }
    model.update(axis=3, center=2046, hz=80, goal_current=train[0]["goal_current"], train=[r["name"] for r in train])
    (OUT / "model.json").write_text(json.dumps(model, indent=2))
    result = []
    for r in data:
        t, f = r["sec"], r["freq"]
        c, h, q = [harmonic(t, f, r[k]) for k in ("cmd", "traj", "q")]
        traj = simulate(r["cmd"], r["traj"][0], model["cmd_traj"])
        cascade = simulate(traj, r["q"][0], model["traj_q"])
        direct = simulate(r["cmd"], r["q"][0], model["cmd_q"])
        measured = simulate(r["traj"], r["q"][0], model["traj_q"])
        row = dict(
            source=r["name"],
            split="train" if r["name"] in model["train"] else "test",
            hz=f,
            amp=r["amp"],
            gain_pct=100 * abs(q / c),
            lag_deg=-np.angle(q / c, deg=True),
            profile_lag_deg=-np.angle(h / c, deg=True),
            joint_lag_deg=-np.angle(q / h, deg=True),
            cmd_rmse=rms(r["cmd"] - r["q"]),
            direct_rmse=rms(direct - r["q"]),
            cascade_rmse=rms(cascade - r["q"]),
            given_traj_rmse=rms(measured - r["q"]),
        )
        result.append(row)
        print(row["split"], f, r["amp"], *[round(row[k], 3) for k in list(row)[-4:]])
        np.savetxt(
            OUT / (r["name"] + ".csv"),
            np.c_[t, r["cmd"], r["traj"], r["q"], traj, cascade, direct],
            header="sec,cmd,traj,q,pred_traj,cascade,direct",
            delimiter=",",
            comments="",
        )
    with (OUT / "fit.csv").open("w", newline="") as out:
        w = csv.DictWriter(out, fieldnames=list(result[0]))
        w.writeheader()
        w.writerows(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--logs", type=__import__("pathlib").Path, default=A / "current/id3_sweep"
    )
    main(parser.parse_args().logs)
