"""Phase 1 D: JAX reference vs mjlab port on the Cartpole 64x64 grid.

JAX runs:  <jax-root>/logs/CartpoleSwingup/<seed>/<policy>/[beta=-10]/results/<TAG>/rewards_<step>.npy
           (seed-averaged per xi, reference flattening: k -> (mass[k % 64], gravity[k // 64])).
mjlab runs: <mjlab-root>/<experiment>/<timestamp>_<method>_s<seed>/eval/eval_<iteration>.npz
           (returns [eval_seed, xi], same grid and flattening).

  .venv/bin/python scripts/compare_cartpole.py --jax-root runs/jax_reference --mjlab-root runs/mjlab \
      --out docs/reports/phase1_cartpole
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np

from rsdr_mjwarp.evaluation.metrics import reference_grid, summarize

METHODS = {"nodr": ("ppo_nodr", "NODR"), "udr": ("ppo", "UDR"), "rsdr": ("gmmppo/beta=-10", "GMM")}
LOW, HIGH, G = (0.01, -12.0), (30.0, 0.0), 64
STEPS_PER_ITER = 1024 * 960  # both frameworks: 1024 envs x 960 steps per iteration
FINAL_ITER = 414  # runs that have not reached this evaluation are skipped (still training)


def _num(p: Path) -> int:
  return int(re.findall(r"(\d+)\.np[yz]$", p.name)[0])


def jax_runs(root: Path, method: str, final_iter: int) -> dict[int, dict]:
  policy, tag = METHODS[method]
  out = {}
  for seed_dir in sorted((root / "logs" / "CartpoleSwingup").glob("*")):
    d = seed_dir / policy / "results" / tag
    files = sorted(d.glob("rewards_*.npy"), key=_num)
    if not files or _num(files[-1]) < final_iter * STEPS_PER_ITER:
      continue
    run = {"per_xi": np.load(files[-1]).astype(np.float64), "curve": [(_num(f), summarize(np.load(f))) for f in files]}
    samples = sorted(d.glob("samples_in_sampler_*.npy"), key=_num)
    if samples:
      run["sampler_samples"] = np.load(samples[-1])
    out[int(seed_dir.name)] = run
  return out


def mjlab_runs(root: Path, method: str, final_iter: int) -> dict[int, dict]:
  out = {}
  for run_dir in sorted(root.glob(f"*/*_{method}_s*")):
    seed = int(re.findall(rf"_{method}_s(\d+)$", run_dir.name)[0])
    files = sorted((run_dir / "eval").glob("eval_*.npz"), key=_num)
    if not files or _num(files[-1]) < final_iter:
      continue
    with np.load(files[-1]) as f:
      run = {"per_xi": f["returns"].mean(0).astype(np.float64), "returns": f["returns"]}
      if "sampler_log_density" in f:
        run["sampler_log_density"] = f["sampler_log_density"]
    run["curve"] = []
    for p in files:
      with np.load(p) as f:
        run["curve"].append((_num(p) * STEPS_PER_ITER, summarize(f["returns"].mean(0))))
    out[seed] = run
  return out


def cell_index(xi: np.ndarray) -> np.ndarray:
  i = np.clip(((xi[:, 0] - LOW[0]) / (HIGH[0] - LOW[0]) * G).astype(int), 0, G - 1)
  j = np.clip(((xi[:, 1] - LOW[1]) / (HIGH[1] - LOW[1]) * G).astype(int), 0, G - 1)
  return j * G + i


def sampler_mass(run: dict, cells: np.ndarray) -> float | None:
  """Probability the final sampler puts on the given grid cells."""
  if "sampler_log_density" in run:
    lq = run["sampler_log_density"].astype(np.float64)
    q = np.exp(lq - lq.max())
    return float(q[cells].sum() / q.sum())
  if "sampler_samples" in run:
    return float(np.isin(cell_index(run["sampler_samples"]), cells).mean())
  return None


def agg(values):
  v = np.asarray([x for x in values if x is not None], dtype=np.float64)
  return {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0, "n": int(len(v))} if len(v) else None


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--jax-root", default="runs/jax_reference")
  ap.add_argument("--mjlab-root", default="runs/mjlab")
  ap.add_argument("--out", default="docs/reports/phase1_cartpole")
  ap.add_argument("--final-iter", type=int, default=FINAL_ITER, help="skip runs without this evaluation")
  args = ap.parse_args()
  runs = {
    "jax": {m: jax_runs(Path(args.jax_root), m, args.final_iter) for m in METHODS},
    "mjlab": {m: mjlab_runs(Path(args.mjlab_root), m, args.final_iter) for m in METHODS},
  }
  grid = reference_grid(G * G, LOW, HIGH)
  report = {"grid_check": bool(np.allclose(grid[1], [LOW[0] + 1.5 * (HIGH[0] - LOW[0]) / G, LOW[1] + 0.5 * (HIGH[1] - LOW[1]) / G]))}
  heat = {}
  for fw, by_method in runs.items():
    for m, seeds in by_method.items():
      if not seeds:
        continue
      stats = [summarize(r["per_xi"]) for r in seeds.values()]
      report[f"{fw}/{m}"] = {k: agg(s[k] for s in stats) for k in ("mean", "cvar10", "min", "iqm")}
      report[f"{fw}/{m}"]["seeds"] = sorted(seeds)
      report[f"{fw}/{m}"]["per_seed"] = {
        str(sd): {k: summarize(r["per_xi"])[k] for k in ("mean", "cvar10", "min")} for sd, r in sorted(seeds.items())
      }
      # Learning curve: seed mean of each statistic at env steps evaluated by every seed.
      steps = sorted(set.intersection(*[{st for st, _ in r["curve"]} for r in seeds.values()]))
      report[f"{fw}/{m}"]["curve"] = {
        str(st): {k: float(np.mean([dict(r["curve"])[st][k] for r in seeds.values()])) for k in ("mean", "cvar10", "min")}
        for st in steps
      }
      heat[(fw, m)] = np.mean([r["per_xi"] for r in seeds.values()], axis=0)

  # Heatmap agreement per method.
  for m in METHODS:
    if ("jax", m) in heat and ("mjlab", m) in heat:
      a, b = heat[("jax", m)], heat[("mjlab", m)]
      report[f"agreement/{m}"] = {
        "pearson": float(np.corrcoef(a, b)[0, 1]),
        "mean_abs_diff": float(np.abs(a - b).mean()),
      }

  # Success criteria, per framework. Worst region: bottom 10% cells of the JAX UDR heatmap.
  if ("jax", "udr") in heat:
    worst = np.argsort(heat[("jax", "udr")])[: int(0.1 * G * G)]
    report["worst_region"] = {
      "num_cells": int(len(worst)),
      "mean_mass_scale": float(grid[worst, 0].mean()),
      "mean_gravity": float(grid[worst, 1].mean()),
    }
    for fw in runs:
      for m in METHODS:
        if (fw, m) in heat:
          report[f"{fw}/{m}"]["worst_region_return"] = float(heat[(fw, m)][worst].mean())
          masses = [sampler_mass(r, worst) for r in runs[fw][m].values()]
          if any(x is not None for x in masses):
            report[f"{fw}/{m}"]["sampler_mass_in_worst_region"] = agg(masses)
      if (fw, "rsdr") in heat and (fw, "udr") in heat:
        r, u = runs[fw]["rsdr"], runs[fw]["udr"]
        common = sorted(set(r) & set(u))
        report[f"{fw}/rsdr_minus_udr"] = {
          k: agg(summarize(r[s]["per_xi"])[k] - summarize(u[s]["per_xi"])[k] for s in common)
          for k in ("mean", "cvar10", "min")
        }
  out = Path(args.out)
  out.parent.mkdir(parents=True, exist_ok=True)
  out.with_suffix(".json").write_text(json.dumps(report, indent=1))

  try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    keys = [k for k in [(fw, m) for fw in ("jax", "mjlab") for m in METHODS] if k in heat]
    fig, axes = plt.subplots(2, 3, figsize=(13, 8), squeeze=False)
    for ax in axes.flat:
      ax.set_visible(False)
    for fw_i, fw in enumerate(("jax", "mjlab")):
      for m_i, m in enumerate(METHODS):
        if (fw, m) not in heat:
          continue
        ax = axes[fw_i, m_i]
        ax.set_visible(True)
        im = ax.imshow(heat[(fw, m)].reshape(G, G), origin="lower", aspect="auto",
                       extent=[LOW[0], HIGH[0], LOW[1], HIGH[1]], vmin=0, vmax=1000, cmap="viridis")
        s = summarize(heat[(fw, m)])
        ax.set_title(f"{fw} {m}: mean {s['mean']:.0f}  CVaR10 {s['cvar10']:.0f}  min {s['min']:.0f}", fontsize=9)
        ax.set_xlabel("pole mass scale")
        ax.set_ylabel("gravity z")
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.8, label="return (seed mean)")
    fig.savefig(out.with_suffix(".png"), dpi=110)
  except ImportError:
    pass
  print(json.dumps(report, indent=1))


if __name__ == "__main__":
  main()
