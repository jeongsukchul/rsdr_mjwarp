"""Phase 2: NoDR / UDR / RSDR on Rsdr-FR3-PickCube (same Sobol xi set, same evaluation).

Runs: <root>/<experiment>/<timestamp>_<method>_s<seed>/eval/eval_<iteration>.npz with
returns [eval_seed, xi], success [eval_seed, xi], grid = the xi points, and (RSDR)
sampler_log_density at the points.

Per run: per-xi seed means first, then mean / CVaR10 / min over xi (returns and success).
Worst region: the 10% of xi points with the lowest UDR return (seed-averaged over runs).
Sampler mass there: self-normalized q over the (uniform, quasi-random) xi points.
Marginals: per-xi values binned along each xi dimension.

  .venv/bin/python scripts/compare_fr3.py --root runs/fr3 --out docs/reports/phase2_fr3
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from rsdr_mjwarp.attach.adapters.fr3 import Fr3DynamicsAdapter
from rsdr_mjwarp.evaluation.metrics import summarize

METHODS = ("nodr", "udr", "rsdr")


def _num(p: Path) -> int:
  return int(re.findall(r"(\d+)\.npz$", p.name)[0])


def load_runs(root: Path, method: str, final_iter: int) -> dict[int, dict]:
  out = {}
  for run_dir in sorted(root.glob(f"*/*_{method}_s*")):
    seed = int(re.findall(rf"_{method}_s(\d+)$", run_dir.name)[0])
    files = sorted((run_dir / "eval").glob("eval_*.npz"), key=_num)
    if not files or _num(files[-1]) < final_iter:
      continue
    run = {"curve": []}
    for p in files:
      with np.load(p) as f:
        entry = {"iteration": _num(p), **summarize(f["returns"].mean(0))}
        if "success" in f:
          s = np.sort(f["success"].mean(0))
          entry.update(success_mean=float(s.mean()), success_cvar10=float(s[: max(1, len(s) // 10)].mean()))
        run["curve"].append(entry)
    with np.load(files[-1]) as f:
      run["points"] = f["grid"]
      run["returns"] = f["returns"]
      run["per_xi"] = f["returns"].mean(0).astype(np.float64)
      if "success" in f:
        run["success"] = f["success"].mean(0).astype(np.float64)
      if "sampler_log_density" in f:
        run["sampler_log_density"] = f["sampler_log_density"].astype(np.float64)
    out[seed] = run
  return out


def agg(values):
  v = np.asarray([x for x in values if x is not None], dtype=np.float64)
  if not len(v):
    return None
  return {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0, "n": int(len(v))}


def stats_of(run: dict) -> dict[str, float]:
  s = summarize(run["per_xi"])
  out = {k: s[k] for k in ("mean", "cvar10", "min")}
  if "success" in run:
    srt = np.sort(run["success"])
    out.update(success_mean=float(srt.mean()), success_cvar10=float(srt[: max(1, len(srt) // 10)].mean()))
  return out


def marginals(points: np.ndarray, per_xi: np.ndarray, names, bins=8) -> dict:
  out = {}
  for d, name in enumerate(names):
    edges = np.quantile(points[:, d], np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(edges, points[:, d], side="right") - 1, 0, bins - 1)
    out[name] = {
      "bin_centers": [float(points[idx == b, d].mean()) for b in range(bins)],
      "mean": [float(per_xi[idx == b].mean()) for b in range(bins)],
    }
  return out


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--root", default="runs/fr3")
  ap.add_argument("--out", default="docs/reports/phase2_fr3")
  ap.add_argument("--final-iter", type=int, default=3000)
  args = ap.parse_args()
  names = Fr3DynamicsAdapter().domain.names
  runs = {m: load_runs(Path(args.root), m, args.final_iter) for m in METHODS}
  report: dict = {"names": list(names)}
  points = None
  for m, seeds in runs.items():
    if not seeds:
      continue
    for r in seeds.values():
      if points is None:
        points = r["points"]
      elif not np.allclose(points, r["points"]):
        raise ValueError("runs were evaluated on different xi sets")
    per_seed = {str(s): stats_of(r) for s, r in sorted(seeds.items())}
    keys = next(iter(per_seed.values())).keys()
    report[m] = {k: agg(v[k] for v in per_seed.values()) for k in keys}
    report[m]["per_seed"] = per_seed
    iters = sorted(set.intersection(*[{e["iteration"] for e in r["curve"]} for r in seeds.values()]))
    report[m]["curve"] = {
      str(it): {
        k: float(np.mean([next(e for e in r["curve"] if e["iteration"] == it)[k] for r in seeds.values()]))
        for k in ("mean", "cvar10", "min", "success_mean", "success_cvar10")
        if k in seeds[next(iter(seeds))]["curve"][0]
      }
      for it in iters
    }
    mean_xi = np.mean([r["per_xi"] for r in seeds.values()], 0)
    report[m]["marginals"] = marginals(points, mean_xi, names)
    if all("success" in r for r in seeds.values()):
      report[m]["success_marginals"] = marginals(points, np.mean([r["success"] for r in seeds.values()], 0), names)

  if runs["udr"]:
    udr_xi = np.mean([r["per_xi"] for r in runs["udr"].values()], 0)
    worst = np.argsort(udr_xi)[: max(1, len(udr_xi) // 10)]
    report["worst_region"] = {
      "num_points": int(len(worst)),
      **{f"mean_{n}": float(points[worst, d].mean()) for d, n in enumerate(names)},
    }
    for m, seeds in runs.items():
      if not seeds:
        continue
      report[m]["worst_region_return"] = agg(r["per_xi"][worst].mean() for r in seeds.values())
      if all("success" in r for r in seeds.values()):
        report[m]["worst_region_success"] = agg(r["success"][worst].mean() for r in seeds.values())
      masses = []
      for r in seeds.values():
        if "sampler_log_density" in r:
          q = np.exp(r["sampler_log_density"] - r["sampler_log_density"].max())
          masses.append(float(q[worst].sum() / q.sum()))
      if masses:
        report[m]["sampler_mass_in_worst_region"] = agg(masses)
    if runs["rsdr"]:
      common = sorted(set(runs["rsdr"]) & set(runs["udr"]))
      report["rsdr_minus_udr"] = {
        k: agg(stats_of(runs["rsdr"][s])[k] - stats_of(runs["udr"][s])[k] for s in common)
        for k in stats_of(runs["udr"][common[0]])
      } if common else None

  Path(args.out).parent.mkdir(parents=True, exist_ok=True)
  with open(f"{args.out}.json", "w") as f:
    json.dump(report, f, indent=1)
  _plot(report, names, f"{args.out}.png")
  print(json.dumps({m: {k: v for k, v in report[m].items() if k not in ("curve", "per_seed", "marginals", "success_marginals")} for m in METHODS if m in report}, indent=1))


def _plot(report, names, path):
  import matplotlib

  matplotlib.use("Agg")
  import matplotlib.pyplot as plt

  methods = [m for m in METHODS if m in report]
  fig, axes = plt.subplots(2, len(names) + 1, figsize=(4.2 * (len(names) + 1), 7.5))
  for m in methods:
    c = report[m]["curve"]
    its = [int(i) for i in c]
    axes[0, 0].plot(its, [c[i]["mean"] for i in c], label=f"{m} mean")
    axes[0, 0].plot(its, [c[i]["cvar10"] for i in c], "--", label=f"{m} CVaR10")
    if "success_mean" in next(iter(c.values())):
      axes[1, 0].plot(its, [c[i]["success_mean"] for i in c], label=f"{m} mean")
      axes[1, 0].plot(its, [c[i]["success_cvar10"] for i in c], "--", label=f"{m} CVaR10")
    for d, n in enumerate(names):
      mg = report[m]["marginals"][n]
      axes[0, d + 1].plot(mg["bin_centers"], mg["mean"], "o-", label=m)
      axes[0, d + 1].set_title(f"return vs {n}")
      if "success_marginals" in report[m]:
        sm = report[m]["success_marginals"][n]
        axes[1, d + 1].plot(sm["bin_centers"], sm["mean"], "o-", label=m)
        axes[1, d + 1].set_title(f"success vs {n}")
  axes[0, 0].set_title("return over iterations")
  axes[1, 0].set_title("success over iterations")
  for ax in axes.flat:
    ax.legend(fontsize=7)
  fig.tight_layout()
  fig.savefig(path, dpi=110)


if __name__ == "__main__":
  main()
