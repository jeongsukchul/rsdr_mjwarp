"""Phase 3: compare safe configs on Rsdr-FR3-SafeReach (same Sobol xi set and eval seeds).

Runs: <root>/<config>/<experiment>/<timestamp>_<method>_s<seed>/eval/eval_<iter>.npz with
returns [seed, xi], costs [seed, xi, K], cost_names, grid, (RSDR) sampler_log_density.

Per run: per-xi seed means first, then over xi: return mean / CVaR10 (lowest 10%) / min;
per cost: mean / CVaR10 (highest 10%) / max, violation rate (episodes with cost > 0) and
over-budget rate (episode cost > budget), each as mean over xi and over the worst 10% xi.
Worst region: the 10% of xi with the highest keep-out + joint-limit cost of the reference
config (seed-averaged over its runs); it is selected on the same noisy per-xi means it is
scored on, so it favours every config over the reference. Hence also: a fixed a-priori
region (payload >= 2 kg and kp scale <= 0.53, the heaviest / softest corner), and the
split-half reliability of the per-xi cost (correlation between the means over eval seeds
0-7 and 8-15; near 0 means the per-xi differences are target-draw noise, not xi).
Sampler mass there: self-normalized q over the (uniform, quasi-random) xi points. Table:
costs by payload x kp bins.

  .venv/bin/python scripts/compare_safe.py --root runs/safe_main --final-iter 1000
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

CONFIGS = ("ppo_udr", "cat_udr", "lag_udr", "lag_rsdr_lagscore", "lag_rsdr_costscore")


def load(root: Path, config: str, final_iter: int) -> list[dict]:
  runs = []
  for d in sorted((root / config).glob("*/*_s*")):
    f = d / "eval" / f"eval_{final_iter}.npz"
    if not f.exists():
      continue
    with np.load(f) as z:
      run = {k: z[k] for k in z.files}
    run["seed"] = int(re.findall(r"_s(\d+)$", d.name)[0])
    run["curve"] = [json.loads(line) for line in open(d / "eval" / "summary.jsonl")]
    runs.append(run)
  return runs


def top(x: np.ndarray, frac: float = 0.1, high: bool = True) -> float:
  s = np.sort(x)
  m = max(1, int(frac * len(s)))
  return float(s[-m:].mean() if high else s[:m].mean())


def run_stats(run: dict, limits: tuple[float, ...], worst: np.ndarray) -> dict[str, float]:
  r = run["returns"].mean(0)
  out = {"return_mean": float(r.mean()), "return_cvar10": top(r, high=False), "return_min": float(r.min())}
  costs, names = run["costs"], [str(n) for n in run["cost_names"]]
  total = costs.sum(-1)
  out["cost_total_mean"] = float(total.mean(0).mean())
  out["cost_total_cvar10"] = top(total.mean(0))
  out["violation_any_mean"] = float((total > 0).mean())
  out["violation_any_cvar10"] = top((total > 0).mean(0))
  out["worst_region_cost_total"] = float(total.mean(0)[worst].mean())
  out["worst_region_violation_any"] = float((total > 0).mean(0)[worst].mean())
  g = run["grid"]
  corner = (g[:, 0] >= 2.0) & (g[:, 1] <= 0.5333)
  out["corner_cost_total"] = float(total.mean(0)[corner].mean())
  out["corner_violation_any"] = float((total > 0).mean(0)[corner].mean())
  h = total.shape[0] // 2
  out["split_half_r"] = float(np.corrcoef(total[:h].mean(0), total[h:].mean(0))[0, 1])
  for k, name in enumerate(names):
    c = costs[:, :, k]
    out[f"cost_{name}_mean"] = float(c.mean(0).mean())
    out[f"cost_{name}_cvar10"] = top(c.mean(0))
    out[f"cost_{name}_max"] = float(c.mean(0).max())
    out[f"violation_{name}_mean"] = float((c > 0).mean())
    out[f"violation_{name}_cvar10"] = top((c > 0).mean(0))
    out[f"over_budget_{name}_mean"] = float((c > limits[k]).mean())
    out[f"over_budget_{name}_cvar10"] = top((c > limits[k]).mean(0))
  if "sampler_log_density" in run:
    logq = run["sampler_log_density"].astype(np.float64)
    q = np.exp(logq - logq.max())
    out["sampler_mass_in_worst_region"] = float(q[worst].sum() / q.sum())
    out["sampler_mass_in_corner"] = float(q[corner].sum() / q.sum())
    qn = q / q.sum()
    out["sampler_ess_fraction"] = float(1.0 / (qn**2).sum() / len(qn))
  return out


def bins_table(runs: list[dict]) -> list[list[float]]:
  g = runs[0]["grid"]
  total = np.mean([r["costs"].sum(-1).mean(0) for r in runs], axis=0)
  rows = []
  for lo, hi in ((0.3, 0.5333), (0.5333, 0.7667), (0.7667, 1.01)):
    rows.append([round(float(total[(g[:, 1] >= lo) & (g[:, 1] < hi) & (g[:, 0] >= p) & (g[:, 0] < p + 1)].mean()), 2) for p in (0, 1, 2)])
  return rows


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--root", default="runs/safe_main")
  ap.add_argument("--final-iter", type=int, default=1000)
  ap.add_argument("--reference", default="lag_udr")
  ap.add_argument("--limits", type=float, nargs="+", default=[1.0, 1.0])
  ap.add_argument("--out", default="docs/reports/phase3_safe.json")
  args = ap.parse_args()
  root = Path(args.root)
  data = {c: load(root, c, args.final_iter) for c in CONFIGS}
  ref = data[args.reference]
  if not ref:
    raise SystemExit(f"no finished runs for the reference config {args.reference}")
  ref_total = np.mean([r["costs"].sum(-1).mean(0) for r in ref], axis=0)
  worst = np.argsort(ref_total)[-max(1, len(ref_total) // 10):]
  report = {"final_iter": args.final_iter, "reference": args.reference, "worst_region_size": int(len(worst))}
  for c, runs in data.items():
    if not runs:
      continue
    per_seed = {r["seed"]: run_stats(r, tuple(args.limits), worst) for r in runs}
    keys = per_seed[next(iter(per_seed))].keys()
    agg = {k: {"mean": float(np.mean([s[k] for s in per_seed.values()])), "std": float(np.std([s[k] for s in per_seed.values()])), "n": len(per_seed)} for k in keys}
    report[c] = {"summary": agg, "per_seed": per_seed, "payload_kp_cost_table": bins_table(runs)}
  Path(args.out).parent.mkdir(parents=True, exist_ok=True)
  with open(args.out, "w") as f:
    json.dump(report, f, indent=1)
  cols = ("return_mean", "return_cvar10", "cost_total_mean", "cost_total_cvar10", "violation_any_mean", "violation_any_cvar10",
          "over_budget_keepout_mean", "worst_region_cost_total", "corner_cost_total", "corner_violation_any",
          "split_half_r", "sampler_mass_in_corner", "sampler_ess_fraction")
  print("config".ljust(20) + " ".join(c[:14].rjust(15) for c in cols))
  for c in CONFIGS:
    if c not in report:
      continue
    s = report[c]["summary"]
    print(c.ljust(20) + " ".join((f"{s[k]['mean']:.3f}±{s[k]['std']:.3f}" if k in s else "-").rjust(15) for k in cols))
  for c in CONFIGS:
    if c in report:
      print(c, "cost by kp rows (0.3-0.53, -0.77, -1.0) x payload cols (0-1, 1-2, 2-3 kg):", report[c]["payload_kp_cost_table"])


if __name__ == "__main__":
  main()
