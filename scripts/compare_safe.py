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
  .venv/bin/python scripts/compare_safe.py --task pick --root runs/safe_pick_main --final-iter 2000 \
      --out docs/reports/phase3_safe_pick.json

--task pick (SafePickCube, xi = cube mass x pad friction x damping x kp): corner = mass
scale >= 4.17 and friction <= 0.75 (heaviest / most slippery thirds), bins over mass x
friction thirds, plus success rates. ppo_udr / ppo_rsdr_rewardscore there are the
unconstrained Phase 2 policies evaluated with scripts/check_safe_pick_xi.py --main.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

CONFIGS = ("ppo_udr", "ppo_rsdr_rewardscore", "cat_udr", "lag_udr", "lag_rsdr_lagscore", "lag_rsdr_costscore",
           "lag_rsdr_dualcost", "lag_rsdr_dualcost_norm", "lag_rsdr_dualcost_rate", "lag_udr_b3.5", "lag_udr_b2.5",
           "lag_udr_g", "lag_rsdr_dualcost_rate_g", "lag_udr_xi", "lag_rsdr_dualcost_rate_xi",
           "lag_rsdr_dualcost_rate_g_late", "lag_rsdr_dualcost_rate_xi_late", "lag_rsdr_dualcost_rate_late",
           "lag_rsdr_dualcost_rate_g_late_cap1", "lag_rsdr_dualcost_rate_g_late_cap2", "lag_rsdr_dualcost_rate_g_late_cap4",
           "lag_rsdr_dualcost_rate_late_s1", "lag_rsdr_dualcost_rate_late_s2",
           "lag_rsdr_dualcost_rate_late_s6", "lag_rsdr_dualcost_rate_late_s12",
           "lag_rsdr_rewardscore", "lag_rsdr_rewardscore_iw", "lag_udr_long", "lag_rsdr_rewardscore_long",
           "lag_rsdr_dualcost_rate_late_s1_long", "lag_rsdr_dualcost_rate_late_s6_long",
           "lag_rsdr_dualcost_rate_late_s6_clip", "lag_rsdr_dualcost_rate_late_s12_clip",
           "lag_udr_b3.5_long", "lag_udr_b2.5_long")
# corner(g): a-priori hardest xi; bins: (dim, edges) for rows and columns of the cost table.
TASKS = {
  "reach": {
    "limits": (1.0, 1.0),
    "corner": lambda g: (g[:, 0] >= 2.0) & (g[:, 1] <= 0.5333),
    "rows": (1, (0.3, 0.5333, 0.7667, 1.01)), "cols": (0, (0.0, 1.0, 2.0, 3.01)),
  },
  "pick": {
    "limits": (5.0, 1.0),
    "corner": lambda g: (g[:, 0] >= 4.1667) & (g[:, 1] <= 0.75),
    "rows": (1, (0.5, 0.75, 1.0, 1.26)), "cols": (0, (0.5, 2.3333, 4.1667, 6.01)),
  },
}
TASK = TASKS["reach"]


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
  corner = TASK["corner"](g)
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
  if "success" in run:
    succ = run["success"].mean(0)
    out["success_mean"] = float(succ.mean())
    out["success_cvar10"] = top(succ, high=False)
    out["corner_success"] = float(succ[corner].mean())
    out["worst_region_success"] = float(succ[worst].mean())
  if "sampler_log_density" in run:
    logq = run["sampler_log_density"].astype(np.float64)
    q = np.exp(logq - logq.max())
    out["sampler_mass_in_worst_region"] = float(q[worst].sum() / q.sum())
    out["sampler_mass_in_corner"] = float(q[corner].sum() / q.sum())
    qn = q / q.sum()
    out["sampler_ess_fraction"] = float(1.0 / (qn**2).sum() / len(qn))
  return out


def bins_table(runs: list[dict], k: int | None = None) -> list[list[float]]:
  """Seed-averaged per-xi cost (cost k, or the total) by row x column bins."""
  g = runs[0]["grid"]
  total = np.mean([(r["costs"].sum(-1) if k is None else r["costs"][:, :, k]).mean(0) for r in runs], axis=0)
  (rd, re), (cd, ce) = TASK["rows"], TASK["cols"]
  return [
    [round(float(total[(g[:, rd] >= re[i]) & (g[:, rd] < re[i + 1]) & (g[:, cd] >= ce[j]) & (g[:, cd] < ce[j + 1])].mean()), 2) for j in range(3)]
    for i in range(3)
  ]


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--root", default="runs/safe_main")
  ap.add_argument("--final-iter", type=int, default=1000)
  ap.add_argument("--reference", default="lag_udr")
  ap.add_argument("--task", choices=tuple(TASKS), default="reach")
  ap.add_argument("--configs", nargs="+", choices=CONFIGS, default=CONFIGS)
  ap.add_argument("--require-three-seeds", action="store_true",
                  help="require seeds 0, 1, 2 and the same evaluation grid, shape and cost names")
  ap.add_argument("--limits", type=float, nargs="+", default=None)
  ap.add_argument("--out", default="docs/reports/phase3_safe.json")
  args = ap.parse_args()
  global TASK
  TASK = TASKS[args.task]
  limits = tuple(args.limits) if args.limits else TASK["limits"]
  root = Path(args.root)
  if args.reference not in args.configs:
    ap.error("--configs must include --reference")
  data = {c: load(root, c, args.final_iter) for c in args.configs}
  ref = data[args.reference]
  if not ref:
    raise SystemExit(f"no finished runs for the reference config {args.reference}")
  if args.task == "reach" and list(ref[0]["cost_names"]) == ["drop", "table_force"]:
    ap.error("SafePickCube evaluation data requires --task pick (corner, bins and drop budget differ)")
  if args.task == "pick" and list(ref[0]["cost_names"]) != ["drop", "table_force"]:
    ap.error("--task pick requires SafePickCube drop/table_force evaluation data")
  if args.require_three_seeds:
    for c, runs in data.items():
      if sorted(r["seed"] for r in runs) != [0, 1, 2]:
        raise SystemExit(f"{c}: expected exactly seeds 0, 1, 2 with eval_{args.final_iter}")
      for r in runs:
        if not (np.array_equal(r["grid"], ref[0]["grid"])
                and r["returns"].shape == ref[0]["returns"].shape
                and r["costs"].shape == ref[0]["costs"].shape
                and np.array_equal(r["cost_names"], ref[0]["cost_names"])):
          raise SystemExit(f"{c} seed {r['seed']}: incompatible evaluation data")
  ref_total = np.mean([r["costs"].sum(-1).mean(0) for r in ref], axis=0)
  worst = np.argsort(ref_total)[-max(1, len(ref_total) // 10):]
  report = {"task": args.task, "final_iter": args.final_iter, "reference": args.reference, "worst_region_size": int(len(worst)),
            "corner_size": int(TASK["corner"](ref[0]["grid"]).sum()), "limits": list(limits),
            "eval_num_seeds": int(ref[0]["returns"].shape[0]), "eval_num_points": int(len(ref[0]["grid"]))}
  for c, runs in data.items():
    if not runs:
      continue
    per_seed = {r["seed"]: run_stats(r, limits, worst) for r in runs}
    keys = per_seed[next(iter(per_seed))].keys()
    agg = {k: {"mean": float(np.mean([s[k] for s in per_seed.values()])), "std": float(np.std([s[k] for s in per_seed.values()])), "n": len(per_seed)} for k in keys}
    names = [str(n) for n in runs[0]["cost_names"]]
    report[c] = {"summary": agg, "per_seed": per_seed, "cost_table_total": bins_table(runs),
                 **{f"cost_table_{n}": bins_table(runs, k) for k, n in enumerate(names)}}
  Path(args.out).parent.mkdir(parents=True, exist_ok=True)
  with open(args.out, "w") as f:
    json.dump(report, f, indent=1)
  first = next(c for c in args.configs if c in report)
  names = [k[len("cost_"):-len("_mean")] for k in report[first]["summary"] if k.startswith("cost_") and k.endswith("_mean") and k != "cost_total_mean"]
  cols = ("return_mean", "return_cvar10", "success_mean", "corner_success", "cost_total_mean", "cost_total_cvar10",
          "violation_any_mean", *(f"cost_{n}_{s}" for n in names for s in ("mean", "cvar10")), *(f"over_budget_{n}_mean" for n in names),
          "corner_cost_total", "split_half_r", "sampler_mass_in_corner", "sampler_ess_fraction")
  print("config".ljust(20) + " ".join(c[:14].rjust(15) for c in cols))
  for c in args.configs:
    if c not in report:
      continue
    s = report[c]["summary"]
    print(c.ljust(20) + " ".join((f"{s[k]['mean']:.3f}±{s[k]['std']:.3f}" if k in s else "-").rjust(15) for k in cols))
  (rd, re), (cd, ce) = TASK["rows"], TASK["cols"]
  print(f"cost tables: rows xi[{rd}] bins {re}, cols xi[{cd}] bins {ce}")
  for c in args.configs:
    if c in report:
      print(c, {k: v for k, v in report[c].items() if k.startswith("cost_table_")})


if __name__ == "__main__":
  main()
