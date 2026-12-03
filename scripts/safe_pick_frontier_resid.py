"""Residuals of SafePickCube runs against a UDR return-cost frontier.

Fit a line per metric vs uniform-eval mean drop on the UDR budget sweep.
By default keep the historical comparison: shift the fitted slope through
--anchor at --iters. Use --unshifted for a measured, same-length frontier.
With multiple checkpoints, average *within each training seed* before fitting
or scoring; checkpoints are not independent training seeds.

  .venv/bin/python scripts/safe_pick_frontier_resid.py
  .venv/bin/python scripts/safe_pick_frontier_resid.py --sweep lag_udr_long lag_udr_b3.5_long lag_udr_b2.5_long \
      --sweep-iter 5000 --unshifted --require-three-seeds --out docs/reports/frontier.json
  # For a late-training average, pass the same checkpoints to --sweep-iters and --iters.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

KEYS = ("ret", "rcv", "succ", "corner", "dcv")
DEFAULT_SWEEP = ("lag_udr", "lag_udr_b3.5", "lag_udr_b2.5")
DEFAULT_CONFIGS = ("lag_udr_long", "lag_rsdr_rewardscore_long",
                   "lag_rsdr_dualcost_rate_late_s1_long", "lag_rsdr_dualcost_rate_late_s6_long")


def seed_dirs(root, config, require_three_seeds=False):
  out = {}
  for d in sorted((Path(root) / config).glob("*/*_s*")):
    m = re.search(r"_s(\d+)$", d.name)
    if not d.is_dir() or not m:
      continue
    seed = int(m.group(1))
    if seed in out:
      raise ValueError(f"{config}: duplicate training seed {seed}")
    out[seed] = d
  if not out:
    raise ValueError(f"{config}: no run directories")
  if require_three_seeds and sorted(out) != [0, 1, 2]:
    raise ValueError(f"{config}: expected exactly training seeds 0, 1, 2, got {sorted(out)}")
  return dict(sorted(out.items()))


def corner_mask(grid):
  return (grid[:, 0] >= 4.1667) & (grid[:, 1] <= 0.75)


class EvalReader:
  """Validate the cost ordering, evaluation shape and shared Sobol grid."""

  def __init__(self):
    self.grid = None
    self.shape = None

  def read(self, path):
    with np.load(path) as z:
      d = {k: z[k] for k in z.files}
    r, c, s, g = d["returns"], d["costs"], d["success"], d["grid"]
    if (r.ndim != 2 or g.shape != (r.shape[1], 4) or s.shape != r.shape
        or c.shape != (*r.shape, 2) or list(d["cost_names"]) != ["drop", "table_force"]
        or not all(np.isfinite(v).all() for v in (r, c, s, g)) or not corner_mask(g).any()):
      raise ValueError(f"{path}: invalid SafePickCube evaluation data")
    if self.grid is None:
      self.grid, self.shape = g, r.shape
    elif self.shape != r.shape or not np.array_equal(self.grid, g):
      raise ValueError(f"{path}: inconsistent evaluation seeds or Sobol grid")
    return d

  def metadata(self):
    return {"eval_num_seeds": int(self.shape[0]), "eval_num_points": int(self.shape[1]),
            "corner_size": int(corner_mask(self.grid).sum())}


def tail(x, f=0.1, high=True):
  s = np.sort(x)
  m = max(1, int(f * len(s)))
  return float(s[-m:].mean() if high else s[:m].mean())


def stats(d):
  r = d["returns"].mean(0)
  c = d["costs"][:, :, 0].mean(0)
  s = d["success"].mean(0)
  return {"ret": float(r.mean()), "rcv": tail(r, high=False), "drop": float(c.mean()),
          "dcv": tail(c), "succ": float(s.mean()), "corner": float(s[corner_mask(d["grid"])].mean())}


def summary(rows):
  return {k: {"mean": float(np.mean([r[k] for r in rows])),
              "std": float(np.std([r[k] for r in rows])), "n": len(rows)}
          for k in rows[0]}


def analyze(root, sweep, sweep_iters, anchor, configs, iters, *, unshifted=False, require_three_seeds=False):
  reader = EvalReader()
  cache = {}

  def runs(config, its):
    key = config, tuple(its)
    if key not in cache:
      out = {}
      for seed, d in seed_dirs(root, config, require_three_seeds).items():
        rows = [stats(reader.read(d / "eval" / f"eval_{i}.npz")) for i in its]
        out[seed] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
      cache[key] = out
    return cache[key]

  sweep_rows = {c: runs(c, sweep_iters) for c in sweep}
  udr = [r for rows in sweep_rows.values() for r in rows.values()]
  x = np.array([r["drop"] for r in udr])
  if len(x) < 3 or np.ptp(x) <= 1e-7:
    raise ValueError("UDR sweep needs at least three runs and distinct mean drop values")
  lo, hi = float(x.min()), float(x.max())
  ref = None if unshifted else summary(list(runs(anchor, iters).values()))
  fit = {}
  for k in KEYS:
    y = np.array([r[k] for r in udr])
    p, q = np.polyfit(x, y, 1)
    intercept = q if unshifted else ref[k]["mean"] - p * ref["drop"]["mean"]
    fit[k] = {"slope": float(p), "intercept": float(intercept), "ols_intercept": float(q),
              "udr_residual_sd": float((y - (p * x + q)).std(ddof=2))}
  report = {"sweep": list(sweep), "sweep_iters": list(sweep_iters), "iters": list(iters),
            "anchor": None if unshifted else anchor, "intercept_mode": "ols" if unshifted else "anchored",
            "sweep_drop_range": [lo, hi], "sweep_n": len(udr), "fit": fit,
            "sweep_runs": {c: {"per_seed": rows, "summary": summary(list(rows.values()))}
                           for c, rows in sweep_rows.items()}, "configs": {}}
  for c in configs:
    rs = runs(c, iters)
    residuals = {seed: {k: r[k] - (fit[k]["slope"] * r["drop"] + fit[k]["intercept"]) for k in KEYS}
                 for seed, r in rs.items()}
    report["configs"][c] = {
      "summary": summary(list(rs.values())), "residual_summary": summary(list(residuals.values())),
      "per_seed": {seed: {"metrics": r, "residuals": residuals[seed], "within_sweep_drop_range": lo <= r["drop"] <= hi}
                   for seed, r in rs.items()},
    }
  report["evaluation"] = reader.metadata()
  return report


def main():
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("--root", default="runs/safe_pick_main")
  ap.add_argument("--sweep", nargs="+", default=DEFAULT_SWEEP)
  group = ap.add_mutually_exclusive_group()
  group.add_argument("--sweep-iter", type=int, default=2000)
  group.add_argument("--sweep-iters", nargs="+", type=int)
  ap.add_argument("--anchor", default="lag_udr_long")
  ap.add_argument("--configs", nargs="+", default=DEFAULT_CONFIGS)
  ap.add_argument("--iters", nargs="+", type=int, default=[5000])
  ap.add_argument("--unshifted", action="store_true", help="use the fitted OLS intercept, without anchoring")
  ap.add_argument("--require-three-seeds", action="store_true")
  ap.add_argument("--out", type=Path, help="also save the fit, per-seed metrics/residuals and support to JSON")
  a = ap.parse_args()
  sweep_iters = a.sweep_iters or [a.sweep_iter]
  for its in (sweep_iters, a.iters):
    if min(its) < 0 or len(its) != len(set(its)):
      ap.error("iterations must be distinct nonnegative checkpoints")
  report = analyze(a.root, a.sweep, sweep_iters, a.anchor, a.configs, a.iters,
                   unshifted=a.unshifted, require_three_seeds=a.require_three_seeds)
  print(f"frontier from {a.sweep} @ {sweep_iters} ({report['sweep_n']} runs); {report['intercept_mode']} intercept")
  print("  " + ", ".join(f"{k} {p['slope']:+.2f} (sd {p['udr_residual_sd']:.2f})" for k, p in report["fit"].items()))
  print(f"UDR mean-drop range: {report['sweep_drop_range']}; evaluated @ {a.iters}")
  if report["anchor"]:
    print(f"anchored at {report['anchor']}")
  for c, row in report["configs"].items():
    print(f"\n{c}: " + ", ".join(f"{k} {v['mean']:.3f}" for k, v in row["summary"].items()))
    for k, m in row["residual_summary"].items():
      res = [v["residuals"][k] for v in row["per_seed"].values()]
      print(f"   resid {k:6s} {m['mean']:+8.3f} ({', '.join(f'{v:+.3f}' for v in res)})")
    if not all(v["within_sweep_drop_range"] for v in row["per_seed"].values()):
      print("   warning: seed(s) outside UDR mean-drop range (extrapolation)")
  if a.out:
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
  main()
