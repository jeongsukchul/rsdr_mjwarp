"""Residuals of SafePickCube runs against a UDR return-cost frontier (phase3_safe.md 10.9).

The frontier is a straight line per metric vs uniform-eval drop mean, fitted on the UDR
budget-sweep runs (--sweep, at --sweep-iter); it is shifted to pass through --anchor (at the
evaluated iterations), then each config's per-seed residual is metric - line(drop mean).

  .venv/bin/python scripts/safe_pick_frontier_resid.py                     # 2000-iter slope, anchored at lag_udr_long
  .venv/bin/python scripts/safe_pick_frontier_resid.py --sweep lag_udr_long lag_udr_b3.5_long lag_udr_b2.5_long \
      --sweep-iter 5000                                                     # frontier measured at 5000
"""
import argparse
import glob

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="runs/safe_pick_main")
ap.add_argument("--sweep", nargs="+", default=["lag_udr", "lag_udr_b3.5", "lag_udr_b2.5"])
ap.add_argument("--sweep-iter", type=int, default=2000)
ap.add_argument("--anchor", default="lag_udr_long")
ap.add_argument("--configs", nargs="+", default=["lag_udr_long", "lag_rsdr_rewardscore_long",
                "lag_rsdr_dualcost_rate_late_s1_long", "lag_rsdr_dualcost_rate_late_s6_long"])
ap.add_argument("--iters", nargs="+", type=int, default=[5000])
a = ap.parse_args()
KEYS = ("ret", "rcv", "succ", "corner", "dcv")


def tail(x, f=0.1, high=True):
  s = np.sort(x)
  m = max(1, int(f * len(s)))
  return s[-m:].mean() if high else s[:m].mean()


def stats(f):
  z = np.load(f)
  g = z["grid"]
  r, c, s = z["returns"].mean(0), z["costs"][:, :, 0].mean(0), z["success"].mean(0)
  corner = (g[:, 0] >= 4.1667) & (g[:, 1] <= 0.75)  # mass scale >= 4.17, pad friction <= 0.75
  return dict(ret=r.mean(), rcv=tail(r, high=False), drop=c.mean(), dcv=tail(c), succ=s.mean(), corner=s[corner].mean())


def runs(c, its):
  out = []
  for d in sorted(glob.glob(f"{a.root}/{c}/*/*_s*")):
    v = [stats(f"{d}/eval/eval_{i}.npz") for i in its]
    out.append({k: np.mean([x[k] for x in v]) for k in v[0]})
  if not out:
    raise SystemExit(f"no runs with eval_{its} under {a.root}/{c}")
  return out


U = [r for c in a.sweep for r in runs(c, [a.sweep_iter])]
x = np.array([u["drop"] for u in U])
slope = {}
for k in KEYS:
  y = np.array([u[k] for u in U])
  p, q = np.polyfit(x, y, 1)
  slope[k] = (p, (y - (p * x + q)).std(ddof=2))
print(f"frontier from {a.sweep} @ {a.sweep_iter} ({len(U)} runs): slope, resid sd per metric vs drop mean")
print("  " + ", ".join(f"{k} {p:+.2f} (sd {s:.2f})" for k, (p, s) in slope.items()))
ref = runs(a.anchor, a.iters)
rd = np.mean([r["drop"] for r in ref])
print(f"anchored at {a.anchor} @ {a.iters} (drop mean {rd:.2f})")
for c in a.configs:
  rs = runs(c, a.iters)
  m = {k: np.mean([r[k] for r in rs]) for k in rs[0]}
  print(f"\n{c}: " + ", ".join(f"{k} {v:.3f}" for k, v in m.items()))
  for k in KEYS:
    refm = np.mean([r[k] for r in ref])
    res = [r[k] - (refm + slope[k][0] * (r["drop"] - rd)) for r in rs]
    print(f"   resid {k:6s} {np.mean(res):+8.3f} ({', '.join(f'{v:+.3f}' for v in res)})")
