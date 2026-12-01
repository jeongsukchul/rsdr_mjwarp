"""Phase 3 SafePick: metrics over the eval checkpoints (every 250 iterations) per config.

Per run and checkpoint: success mean, corner success (cube mass scale >= 4.17 and pad
friction <= 0.75), return mean / CVaR10, drop mean / CVaR10 (per-xi seed means first).
Prints the seed mean (and per-seed values for corner success) per checkpoint.

  .venv/bin/python scripts/safe_pick_trend.py lag_udr_long lag_rsdr_rewardscore_long
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np


def top(x: np.ndarray, frac: float = 0.1, high: bool = True) -> float:
  s = np.sort(x)
  m = max(1, int(frac * len(s)))
  return float(s[-m:].mean() if high else s[:m].mean())


def stats(f: Path) -> dict[str, float]:
  with np.load(f) as z:
    g, ret, cost, succ = z["grid"], z["returns"].mean(0), z["costs"][:, :, 0].mean(0), z["success"].mean(0)
  corner = (g[:, 0] >= 4.1667) & (g[:, 1] <= 0.75)
  return {"succ": float(succ.mean()), "corner": float(succ[corner].mean()), "ret": float(ret.mean()),
          "ret_cvar": top(ret, high=False), "drop": float(cost.mean()), "drop_cvar": top(cost)}


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("configs", nargs="+")
  ap.add_argument("--root", default="runs/safe_pick_main")
  args = ap.parse_args()
  for c in args.configs:
    runs = sorted((Path(args.root) / c).glob("*/*_s*"))
    data = {}
    for d in runs:
      seed = int(re.search(r"_s(\d+)$", d.name).group(1))
      for f in (d / "eval").glob("eval_*.npz"):
        it = int(f.stem.split("_")[1])
        data.setdefault(it, {})[seed] = stats(f)
    print(f"== {c} ({len(runs)} runs)")
    print("iter  n   succ  corner (per seed)          ret    ret_cvar  drop  drop_cvar")
    for it in sorted(data):
      s = data[it]
      m = {k: np.mean([v[k] for v in s.values()]) for k in next(iter(s.values()))}
      per = " ".join(f"{s[k]['corner']:.3f}" for k in sorted(s))
      print(f"{it:5d} {len(s)}  {m['succ']:.2f}  {m['corner']:.3f} ({per}){' ' * max(0, 20 - len(per))} "
            f"{m['ret']:6.1f} {m['ret_cvar']:7.1f}  {m['drop']:5.2f} {m['drop_cvar']:6.2f}")


if __name__ == "__main__":
  main()
