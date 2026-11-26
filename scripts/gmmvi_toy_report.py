"""Toy convergence of the PyTorch GMMVI vs. the JAX reference (Phase 1, stage A).

For each long-run JAX fixture, runs the PyTorch sampler with the same target, beta,
prior and iteration count (its own RNG, several seeds), and reports grid distances
to the exact target nu_beta ∝ exp(beta * J) on the box, for both implementations.

  .venv/bin/python scripts/gmmvi_toy_report.py --seeds 0 1 2 --out docs/reports/gmmvi_toy.json
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests" / "unit"))

from gmmvi_fixture_utils import FIXTURE_DIR, load, make_gmmvi, state_at  # noqa: E402

from rsdr_mjwarp.samplers.gmmvi import core  # noqa: E402
from rsdr_mjwarp.samplers.toy_targets import TARGETS, density_distances, grid_cell_centers  # noqa: E402

GRID = 256


def grid_log_density(g, pts):
  return core.log_density(g.state, pts.to(g.dtype), g.box)[0].double()


def run_torch(fx, seed):
  fn = TARGETS[str(fx["target_name"])][0]
  g = make_gmmvi(fx, None, seed=seed)
  n = int(fx["num_samples"])
  beta = float(fx["beta"])
  uniform = bool(fx["uniform_components"])
  iters = int(fx["steps"][-1])
  for _ in range(iters):
    xi, comps = g.sample(n, uniform_components=uniform)
    g.update(xi, beta * fn(xi), comps)
  return g


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
  ap.add_argument("--only", nargs="*", default=None)
  ap.add_argument("--out", default=None)
  args = ap.parse_args()
  names = sorted(p.stem for p in FIXTURE_DIR.glob("long_*.npz"))
  if args.only:
    names = [n for n in names if n in args.only]
  rows = []
  for name in names:
    fx = load(name)
    fn = TARGETS[str(fx["target_name"])][0]
    pts, _ = grid_cell_centers(fx["low"], fx["high"], GRID)
    log_target = float(fx["beta"]) * fn(pts)
    jax_g = make_gmmvi(fx, state_at(fx, len(fx["steps"]) - 1))
    jax_logq = grid_log_density(jax_g, pts)
    row = {"name": name, "beta": float(fx["beta"]), "iters": int(fx["steps"][-1])}
    row["jax"] = density_distances(log_target, jax_logq)
    row["torch"] = []
    for seed in args.seeds:
      t0 = time.perf_counter()
      g = run_torch(fx, seed)
      dt = time.perf_counter() - t0
      logq = grid_log_density(g, pts)
      d = density_distances(log_target, logq)
      d["tv_to_jax"] = density_distances(jax_logq, logq)["tv"]
      d["seconds"] = dt
      row["torch"].append(d)
    rows.append(row)
    t = row["torch"]
    print(
      f"{name:32s} beta={row['beta']:+5.1f}  TV jax={row['jax']['tv']:.3f} "
      f"torch={np.mean([r['tv'] for r in t]):.3f}±{np.std([r['tv'] for r in t]):.3f}  "
      f"KL(q||p) jax={row['jax']['kl_qp']:.3f} torch={np.mean([r['kl_qp'] for r in t]):.3f}  "
      f"TV(torch,jax)={np.mean([r['tv_to_jax'] for r in t]):.3f}  "
      f"{np.mean([r['seconds'] for r in t]) / row['iters'] * 1e3:.1f} ms/update",
      flush=True,
    )
  if args.out:
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
  main()
