"""Evaluation grid and robustness statistics, matching the JAX reference.

Grid: learning/agents/sampler_ppo/evaluation.py make_2d_dynamics_grid (equal-area cell
centres, float32, flattened with meshgrid 'xy' order: k -> (x[k % nx], y[k // nx])).
Statistics: learning/module/wrapper/evaluator.py — returns are first averaged over
evaluation seeds per xi, then summarized over xi; CVaR_a = mean of the floor(a*N) worst.
"""

from __future__ import annotations

import numpy as np
import scipy.stats


def reference_grid(num_points: int, low, high) -> np.ndarray:
  dim_x = int(np.floor(np.sqrt(num_points)))
  while dim_x > 1 and num_points % dim_x != 0:
    dim_x -= 1
  if num_points % dim_x != 0:
    dim_x = 1
  dim_y = num_points // dim_x
  if dim_x > dim_y:
    dim_x, dim_y = dim_y, dim_x
  low = np.asarray(low, dtype=np.float32)
  high = np.asarray(high, dtype=np.float32)
  xs = low[0] + (np.arange(dim_x, dtype=np.float32) + np.float32(0.5)) * (high[0] - low[0]) / np.float32(dim_x)
  ys = low[1] + (np.arange(dim_y, dtype=np.float32) + np.float32(0.5)) * (high[1] - low[1]) / np.float32(dim_y)
  x, y = np.meshgrid(xs, ys)
  return np.c_[x.ravel(), y.ravel()].astype(np.float32)


def sobol_points(num_points: int, low, high, seed: int = 0) -> np.ndarray:
  """Scrambled Sobol points in the box (deterministic for a seed)."""
  import torch

  low = np.asarray(low, dtype=np.float64)
  high = np.asarray(high, dtype=np.float64)
  u = torch.quasirandom.SobolEngine(len(low), scramble=True, seed=seed).draw(num_points, dtype=torch.float64).numpy()
  return (low + u * (high - low)).astype(np.float32)


def evaluation_points(kind: str, grid_size: int, num_points: int, low, high, seed: int = 0) -> np.ndarray:
  if kind == "grid":
    if len(low) != 2:
      raise ValueError(f"grid evaluation needs a 2-D domain, got {len(low)}-D; use sobol")
    return reference_grid(grid_size * grid_size, low, high)
  if kind == "sobol":
    return sobol_points(num_points, low, high, seed)
  raise ValueError(f"unknown evaluation point set {kind!r}")


def summarize(per_xi: np.ndarray) -> dict[str, float]:
  """Statistics over xi of the seed-averaged returns."""
  r = np.asarray(per_xi, dtype=np.float64)
  n = r.shape[0]
  s = np.sort(r)
  return {
    "mean": float(np.mean(r)),
    "std": float(np.std(r)),
    "min": float(np.min(r)),
    "max": float(np.max(r)),
    "p12": float(np.percentile(r, 12.5)),
    "p25": float(np.percentile(r, 25)),
    "p75": float(np.percentile(r, 75)),
    "iqm": float(scipy.stats.trim_mean(r, proportiontocut=0.25, axis=None)),
    "cvar20": float(np.mean(s[: int(n * 0.2)])),
    "cvar10": float(np.mean(s[: int(n * 0.1)])),
  }


def aggregate(returns: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
  """returns: [num_seeds, num_xi] -> (per-xi seed mean [num_xi], statistics over xi)."""
  returns = np.asarray(returns)
  if returns.ndim != 2:
    raise ValueError(f"expected [num_seeds, num_xi], got {returns.shape}")
  per_xi = returns.mean(axis=0)
  return per_xi, summarize(per_xi)
