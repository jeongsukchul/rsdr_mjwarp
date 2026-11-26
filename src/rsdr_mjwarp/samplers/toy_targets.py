"""Analytic 2-D performance functions J(xi) for sampler tests.

The same formulas are implemented in NumPy in tools/jax_reference/gen_gmmvi_fixtures.py.
The RSDR target is nu_beta(xi) ∝ exp(beta * J(xi)) * Uniform(box).
"""

from __future__ import annotations

import math

import torch


def cos2d(xi: torch.Tensor) -> torch.Tensor:
  """target4_family default for d=2 on [0,1]^2: J = 0.75 + sum_i 0.125*cos(4*pi*x_i)."""
  return 0.75 + 0.125 * torch.cos(4 * math.pi * xi).sum(-1)


def cos2d_log_normalizer(beta: float) -> float:
  """log ∫_[0,1]^2 exp(beta*J) dx = beta*c + sum_i log I0(beta*a_i) (target4_log_normalizer)."""
  a = 0.125
  scaled = torch.tensor(beta * a, dtype=torch.float64)
  return beta * 0.75 + 2 * float(torch.special.i0(scaled).log())


def ring3(xi: torch.Tensor) -> torch.Tensor:
  """test_GMM.ipynb target3 on [0,1]^2 with J = -U, i.e. nu ∝ exp(-beta*U)."""
  x = 2.0 * (xi[..., 0] - 0.5)
  y = 2.0 * (xi[..., 1] - 0.5)
  r = torch.hypot(x, y)
  theta = torch.atan2(y, x)
  ring = torch.exp(-0.5 * ((r - 0.65) / 0.12) ** 2)
  return -torch.tanh(1.6 * ring * torch.cos(3 * theta))


def cartpole_like(xi: torch.Tensor) -> torch.Tensor:
  """Smooth stand-in for Cartpole returns on the RSDR box [0.01,30] x [-12,0]; J in [0.095, 0.95]."""
  m = xi[..., 0] / 30.0
  g = xi[..., 1] / 12.0
  return 0.05 + 0.9 * torch.exp(-1.5 * (m**2 + g**2))


TARGETS = {
  "cos2d": (cos2d, (0.0, 0.0), (1.0, 1.0)),
  "ring3": (ring3, (0.0, 0.0), (1.0, 1.0)),
  "cartpole_like": (cartpole_like, (0.01, -12.0), (30.0, 0.0)),
}


def grid_cell_centers(low, high, n: int, dtype=torch.float64) -> tuple[torch.Tensor, float]:
  """n x n cell-centred grid over the box; returns points [n*n, 2] and the cell area."""
  low = torch.as_tensor(low, dtype=dtype)
  high = torch.as_tensor(high, dtype=dtype)
  step = (high - low) / n
  axes = [low[d] + (torch.arange(n, dtype=dtype) + 0.5) * step[d] for d in range(2)]
  gx, gy = torch.meshgrid(axes[0], axes[1], indexing="xy")
  return torch.stack([gx.reshape(-1), gy.reshape(-1)], -1), float(step.prod())


def density_distances(log_p: torch.Tensor, log_q: torch.Tensor) -> dict[str, float]:
  """Distances between two densities given on the same grid (normalized on the grid)."""
  log_p = log_p - torch.logsumexp(log_p, 0)
  log_q = log_q - torch.logsumexp(log_q, 0)
  p, q = log_p.exp(), log_q.exp()
  safe = lambda a, b, w: torch.where(w > 0, w * (a - b), torch.zeros_like(w)).sum()
  return {
    "tv": float(0.5 * (p - q).abs().sum()),
    "kl_pq": float(safe(log_p, log_q, p)),  # KL(target || sampler)
    "kl_qp": float(safe(log_q, log_p, q)),  # KL(sampler || target), the objective
  }
