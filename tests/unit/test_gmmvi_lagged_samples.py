"""GMMVI updates with samples drawn from earlier GMM states (per_episode_max_lag > 0)."""

import math

import pytest
import torch

from gmmvi_fixture_utils import load, make_gmmvi
from rsdr_mjwarp.samplers.gmmvi import core
from rsdr_mjwarp.samplers.toy_targets import TARGETS, density_distances, grid_cell_centers


def _gmm(k=3, dim=2, seed=0):
  g = torch.Generator().manual_seed(seed)
  means = torch.randn(k, dim, generator=g, dtype=torch.float64)
  a = torch.randn(k, dim, dim, generator=g, dtype=torch.float64) * 0.3
  chols = torch.linalg.cholesky(a @ a.transpose(1, 2) + 0.2 * torch.eye(dim, dtype=torch.float64))
  return means, chols


def _normal_logpdf(y, mean, chol):
  d = y.shape[-1]
  z = torch.linalg.solve_triangular(chol, (y - mean).T, upper=False).T
  return -0.5 * d * math.log(2 * math.pi) - torch.log(torch.diagonal(chol)).sum() - 0.5 * z.square().sum(-1)


def test_one_generation_equals_single_background():
  means, chols = _gmm()
  y = torch.randn(50, 2, dtype=torch.float64)
  mapping = torch.tensor([0] * 20 + [2] * 30)
  single = core.background_log_density(y, mapping, means, chols)
  multi = core.multi_background_log_density(y, mapping, torch.zeros(50, dtype=torch.long), [(means, chols)])
  torch.testing.assert_close(multi, single)


def test_two_generations_is_the_count_weighted_mixture():
  (m0, c0), (m1, c1) = _gmm(seed=1), _gmm(seed=2)
  y = torch.randn(40, 2, dtype=torch.float64)
  mapping = torch.tensor([0] * 10 + [1] * 5 + [1] * 15 + [2] * 10)
  gen = torch.tensor([0] * 15 + [1] * 25)
  got = core.multi_background_log_density(y, mapping, gen, [(m0, c0), (m1, c1)])
  # By hand: sum over (generation, component) of count / N * N(y; mean, cov).
  pairs = {(0, 0): 10, (0, 1): 5, (1, 1): 15, (1, 2): 10}
  dens = sum(
    n / 40 * torch.exp(_normal_logpdf(y, (m0, m1)[g][k], (c0, c1)[g][k])) for (g, k), n in pairs.items()
  )
  torch.testing.assert_close(got, torch.log(dens))


@pytest.mark.slow
@pytest.mark.parametrize("name", ["long_cartpole_like_bm10", "long_cos2d_bm10"])
def test_lag_one_updates_converge_like_fresh_samples(name):
  """Every update uses a batch drawn from the previous GMM state (importance-weighted)."""
  fx = load(name)
  fn = TARGETS[str(fx["target_name"])][0]
  pts, _ = grid_cell_centers(fx["low"], fx["high"], 256)
  log_target = float(fx["beta"]) * fn(pts)
  n, beta, steps = int(fx["num_samples"]), float(fx["beta"]), int(fx["steps"][-1])

  def run(lag: int):
    g = make_gmmvi(fx, None, seed=0)
    pending = []  # (xi, comps, snapshot) drawn before earlier updates
    for _ in range(steps):
      xi, comps = g.sample(n)
      pending.append((xi, comps, g.snapshot()))
      if len(pending) <= lag:
        continue
      xi, comps, snap = pending.pop(0)
      if lag == 0:
        g.update(xi, beta * fn(xi), comps)
      else:
        g.update(xi, beta * fn(xi), comps, gen_index=torch.zeros(n, dtype=torch.long), snapshots=[snap])
    return density_distances(log_target, core.log_density(g.state, pts.float(), g.box)[0].double())

  fresh, lagged = run(0), run(1)
  assert lagged["tv"] <= fresh["tv"] + 0.05
  assert lagged["kl_qp"] <= fresh["kl_qp"] + 0.05
