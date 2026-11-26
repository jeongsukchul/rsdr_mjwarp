"""Evaluation grid and aggregation match the JAX reference."""

from pathlib import Path

import numpy as np
import pytest
import scipy.stats

from rsdr_mjwarp.evaluation.metrics import aggregate, reference_grid, summarize

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "eval" / "grid_cartpole.npz"


@pytest.mark.parametrize("n", [64 * 64, 128 * 128])
def test_grid_matches_reference(n):
  with np.load(FIXTURE) as f:
    ref, low, high = f[f"grid_{n}"], f["low"], f["high"]
  np.testing.assert_array_equal(reference_grid(n, low, high), ref)


def test_grid_flattening_order():
  g = reference_grid(64 * 64, (0.01, -12.0), (30.0, 0.0))
  step = np.array([29.99 / 64, 12.0 / 64])
  # k -> (mass[k % 64], gravity[k // 64]); reshape(64, 64) is [gravity, mass].
  np.testing.assert_allclose(g[1], [0.01 + 1.5 * step[0], -12.0 + 0.5 * step[1]], rtol=1e-6)
  np.testing.assert_allclose(g[64], [0.01 + 0.5 * step[0], -12.0 + 1.5 * step[1]], rtol=1e-6)


def test_summary_matches_reference_formulas():
  rng = np.random.default_rng(0)
  r = rng.uniform(0, 1000, size=4096).astype(np.float32)
  s = summarize(r)
  ref_sorted = np.sort(r)
  assert s["cvar10"] == pytest.approx(np.mean(ref_sorted[: int(4096 * 0.1)]), rel=1e-6)  # 409 cells
  assert s["cvar20"] == pytest.approx(np.mean(ref_sorted[: int(4096 * 0.2)]), rel=1e-6)
  assert s["iqm"] == pytest.approx(scipy.stats.trim_mean(r, proportiontocut=0.25, axis=None), rel=1e-6)
  assert s["p12"] == pytest.approx(np.percentile(r, 12.5), rel=1e-6)
  assert s["min"] == pytest.approx(r.min()) and s["mean"] == pytest.approx(r.mean(), rel=1e-6)


def test_seed_mean_before_statistics_differs_from_pooling():
  # Two xi, two seeds: xi 0 fails on one seed only, xi 1 always gets 500.
  returns = np.array([[0.0, 500.0], [1000.0, 500.0]])
  per_xi, stats = aggregate(returns)
  np.testing.assert_allclose(per_xi, [500.0, 500.0])
  assert stats["min"] == 500.0  # per-xi seed mean first (reference definition)
  assert summarize(returns.ravel())["min"] == 0.0  # pooling episodes would change the metric
  with pytest.raises(ValueError):
    aggregate(np.zeros(4))
