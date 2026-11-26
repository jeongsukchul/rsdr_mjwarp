"""Distribution-level comparison with the JAX reference on toy targets (slow, CPU).

Measured on 2026-11-26 (scripts/gmmvi_toy_report.py, seeds 0-2): the port reaches the same
grid TV to the exact target as JAX (largest gap: cartpole_like beta=-10, 0.016 +- 0.011 vs
0.010). Excluded: ring3 beta=-10 with mixture sampling, where the reference itself fails
(TV 0.996; port 0.71 +- 0.19): starved low-weight components drift to the tanh-saturated
box boundary. That failure mode is a property of the reference algorithm.
"""

import pytest

from gmmvi_fixture_utils import load, make_gmmvi, state_at
from rsdr_mjwarp.samplers.gmmvi import core
from rsdr_mjwarp.samplers.toy_targets import TARGETS, density_distances, grid_cell_centers

CASES = [
  "long_cartpole_like_bm10",
  "long_cos2d_bm10",
  "long_cos2d_bp0",
  "long_cos2d_bp1",
  "long_ring3_bp0",
  "long_ring3_bp1",
  "long_ring3_bm10_uniform",
]


@pytest.mark.slow
@pytest.mark.parametrize("name", CASES)
def test_converges_like_jax(name):
  fx = load(name)
  fn = TARGETS[str(fx["target_name"])][0]
  pts, _ = grid_cell_centers(fx["low"], fx["high"], 256)
  log_target = float(fx["beta"]) * fn(pts)
  jax_g = make_gmmvi(fx, state_at(fx, len(fx["steps"]) - 1))
  jax_d = density_distances(log_target, core.log_density(jax_g.state, pts.float(), jax_g.box)[0].double())

  g = make_gmmvi(fx, None, seed=0)
  n, beta = int(fx["num_samples"]), float(fx["beta"])
  for _ in range(int(fx["steps"][-1])):
    xi, comps = g.sample(n, uniform_components=bool(fx["uniform_components"]))
    g.update(xi, beta * fn(xi), comps)
  d = density_distances(log_target, core.log_density(g.state, pts.float(), g.box)[0].double())
  assert d["tv"] <= jax_d["tv"] + 0.05
  assert d["kl_qp"] <= jax_d["kl_qp"] + 0.02
