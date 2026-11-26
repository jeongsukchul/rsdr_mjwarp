"""PyTorch GMMVI vs. the JAX reference on identical batches (fixtures from tools/jax_reference).

Measured on 2026-11-26 (float32, CPU): single-step max rel. error 6.4e-6, 30-step replay
max 2.8e-5, eta / KL bound / ridge identical, no success-failure flips. Tolerances keep
a ~8x margin over those measurements.
"""

import numpy as np
import pytest

from gmmvi_fixture_utils import STATE_KEYS, batch, load, make_gmmvi, max_rel_err, state_at, torch_state

REPLAYS = ["replay_cartpole_like_bm10", "replay_cos2d_bm10", "replay_ring3_bp1_uniform"]
SINGLE_STEP_TOL = 5e-5
REPLAY_TOL = 2e-4
EXACT_TOL = 1e-6  # eta, KL bounds, ridge: discrete logic, identical in the measurement


def _check(torch_s, ref, tol):
  for k in ("log_weights", "means", "chols", "reward_last"):
    assert max_rel_err(torch_s[k], ref[k]) < tol, k
  for k in ("last_etas", "kl_bounds", "l2"):
    assert max_rel_err(torch_s[k], ref[k]) < EXACT_TOL, k
  np.testing.assert_array_equal(torch_s["last_etas"] < 0, ref["last_etas"] < 0)


@pytest.mark.parametrize("name", REPLAYS)
def test_single_step_matches_jax(name):
  fx = load(name)
  for t in range(len(fx["steps"])):
    g = make_gmmvi(fx, state_at(fx, None if t == 0 else t - 1))
    g.update(*batch(fx, t))
    _check(torch_state(g), state_at(fx, t), SINGLE_STEP_TOL)


@pytest.mark.parametrize("name", REPLAYS)
def test_replay_matches_jax(name):
  fx = load(name)
  g = make_gmmvi(fx, state_at(fx, None))
  for t in range(len(fx["steps"])):
    g.update(*batch(fx, t))
    _check(torch_state(g), state_at(fx, t), REPLAY_TOL)


def test_fixture_keys_present():
  fx = load(REPLAYS[0])
  for k in STATE_KEYS:
    assert f"init_{k}" in fx and k in fx
