"""mjlab Cartpole vs the JAX reference (MJX impl=warp / impl=jax), Phase 0.

Tolerances are relative to the reference's own spread between its two MJX backends,
measured on 2026-11-26 (docs/reports/physics_parity.json):
  * one step from identical states, slider limit inactive: mjlab vs MJX-warp <= 1.9e-6
    (qvel) -> tolerance 1e-5;
  * one step at the slider limit (1 solver iteration, warm start 0): mjlab vs MJX-warp up to
    7.5e-2, MJX-warp vs MJX-jax up to 9.1e-2 -> within 1.5 x max(backend spread, 1e-3);
  * 300-step open loop: within 2 x max(backend spread, 1e-4) per scenario.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.gpu
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))


@pytest.fixture(scope="module")
def parity():
  import physics_parity_report as ppr

  with np.load(ppr.FIXTURE) as f:
    fx = {k: f[k] for k in f.files}
  return fx, ppr.run_mjlab(fx, "jax_compat")


def test_one_step_free(parity):
  fx, r = parity
  free = np.abs(fx["onestep_qpos_in"][..., 0]) <= 1.75
  err = np.abs(r["onestep_qvel"] - fx["onestep_qvel_warp"]).max(axis=-1)
  assert float(err[free].max()) < 1e-5


def test_one_step_at_limit_within_backend_spread(parity):
  fx, r = parity
  lim = np.abs(fx["onestep_qpos_in"][..., 0]) > 1.75
  err = np.where(lim, np.abs(r["onestep_qvel"] - fx["onestep_qvel_warp"]).max(axis=-1), 0).max(axis=1)
  spread = np.where(lim, np.abs(fx["onestep_qvel_jax"] - fx["onestep_qvel_warp"]).max(axis=-1), 0).max(axis=1)
  assert np.all(err <= 1.5 * np.maximum(spread, 1e-3)), (err, spread)


def test_open_loop_within_backend_spread(parity):
  fx, r = parity
  err = np.abs(r["open_qpos"] - fx["open_qpos_warp"]).max(axis=(1, 2))
  spread = np.abs(fx["open_qpos_jax"] - fx["open_qpos_warp"]).max(axis=(1, 2))
  assert np.all(err <= 2.0 * np.maximum(spread, 1e-4)), (err, spread)
