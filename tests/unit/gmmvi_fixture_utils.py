"""Helpers to load JAX GMMVI fixtures (tools/jax_reference/gen_gmmvi_fixtures.py)."""

from pathlib import Path

import numpy as np
import torch

from rsdr_mjwarp.samplers.gmmvi.sampler import GMMVI, GMMVIConfig

FIXTURE_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "gmmvi"
STATE_KEYS = ("log_weights", "means", "chols", "l2", "last_etas", "kl_bounds", "reward_prev", "reward_last")


def load(name: str) -> dict:
  with np.load(FIXTURE_DIR / f"{name}.npz") as f:
    return {k: f[k] for k in f.files}


def state_at(fx: dict, index: int | None) -> dict:
  """State before the first update (index=None) or after recorded update `index`."""
  if index is None:
    return {k: fx[f"init_{k}"] for k in STATE_KEYS}
  return {k: fx[k][index] for k in STATE_KEYS}


def make_gmmvi(fx: dict, state: dict | None = None, seed: int = 0, dtype: str = "float32") -> GMMVI:
  cfg = GMMVIConfig(prior_scale=float(fx["prior_scale"]), dtype=dtype)
  g = GMMVI(torch.as_tensor(fx["low"]), torch.as_tensor(fx["high"]), cfg, seed=seed)
  if state is not None:
    g.load_state_dict(
      {
        "log_weights": state["log_weights"],
        "means": state["means"],
        "chols": state["chols"],
        "l2_regularizers": state["l2"],
        "last_etas": state["last_etas"],
        "kl_bounds": state["kl_bounds"],
        "reward_prev": state["reward_prev"],
        "reward_last": state["reward_last"],
        "num_updates": 0,
      }
    )
  return g


def torch_state(g: GMMVI) -> dict:
  return {
    "log_weights": g.state.log_weights.numpy(),
    "means": g.state.means.numpy(),
    "chols": g.state.chols.numpy(),
    "l2": g.l2_regularizers.numpy(),
    "last_etas": g.last_etas.numpy(),
    "kl_bounds": g.kl_bounds.numpy(),
    "reward_prev": g.reward_prev.numpy(),
    "reward_last": g.reward_last.numpy(),
  }


def batch(fx: dict, t: int):
  return (
    torch.as_tensor(fx["xi"][t]),
    torch.as_tensor(fx["target_lnpdf"][t]),
    torch.as_tensor(fx["mapping"][t]).long(),
  )


def max_rel_err(a: np.ndarray, b: np.ndarray) -> float:
  """max |a-b| / (1 + |b|) over finite entries; inf if finiteness differs."""
  fa, fb = np.isfinite(a), np.isfinite(b)
  if not np.array_equal(fa, fb):
    return float("inf")
  if not fa.any():
    return 0.0
  return float(np.max(np.abs(a[fa] - b[fb]) / (1.0 + np.abs(b[fb]))))
