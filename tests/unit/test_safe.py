import numpy as np
import torch

from rsdr_mjwarp.evaluation.evaluator import cost_stats
from rsdr_mjwarp.safe.ppo import discounted_gae


def _rsl_rl_gae(rewards, values, dones, last_values, gamma, lam):
  """The loop of rsl_rl.algorithms.PPO.compute_returns (5.5.2), copied for comparison."""
  T = rewards.shape[0]
  returns = torch.zeros_like(rewards)
  advantage = 0
  for step in reversed(range(T)):
    next_values = last_values if step == T - 1 else values[step + 1]
    nt = 1.0 - dones[step].float()
    delta = rewards[step] + nt * gamma * next_values - values[step]
    advantage = delta + nt * gamma * lam * advantage
    returns[step] = advantage + values[step]
  return returns, returns - values


def test_gae_matches_rsl_rl_with_hard_dones():
  g = torch.Generator().manual_seed(0)
  T, N = 24, 16
  r, v = torch.randn(T, N, 1, generator=g), torch.randn(T, N, 1, generator=g)
  last = torch.randn(N, 1, generator=g)
  d = (torch.rand(T, N, 1, generator=g) < 0.1).byte()
  ref = _rsl_rl_gae(r, v, d, last, 0.99, 0.95)
  out = discounted_gae(r, v, last, 1.0 - d.float(), 0.99, 0.95)
  for a, b in zip(out, ref):
    assert torch.allclose(a, b, atol=1e-6)


def test_soft_continuation_scales_the_future():
  # One step, continuation c: return = r + c * gamma * V_last.
  r, v, last = torch.tensor([[[1.0]]]), torch.tensor([[[0.0]]]), torch.tensor([[2.0]])
  for c in (0.0, 0.5, 1.0):
    ret, _ = discounted_gae(r, v, last, torch.tensor([[[c]]]), 0.9, 0.95)
    assert torch.isclose(ret[0, 0, 0], torch.tensor(1.0 + c * 0.9 * 2.0))


def test_cost_stats_worst_is_high_cost():
  costs = np.zeros((2, 20, 1), np.float32)
  costs[:, 0, 0] = 10.0  # one bad xi
  costs[0, 1, 0] = 3.0  # violation in one seed only
  s = cost_stats(costs, ("keepout",), (5.0,))
  assert s["cost_keepout_max"] == 10.0
  assert s["cost_keepout_cvar10"] == (10.0 + 1.5) / 2  # top 2 of 20 xi
  assert np.isclose(s["violation_keepout_mean"], (1.0 + 0.5) / 20)
  assert np.isclose(s["over_budget_keepout_mean"], 1.0 / 20)
