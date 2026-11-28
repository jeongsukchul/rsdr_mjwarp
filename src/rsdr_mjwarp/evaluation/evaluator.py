"""Grid evaluation over the xi domain with a dedicated env (reused across evaluations).

Each (grid point, seed) pair in a batch gets its own world; xi is written once and never
resampled (nothing is pending, so auto-resets keep it). ``seed_batch`` evaluation seeds
run side by side in one env of ``grid * seed_batch`` worlds (world k: grid point
k % num_xi, seed slot k // num_xi), because an mjlab step costs about the same for 4k
and 40k worlds. For every batch the env is reset with a seeded RNG and the deterministic
policy runs one full episode; the undiscounted sum of raw rewards is stored as R[seed, xi].
seed_batch=1 reproduces the sequential evaluation (one reset per seed, RNG seed+s).

If the env has a cost event term (Phase 3, rsdr_mjwarp.safe.cost), the per-step costs are
summed per episode as C[seed, xi, k] (raw, not multiplied by dt) and aggregated like the
returns but with the worst cases on the high side: per-xi seed mean, then mean, CVaR10
(mean of the highest 10%) and max over xi; plus the violation rate (fraction of
episodes with any cost) and, with ``cost_limits``, the fraction of episodes over budget.
"""

from __future__ import annotations

import copy
import time

import numpy as np
import torch

from rsdr_mjwarp.attach.terms import RsdrEnvState
from rsdr_mjwarp.evaluation.metrics import aggregate, reference_grid
from rsdr_mjwarp.rl.reward import raw_reward_factor


class GridEvaluator:
  def __init__(
    self, env_cfg, adapter, set_const_mode: str, grid_size: int, num_seeds: int, seed: int, device: str,
    seed_batch: int = 1, points: np.ndarray | None = None, success_command: str = "",
    cost_limits: tuple[float, ...] = (),
  ):
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper

    domain = adapter.domain
    # The evaluation xi set: the reference grid by default, or given points (e.g. Sobol).
    self.grid = reference_grid(grid_size * grid_size, domain.low, domain.high) if points is None else np.asarray(points, np.float32)
    if seed_batch < 1:
      raise ValueError(f"seed_batch must be >= 1, got {seed_batch}")
    seed_batch = min(seed_batch, num_seeds)  # a last, partial batch discards its spare worlds
    self.seed_batch = seed_batch
    self.worlds_grid = np.tile(self.grid, (seed_batch, 1))
    cfg = copy.deepcopy(env_cfg)
    cfg.scene.num_envs = len(self.worlds_grid)
    for group in cfg.observations.values():
      group.enable_corruption = False
    self.env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=device))
    u = self.env.unwrapped
    self.state = RsdrEnvState(u, adapter, set_const_mode)
    u.rsdr = self.state
    ids = torch.arange(len(self.worlds_grid), device=self.env.device)
    self.state.apply_now(u, torch.as_tensor(self.worlds_grid, device=self.env.device), ids)
    self.factor = raw_reward_factor(u)
    self.num_seeds = num_seeds
    self.seed = seed
    self.episode_length = int(self.env.max_episode_length)
    # Optional success indicator: the command term's "at_goal" metric reached at any step of
    # the episode (the last step is read after the time-out reset, so it is not counted).
    self.success_command = success_command
    self.last_success: np.ndarray | None = None
    self.cost_limits = tuple(cost_limits)
    self.cost_names: tuple[str, ...] = ()
    self.last_costs: np.ndarray | None = None

  @torch.inference_mode()
  def evaluate(self, policy) -> tuple[np.ndarray, dict[str, float]]:
    """Returns R [num_seeds, num_xi] and summary statistics (plus wall-clock)."""
    t0 = time.perf_counter()
    n, b = len(self.grid), self.seed_batch
    returns = np.zeros((self.num_seeds, n), dtype=np.float32)
    success = np.zeros((self.num_seeds, n), dtype=np.float32) if self.success_command else None
    term = self.env.unwrapped.command_manager.get_term(self.success_command) if self.success_command else None
    costs = None
    for c in range(-(-self.num_seeds // b)):
      k = min(b, self.num_seeds - c * b)
      torch.manual_seed(self.seed + c)
      obs, _ = self.env.reset()
      total = torch.zeros(n * b, device=self.env.device)
      reached = torch.zeros(n * b, dtype=torch.bool, device=self.env.device)
      cost_total = None
      for t in range(self.episode_length):
        obs, rew, _, extras = self.env.step(policy(obs))
        total += rew / self.factor
        if "cost" in extras:
          cost_total = extras["cost"].clone() if cost_total is None else cost_total + extras["cost"]
        if term is not None and t < self.episode_length - 1:
          reached |= term.metrics["at_goal"] > 0.5
      returns[c * b : c * b + k] = total.view(b, n)[:k].cpu().numpy()
      if success is not None:
        success[c * b : c * b + k] = reached.view(b, n)[:k].float().cpu().numpy()
      if cost_total is not None:
        if costs is None:
          self.cost_names = tuple(extras["cost_names"])
          costs = np.zeros((self.num_seeds, n, cost_total.shape[1]), dtype=np.float32)
        costs[c * b : c * b + k] = cost_total.view(b, n, -1)[:k].cpu().numpy()
    readback = self.state.adapter.read(self.env.unwrapped).cpu().numpy()
    if not np.allclose(readback, self.worlds_grid, rtol=1e-6, atol=1e-6):
      raise RuntimeError("xi changed during evaluation")
    _, stats = aggregate(returns)
    self.last_success = success
    if success is not None:
      per_xi = np.sort(success.mean(0))
      stats["success_mean"] = float(per_xi.mean())
      stats["success_cvar10"] = float(per_xi[: max(1, int(0.1 * len(per_xi)))].mean())
      stats["success_min"] = float(per_xi[0])
    self.last_costs = costs
    if costs is not None:
      stats.update(cost_stats(costs, self.cost_names, self.cost_limits))
    stats["eval_seconds"] = time.perf_counter() - t0
    return returns, stats

  def close(self) -> None:
    self.env.close()


def cost_stats(costs: np.ndarray, names: tuple[str, ...], limits: tuple[float, ...] = ()) -> dict[str, float]:
  """costs [seed, xi, K] -> per cost: mean / CVaR10 (highest 10% of xi) / max of the per-xi
  seed mean, violation rate (episodes with cost > 0) and, with limits, over-budget rate."""
  out = {}
  if len(limits) == 1:
    limits = limits * len(names)
  for k, name in enumerate(names):
    per_xi = np.sort(costs[:, :, k].mean(0))[::-1]
    m = max(1, int(0.1 * len(per_xi)))
    out[f"cost_{name}_mean"] = float(per_xi.mean())
    out[f"cost_{name}_cvar10"] = float(per_xi[:m].mean())
    out[f"cost_{name}_max"] = float(per_xi[0])
    viol = (costs[:, :, k] > 0).mean(0)  # per xi
    out[f"violation_{name}_mean"] = float(viol.mean())
    out[f"violation_{name}_cvar10"] = float(np.sort(viol)[::-1][:m].mean())
    if limits:
      over = (costs[:, :, k] > limits[k]).mean(0)
      out[f"over_budget_{name}_mean"] = float(over.mean())
      out[f"over_budget_{name}_cvar10"] = float(np.sort(over)[::-1][:m].mean())
  return out
