"""Grid evaluation over the xi domain with a dedicated env (reused across evaluations).

Each grid point gets its own world; xi is written once and never resampled (nothing is
pending, so auto-resets keep it). For every evaluation seed the env is reset with a
seeded RNG and the deterministic policy runs one full episode; the undiscounted sum of
raw rewards is stored as R[seed, xi].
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
  def __init__(self, env_cfg, adapter, set_const_mode: str, grid_size: int, num_seeds: int, seed: int, device: str):
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper

    domain = adapter.domain
    self.grid = reference_grid(grid_size * grid_size, domain.low, domain.high)
    cfg = copy.deepcopy(env_cfg)
    cfg.scene.num_envs = len(self.grid)
    for group in cfg.observations.values():
      group.enable_corruption = False
    self.env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=device))
    u = self.env.unwrapped
    self.state = RsdrEnvState(u, adapter, set_const_mode)
    u.rsdr = self.state
    ids = torch.arange(len(self.grid), device=self.env.device)
    self.state.apply_now(u, torch.as_tensor(self.grid, device=self.env.device), ids)
    self.factor = raw_reward_factor(u)
    self.num_seeds = num_seeds
    self.seed = seed
    self.episode_length = int(self.env.max_episode_length)

  @torch.inference_mode()
  def evaluate(self, policy) -> tuple[np.ndarray, dict[str, float]]:
    """Returns R [num_seeds, num_xi] and summary statistics (plus wall-clock)."""
    t0 = time.perf_counter()
    n = len(self.grid)
    returns = np.zeros((self.num_seeds, n), dtype=np.float32)
    for s in range(self.num_seeds):
      torch.manual_seed(self.seed + s)
      obs, _ = self.env.reset()
      total = torch.zeros(n, device=self.env.device)
      for _ in range(self.episode_length):
        obs, rew, _, _ = self.env.step(policy(obs))
        total += rew / self.factor
      returns[s] = total.cpu().numpy()
    readback = self.state.adapter.read(self.env.unwrapped).cpu().numpy()
    if not np.allclose(readback, self.grid, rtol=1e-6, atol=1e-6):
      raise RuntimeError("xi changed during evaluation")
    _, stats = aggregate(returns)
    stats["eval_seconds"] = time.perf_counter() - t0
    return returns, stats

  def close(self) -> None:
    self.env.close()
