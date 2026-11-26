"""Reward normalization between mjlab, PPO and the RSDR sampler score.

mjlab returns ``r_env = sum_i w_i * r_i * (step_dt if cfg.scale_rewards_by_dt else 1)``
(reward_manager.py). RSDR's sampler score must be on the reference scale: the
per-step raw reward ``sum_i w_i * r_i`` (in [0, 1] for the dm_control Cartpole),
clipped at zero and averaged over a window (train.py:1027-1031). Feeding r_env
directly would silently rescale beta by step_dt.
"""

from __future__ import annotations

import torch


def raw_reward_factor(env) -> float:
  """Multiplier mjlab applied on top of the weighted reward sum."""
  return float(env.step_dt) if env.cfg.scale_rewards_by_dt else 1.0


class WindowScore:
  """Per-env mean of ``max(raw_reward, 0) * scale`` since the last reset (RSDR's J~)."""

  def __init__(self, num_envs: int, device: torch.device | str, scale: float = 1.0):
    self.scale = scale
    self.total = torch.zeros(num_envs, device=device)
    self.count = torch.zeros(num_envs, device=device)

  def add(self, raw_reward: torch.Tensor) -> None:
    self.total += torch.clamp(raw_reward, min=0.0) * self.scale
    self.count += 1

  def value(self) -> torch.Tensor:
    return self.total / self.count.clamp(min=1)

  def reset(self, env_ids: torch.Tensor | None = None) -> None:
    if env_ids is None:
      self.total.zero_()
      self.count.zero_()
    else:
      self.total[env_ids] = 0.0
      self.count[env_ids] = 0.0
