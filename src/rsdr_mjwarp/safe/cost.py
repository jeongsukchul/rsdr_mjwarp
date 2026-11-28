"""Per-step costs for constrained RL, attached to an mjlab env from outside (work order 7.1).

``CostManager`` is mjlab's ``RewardManager`` with dt scaling off: cost terms are ordinary
``RewardTermCfg`` (function or class with ``reset``), their weight is a plain multiplier
(normally 1), and the raw per-term values are kept. Costs are *not* multiplied by dt, so
a budget is in "violating steps per episode" for indicator costs.

``attach_costs(cfg, terms)`` adds one class-based event term in mjlab's ``"step"`` mode.
mjlab runs step events after terminations and rewards and before the auto-reset, so the
costs are computed on the same (pre-reset) state as the rewards. The term writes

  env.extras["cost"]        [num_envs, K]  per-term costs of this step
  env.extras["cost_names"]  tuple of the K term names

and logs ``Episode_Cost/<name>`` (mean episode sum over the reset envs) into
``extras["log"]``, which RSL-RL's logger already reads. mjlab and RSL-RL are unchanged.
"""

from __future__ import annotations

import torch
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.reward_manager import RewardManager, RewardTermCfg

COST_EVENT = "rsdr_costs"


class CostManager(RewardManager):
  """RewardManager over cost terms, without dt scaling."""

  def __init__(self, cfg: dict[str, RewardTermCfg], env):
    super().__init__(cfg, env, scale_by_dt=False)

  def __str__(self) -> str:
    return super().__str__().replace("RewardManager", "CostManager").replace("Reward Terms", "Cost Terms")

  @property
  def term_costs(self) -> torch.Tensor:
    """[num_envs, K] weighted per-term costs of the last step."""
    return self.term_rewards


class CostEventTerm:
  """Step-mode event: computes the costs each step and exposes them in ``env.extras``."""

  def __init__(self, cfg: EventTermCfg, env):
    terms: dict[str, RewardTermCfg] = cfg.params["terms"]
    self.manager = CostManager(terms, env)
    self.names = tuple(self.manager.active_terms)
    self.episode_sum = torch.zeros(env.num_envs, len(self.names), device=env.device)
    self._env = env
    env.cost_manager = self.manager
    print(self.manager)

  def __call__(self, env, env_ids, terms) -> None:
    self.manager.compute(dt=1.0)
    cost = self.manager.term_costs.clone()
    self.episode_sum += cost
    env.extras["cost"] = cost
    env.extras["cost_names"] = self.names

  def reset(self, env_ids=None) -> None:
    ids = slice(None) if env_ids is None else env_ids
    log = self._env.extras.setdefault("log", {})
    sums = self.episode_sum[ids]
    if sums.numel() > 0:
      for k, name in enumerate(self.names):
        log[f"Episode_Cost/{name}"] = sums[:, k].mean()
    self.episode_sum[ids] = 0.0
    self.manager.reset(env_ids)


def attach_costs(cfg, terms: dict[str, RewardTermCfg]):
  """Adds the cost event term to ``cfg`` in place and returns it."""
  cfg.events[COST_EVENT] = EventTermCfg(func=CostEventTerm, mode="step", params={"terms": terms})
  return cfg


def cost_names(env) -> tuple[str, ...]:
  return env.unwrapped.event_manager.get_term_cfg(COST_EVENT).func.names
