"""Algorithm cfg for the constrained PPO variants (mjlab CLI can override every field,
e.g. ``--agent.algorithm.cost-limits 5 5``)."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from mjlab.rl import RslRlPpoAlgorithmCfg

SAFE_ALGORITHMS = {
  "ppo": "rsdr_mjwarp.safe.ppo:CostPPO",  # unconstrained, costs logged
  "cat": "rsdr_mjwarp.safe.ppo:CaTPPO",
  "lagrangian": "rsdr_mjwarp.safe.ppo:PPOLagrangian",
}


@dataclass
class SafePpoAlgorithmCfg(RslRlPpoAlgorithmCfg):
  class_name: str = SAFE_ALGORITHMS["lagrangian"]
  # PPO-Lagrangian
  cost_limits: tuple[float, ...] = ()  # budget per cost (episode sum), or one for all
  cost_gamma: float | None = None  # default: gamma
  cost_lam: float | None = None  # default: lam
  lagrangian_lr: float = 0.01
  lagrangian_init: float = 0.0
  lagrangian_max: float = 100.0
  cost_critic_lr: float = 1e-3
  cost_adv_normalization: str = "center"  # center | standard | none
  # CaT
  cat_p_max: tuple[float, ...] = ()  # max termination probability per cost (default 0.25)
  cat_cost_max: tuple[float, ...] = ()  # cost at which p_max is reached (default 1)


def safe_algorithm_cfg(base: RslRlPpoAlgorithmCfg, algorithm: str, **overrides) -> SafePpoAlgorithmCfg:
  return SafePpoAlgorithmCfg(**{**asdict(base), "class_name": SAFE_ALGORITHMS[algorithm], **overrides})
