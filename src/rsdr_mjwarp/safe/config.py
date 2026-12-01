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
  # gym-f1 PPO-Lag (configs/base.yaml): standard + floor 1e-3, no (1 + lambda) division,
  # EMA 0.5 of the finished-episode cost, lr 0.1, init 2, >= 384 finished episodes per
  # step, cost gamma 0.9999 without time-out bootstrap. See safe/ppo.py.
  cost_adv_std_floor: float = 0.0
  lagrangian_objective_normalization: bool = True  # divide by 1 + sum lambda
  lagrangian_cost_ema_decay: float = 0.0
  lagrangian_min_episodes: int = 1
  lagrangian_violation_clip: float | None = None  # |J_c - d| per lambda step (cost units)
  cost_bootstrap_time_outs: bool = True
  # xi-wise multiplier lambda_k(xi) (one constraint per xi), regressed with lr lagrangian_lr.
  lagrangian_xi: bool = False
  lagrangian_xi_hidden: tuple[int, ...] = (64, 64)
  lagrangian_xi_net_lr: float = 1e-3
  lagrangian_xi_fit_steps: int = 200
  # Constraint under the uniform xi distribution with RSDR (importance weights U/q, see
  # safe/ppo.py), truncated at cost_iw_clip.
  cost_importance_weighting: bool = False
  cost_iw_clip: float | None = 10.0
  # CaT
  cat_p_max: tuple[float, ...] = ()  # max termination probability per cost (default 0.25)
  cat_cost_max: tuple[float, ...] = ()  # cost at which p_max is reached (default 1)


def safe_algorithm_cfg(base: RslRlPpoAlgorithmCfg, algorithm: str, **overrides) -> SafePpoAlgorithmCfg:
  return SafePpoAlgorithmCfg(**{**asdict(base), "class_name": SAFE_ALGORITHMS[algorithm], **overrides})
