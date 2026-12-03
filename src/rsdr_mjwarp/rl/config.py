"""RSDR settings, carried inside the RSL-RL runner cfg so mjlab's CLI can override them
(e.g. ``--agent.rsdr.beta -10``)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from mjlab.rl import RslRlOnPolicyRunnerCfg


@dataclass
class RsdrCfg:
  adapter: str = "cartpole"
  # gmmvi_cost / gmmvi_kl: dual-beta GMMVI (see cost_beta_init below).
  sampler: Literal["gmmvi", "gmmvi_cost", "gmmvi_kl", "uniform", "nominal"] = "gmmvi"
  beta: float = -10.0
  # per_iteration: new xi for every env after each PPO update, applied immediately
  #   (reference semantics). per_episode: xi queued per env, applied at its next reset.
  schedule: Literal["per_iteration", "per_episode"] = "per_iteration"
  set_const_mode: Literal["jax_compat", "consistent"] = "jax_compat"
  ppo_reward_scale: float = 1.0  # brax reward_scaling (10 in the reference)
  sampler_reward_scale: float = 1.0  # reward_scale_for_sampler
  # per_episode: sampler update once this many episodes drawn from the current
  # sampler state have finished.
  per_episode_batch: int = 1024
  # per_episode: also use episodes whose xi came from up to this many sampler states ago
  # (importance-weighted with the GMM state they were drawn from). With synchronized
  # resets every episode starts with xi queued before the last update, so 0 would waste
  # every other batch of episodes.
  per_episode_max_lag: int = 0
  init_at_random_ep_len: bool = False  # the reference keeps all envs in lockstep
  sampler_seed: int = 0
  gmmvi_prior_scale: float = 0.1
  gmmvi_num_components: int = 20
  gmmvi_device: str = "cpu"
  gmmvi_dtype: str = "float32"
  eval_interval: int = 46  # iterations between grid evaluations (0 disables)
  eval_grid_size: int = 64
  # Evaluation xi set: "grid" = cell-centred eval_grid_size^2 grid (2-D domains, the
  # reference); "sobol" = eval_num_points scrambled Sobol points (any dimension, fixed seed).
  eval_points: Literal["grid", "sobol"] = "grid"
  eval_num_points: int = 1024
  # Command term whose "at_goal" metric defines episode success in evaluation ("" = none).
  eval_success_command: str = ""
  eval_num_seeds: int = 10
  # Evaluation seeds run side by side (grid * eval_seed_batch worlds); 1 = one at a time.
  eval_seed_batch: int = 1
  eval_seed: int = 0
  eval_at_start: bool = True
  # Phase 3 (safe). Sampler score J per episode (work order 7.3):
  #   reward      J_r = mean max(raw reward, 0) * sampler_reward_scale (constraints ignored)
  #   lagrangian  J_r - sum_k lambda_k * mean cost_k * sampler_reward_scale / (dt * ppo_reward_scale)
  #               (the PPO-Lagrangian objective per step, in J_r units; lambda from the algorithm)
  #   cost        1 - clip(sampler_cost_scale * sum_k mean cost_k, 0, 1) (safety under the worst xi)
  #   cost_raw    sum_k episode cost_k (raw PPO-Lag units; for sampler="gmmvi_cost")
  #   cost_rate   sum_k raw episode cost_k / that trajectory's length in steps (for
  #               sampler="gmmvi_cost"; early-terminated episodes are not counted as safer;
  #               the dual budget becomes sum(eval_cost_limits) / max episode length)
  sampler_score: Literal["reward", "lagrangian", "cost", "cost_raw", "cost_rate"] = "reward"
  sampler_cost_scale: float = 1.0
  eval_cost_limits: tuple[float, ...] = ()  # budgets for the over-budget rate in evaluation
  # Dual-beta GMMVI (samplers.base.DualBetaGMMVI, port of gym-f1's RewardCostGMMVISampler;
  # defaults = their configs/base.yaml). sampler="gmmvi_cost": beta = 1/lambda, log target
  # beta * cost_score_scale * C (C = episode cost, sampler_score="cost_raw"), lambda from the
  # EMA of the batch's episode cost vs cost_beta_budget (None: sum of eval_cost_limits, the
  # PPO-Lag budgets). sampler="gmmvi_kl": beta = -1/lambda on the reward score, lambda from
  # the EMA of KL(q || Uniform) vs reward_kl_radius.
  cost_beta_init: float = 1.0
  cost_score_scale: float = 20.0
  cost_beta_budget: float | None = None
  cost_dual_lr: float = 0.05
  cost_dual_update: Literal["linear", "log"] = "log"
  cost_dual_ema_decay: float = 0.5
  cost_violation_clip: float = 0.05
  reward_kl_radius: float = 0.1
  reward_dual_lr: float = 1e-3
  reward_dual_ema_decay: float = 0.9
  reward_violation_clip: float = 0.025
  # cost_normalize (not in gym-f1): score and dual on C / budget, so cost_violation_clip is
  # a relative band and the EMA sets beta proportionally instead of a constant +-clip step;
  # beta in the RSDR sign (cost_beta_init < 0, log target beta * scale * (-C / budget)).
  # Suggested with it: cost_violation_clip 0.5, cost_dual_lr 0.1.
  cost_normalize: bool = False
  # cost_score_clip (not in gym-f1): cap the episode cost score in the sampler's log target at
  # cost_score_clip * budget (1.0: all over-budget episodes weigh the same; bounds the target
  # density ratio by exp(|beta| * cost_score_scale * clip)). The dual uses the unclipped cost.
  cost_score_clip: float | None = None
  dual_lambda_min: float = 1e-3
  dual_lambda_max: float = 1e3
  # Delayed start (not in the reference): uniform DR until both hold, then `sampler`
  # (episodes drawn uniformly never enter its updates; GMM and dual start from their
  # initial values). sampler_start_success: success rate of the training episodes
  # (mjlab's Metrics/<eval_success_command>/episode_success, stochastic policy, over at
  # least num_envs finished episodes) reaching it. Defaults: no delay.
  sampler_start_iteration: int = 0
  sampler_start_success: float | None = None


@dataclass
class RsdrRunnerCfg(RslRlOnPolicyRunnerCfg):
  rsdr: RsdrCfg = field(default_factory=RsdrCfg)
  # Read by RSL-RL's OnPolicyRunner (cfg.get("check_for_nan", True)); mjlab's cfg has no
  # field for it. The per-step check costs ~6% of collection on the parity task;
  # RsdrVecEnv checks rewards/observations once per iteration instead.
  check_for_nan: bool = True
