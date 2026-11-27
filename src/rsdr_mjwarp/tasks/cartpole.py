"""Cartpole task variants built from mjlab's own cfg functions (mjlab is not modified).

Rsdr-Cartpole-Swingup         mjlab's Swingup cfg unchanged + RSDR terms.
Rsdr-Cartpole-Swingup-Parity  cfg values aligned with the JAX reference
                              (custom_envs/dm_control_suite/cartpole.py + brax PPO config),
                              + RSDR terms. Every override is listed below.
"""

from __future__ import annotations

import math
from dataclasses import fields

from mjlab.tasks.cartpole.cartpole_env_cfg import cartpole_ppo_runner_cfg, cartpole_swingup_env_cfg

from rsdr_mjwarp.attach.adapters.cartpole import CartpoleDynamicsAdapter
from rsdr_mjwarp.attach.terms import attach_rsdr
from rsdr_mjwarp.rl.config import RsdrCfg, RsdrRunnerCfg

# Reference reset noise is N(0, 0.01^2) on slider, hinge and both velocities; mjlab's
# reset term samples uniformly, so use the uniform range with the same std.
_RESET_HALF_RANGE = 0.01 * math.sqrt(3.0)
# Reference policy state: x, cos, sin and the last 4 joint velocities.
_QVEL_HISTORY = 4


def _with_rsdr(base, rsdr: RsdrCfg) -> RsdrRunnerCfg:
  # RSL-RL's per-step NaN check syncs the host every step; RsdrVecEnv checks once per
  # iteration instead (training-speed settings only, no effect on the learning numbers).
  return RsdrRunnerCfg(**{f.name: getattr(base, f.name) for f in fields(base)}, rsdr=rsdr, check_for_nan=False)


def rsdr_cartpole_swingup_env_cfg(play: bool = False):
  cfg = attach_rsdr(cartpole_swingup_env_cfg(play=play), CartpoleDynamicsAdapter())
  cfg.scene.num_envs = 1 if play else 4096
  return cfg


def rsdr_cartpole_swingup_runner_cfg() -> RsdrRunnerCfg:
  """mjlab's own PPO settings; xi per episode, physically consistent set_const."""
  cfg = cartpole_ppo_runner_cfg()
  cfg.experiment_name = "rsdr_cartpole_swingup"
  cfg.logger = "tensorboard"
  rsdr = RsdrCfg(
    schedule="per_episode",
    set_const_mode="consistent",
    init_at_random_ep_len=True,
    eval_interval=50,
    eval_seed_batch=10,
  )
  return _with_rsdr(cfg, rsdr)


def rsdr_cartpole_parity_env_cfg(play: bool = False):
  cfg = cartpole_swingup_env_cfg(play=play)
  # Timing: ctrl_dt = sim_dt = 0.01 s, 1000-step episodes.
  cfg.decimation = 1
  if not play:
    cfg.episode_length_s = 10.0
  # Solver options of the reference XML (Euler, 1 / 4 iterations, eulerdamp off).
  mj = cfg.sim.mujoco
  mj.integrator = "euler"
  mj.iterations = 1
  mj.ls_iterations = 4
  mj.disableflags = ("contact", "eulerdamp")
  # Raw dm_control reward per step; PPO-side scaling is done by the RSDR wrapper.
  cfg.scale_rewards_by_dt = False
  for group in ("actor", "critic"):
    for term in ("cart_vel", "pole_vel"):
      cfg.observations[group].terms[term].history_length = _QVEL_HISTORY
  for name in ("reset_slider", "reset_hinge"):
    cfg.events[name].params["position_range"] = (-_RESET_HALF_RANGE, _RESET_HALF_RANGE)
    cfg.events[name].params["velocity_range"] = (-_RESET_HALF_RANGE, _RESET_HALF_RANGE)
  cfg.scene.num_envs = 1 if play else 1024
  return attach_rsdr(cfg, CartpoleDynamicsAdapter(), quiet_solver_iterations=True)


# Policy distribution ablations (Phase 1 follow-up: UDR min below the JAX range). Both are
# RSL-RL 5.5.2 classes, selected by config only. "hetstd" has a state-dependent std like
# brax's NormalTanh head; "beta" is bounded to [-1, 1] like tanh, without action clipping.
POLICY_DISTRIBUTIONS = {
  "gaussian": {"class_name": "GaussianDistribution", "init_std": 0.694, "std_type": "scalar"},
  "hetstd": {
    "class_name": "HeteroscedasticGaussianDistribution",
    "init_std": 0.694,
    "std_range": (0.001, 10.0),
    "std_type": "scalar",
  },
  "beta": {"class_name": "BetaDistribution", "action_range": (-1.0, 1.0)},
  # Brax NormalTanhDistribution (the JAX reference's policy), see rsdr_mjwarp.rl.distributions.
  "tanh": {"class_name": "rsdr_mjwarp.rl.distributions:TanhGaussianDistribution"},
}


def rsdr_cartpole_parity_runner_cfg(distribution: str = "gaussian") -> RsdrRunnerCfg:
  """brax PPO settings of the reference (dm_control_training_config.py) in RSL-RL terms."""
  cfg = cartpole_ppo_runner_cfg()
  cfg.experiment_name = "rsdr_cartpole_parity" + ("" if distribution == "gaussian" else f"_{distribution}")
  cfg.logger = "tensorboard"
  cfg.num_steps_per_env = 960  # 32 unrolls x 30 steps per env per iteration
  cfg.max_iterations = 414  # 406,978,560 env steps with 1024 envs
  cfg.save_interval = 46  # the reference evaluates once per 46-iteration epoch
  cfg.actor.hidden_dims = (32, 32, 32, 32)
  cfg.actor.activation = "swish"
  cfg.actor.obs_normalization = True
  # brax NormalTanh std = softplus(.) + 0.001 starts at ~0.694.
  cfg.actor.distribution_cfg = dict(POLICY_DISTRIBUTIONS[distribution])
  cfg.critic.hidden_dims = (256, 256, 256, 256, 256)
  cfg.critic.activation = "swish"
  cfg.critic.obs_normalization = True
  alg = cfg.algorithm
  alg.learning_rate = 1e-3
  alg.schedule = "fixed"
  alg.num_learning_epochs = 16
  alg.num_mini_batches = 32
  alg.gamma = 0.995
  alg.lam = 0.95
  alg.clip_param = 0.3
  alg.entropy_coef = 0.01
  alg.value_loss_coef = 0.25  # brax: 0.5 * 0.5 * mean(v_error^2)
  alg.use_clipped_value_loss = False
  alg.max_grad_norm = 1e6  # brax max_grad_norm=None
  alg.normalize_advantage_per_mini_batch = True
  rsdr = RsdrCfg(
    schedule="per_iteration",
    set_const_mode="jax_compat",
    ppo_reward_scale=10.0,  # brax reward_scaling
    init_at_random_ep_len=False,
    eval_interval=46,
    eval_seed_batch=10,
  )
  return _with_rsdr(cfg, rsdr)
