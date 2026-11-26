"""Reward scale on the mjlab Cartpole vs. the JAX reference's sampler score.

Checks, on the unmodified mjlab task and on a parity-style cfg:
  * env reward = raw dm_control reward x (step_dt if scale_rewards_by_dt else 1),
  * the raw reward equals the reference formula (custom_envs/dm_control_suite/cartpole.py),
  * the RSDR score recovered from env rewards is the reference J~ (per-step mean in [0, 1]),
  * mjlab's Episode_Reward/* log equals the per-step mean raw reward over a full episode.
"""

import math

import pytest
import torch

pytestmark = pytest.mark.gpu

DEVICE = "cuda:0"


def reference_reward(x, theta, theta_dot, action):
  """dm_control smooth swing-up reward as in the JAX reference (action enters unclipped)."""
  upright = (torch.cos(theta) + 1) / 2
  centered = (1 + 0.1 ** ((x / 2) ** 2)) / 2
  small_control = (4 + torch.clamp(1 - action**2, min=0.0)) / 5
  small_velocity = (1 + 0.1 ** ((theta_dot / 5) ** 2)) / 2
  return upright * centered * small_control * small_velocity


def _make_env(parity: bool, num_envs: int = 4):
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.tasks.cartpole.cartpole_env_cfg import cartpole_swingup_env_cfg

  cfg = cartpole_swingup_env_cfg()
  cfg.scene.num_envs = num_envs
  if parity:
    cfg.decimation = 1
    cfg.episode_length_s = 10.0
    cfg.scale_rewards_by_dt = False
  return ManagerBasedRlEnv(cfg=cfg, device=DEVICE)


@pytest.fixture(scope="module", params=[False, True], ids=["native", "parity"])
def env(request):
  e = _make_env(parity=request.param)
  yield e
  e.close()


def test_env_reward_is_raw_reward_times_dt_factor(env):
  from rsdr_mjwarp.rl.reward import WindowScore, raw_reward_factor

  env.reset()
  asset = env.scene["cartpole"]
  # upright & centred, hanging, generic, |action| > 1
  qpos = torch.tensor([[0.0, 0.0], [0.0, math.pi], [0.5, 0.3], [0.2, 0.1]], device=DEVICE)
  qvel = torch.tensor([[0.0, 0.0], [0.0, 0.0], [0.2, 1.0], [0.0, 0.0]], device=DEVICE)
  action = torch.tensor([[0.0], [0.0], [0.5], [1.5]], device=DEVICE)
  asset.write_joint_state_to_sim(qpos, qvel)
  _, reward, *_ = env.step(action)

  post_q = asset.data.joint_pos
  post_v = asset.data.joint_vel
  expected_raw = reference_reward(post_q[:, 0], post_q[:, 1], post_v[:, 1], action[:, 0])
  factor = raw_reward_factor(env)
  assert factor == (env.step_dt if env.cfg.scale_rewards_by_dt else 1.0)
  torch.testing.assert_close(reward, expected_raw * factor, rtol=1e-5, atol=1e-6)

  score = WindowScore(env.num_envs, DEVICE)
  score.add(reward / factor)
  j = score.value()
  assert torch.all((j >= 0) & (j <= 1))
  assert abs(float(j[1])) < 1e-3  # hanging pole: upright term ~ 0
  assert float(j[0]) > 0.99  # upright, centred, zero action
  # mjlab penalizes the unclipped policy action, like the reference: small_control = 4/5 at |a| >= 1.
  assert float(reward[3] / factor) <= 0.8 + 1e-5


def test_episode_log_equals_mean_raw_reward():
  from rsdr_mjwarp.rl.reward import raw_reward_factor

  env = _make_env(parity=False, num_envs=4)
  try:
    env.reset()
    factor = raw_reward_factor(env)
    total = torch.zeros(env.num_envs, device=DEVICE)
    steps = 0
    zero = torch.zeros(env.num_envs, 1, device=DEVICE)
    while True:
      _, reward, terminated, truncated, extras = env.step(zero)
      total += reward / factor
      steps += 1
      if bool((terminated | truncated).any()):
        break
    assert steps == env.max_episode_length
    logged = extras["log"]["Episode_Reward/smooth_reward"]
    torch.testing.assert_close(torch.as_tensor(logged, device=DEVICE), (total / steps).mean(), rtol=1e-4, atol=1e-5)
  finally:
    env.close()
