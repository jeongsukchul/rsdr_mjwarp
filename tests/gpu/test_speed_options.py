"""Training-speed options: batched grid evaluation, per-iteration NaN check, RSDR log tags."""

from dataclasses import asdict

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.gpu
DEVICE = "cuda:0"


def _parity_cfg(num_envs=64, reset_noise=True):
  import mjlab.tasks  # noqa: F401
  from mjlab.tasks.registry import load_env_cfg

  cfg = load_env_cfg("Rsdr-Cartpole-Swingup-Parity")
  cfg.scene.num_envs = num_envs
  if not reset_noise:
    for name in ("reset_slider", "reset_hinge"):
      cfg.events[name].params["position_range"] = (0.0, 0.0)
      cfg.events[name].params["velocity_range"] = (0.0, 0.0)
  return cfg


def _policy(obs):
  # Deterministic energy pumping on the actor observation (x, cos, sin, qvel history):
  # a constant push gets the pole moving from rest, then push along the hinge velocity.
  a = obs["actor"]
  return torch.tanh(0.5 - 0.3 * a[:, :1] + 2.0 * a[:, 10:11])  # 7:11 = pole_vel history


def test_batched_evaluation_matches_sequential_layout():
  """Without reset noise every seed is the same episode, so batching must not change R[seed, xi]."""
  from rsdr_mjwarp.attach.adapters.cartpole import CartpoleDynamicsAdapter
  from rsdr_mjwarp.evaluation.evaluator import GridEvaluator

  cfg = _parity_cfg(reset_noise=False)
  cfg.episode_length_s = 3.0  # 300 steps
  results = {}
  for batch in (1, 2, 3):  # 3 does not divide 4 seeds: last batch is partial
    ev = GridEvaluator(cfg, CartpoleDynamicsAdapter(), "jax_compat", 8, 4, 0, DEVICE, seed_batch=batch)
    try:
      assert ev.env.num_envs == 64 * batch
      results[batch], stats = ev.evaluate(_policy)
    finally:
      ev.close()
    assert results[batch].shape == (4, 64)
  for batch in (2, 3):
    np.testing.assert_allclose(results[batch], results[1], rtol=1e-5, atol=1e-4)
  # Returns differ across xi (the layout k % num_xi really maps worlds to grid points).
  assert np.ptp(results[1][0]) > 1.0


def test_batched_evaluation_with_noise_is_statistically_equivalent():
  from rsdr_mjwarp.attach.adapters.cartpole import CartpoleDynamicsAdapter
  from rsdr_mjwarp.evaluation.evaluator import GridEvaluator

  cfg = _parity_cfg()
  cfg.episode_length_s = 1.0
  out = {}
  for batch in (1, 4):
    ev = GridEvaluator(cfg, CartpoleDynamicsAdapter(), "jax_compat", 8, 4, 0, DEVICE, seed_batch=batch)
    try:
      out[batch], _ = ev.evaluate(_policy)
    finally:
      ev.close()
  # Different reset-noise draws, same distribution: seed-mean per xi agrees closely.
  np.testing.assert_allclose(out[4].mean(0), out[1].mean(0), rtol=0.05, atol=1.0)
  assert not np.array_equal(out[4], out[1])


def _runner(tmp_path, num_envs=64):
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import RslRlVecEnvWrapper
  from mjlab.tasks.registry import load_rl_cfg

  from rsdr_mjwarp.rl.runner import RsdrRunner

  rl = load_rl_cfg("Rsdr-Cartpole-Swingup-Parity")
  rl.num_steps_per_env = 20
  rl.algorithm.num_learning_epochs = 1
  rl.algorithm.num_mini_batches = 2
  rl.save_interval = 100
  rl.rsdr.eval_interval = 2
  rl.rsdr.eval_grid_size = 4
  rl.rsdr.eval_num_seeds = 2
  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=_parity_cfg(num_envs), device=DEVICE))
  return RsdrRunner(env, asdict(rl), str(tmp_path), DEVICE)


def test_task_speed_defaults():
  import mjlab.tasks  # noqa: F401
  from mjlab.tasks.registry import load_rl_cfg

  for task in ("Rsdr-Cartpole-Swingup-Parity", "Rsdr-Cartpole-Swingup"):
    rl = load_rl_cfg(task)
    assert rl.check_for_nan is False and rl.rsdr.eval_seed_batch == 10
    assert asdict(rl)["check_for_nan"] is False  # the key RSL-RL reads from its cfg dict


def test_rsdr_scalars_logged_as_own_tags_not_losses(tmp_path):
  from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

  runner = _runner(tmp_path)
  try:
    runner.learn(num_learning_iterations=2)
    runner.logger.writer.flush()
  finally:
    runner.env.close()
    if runner._evaluator is not None:
      runner._evaluator.close()
  acc = EventAccumulator(str(tmp_path))
  acc.Reload()
  tags = set(acc.Tags()["scalars"])
  for tag in ("gmm/kl_to_uniform", "rsdr/score_mean", "eval/cvar10"):
    assert tag in tags
  assert not any(t.startswith(("Loss/gmm", "Loss/rsdr", "Loss/eval")) for t in tags)
  assert any(t.startswith("Loss/") for t in tags)  # PPO losses still logged
  # One value per iteration at the right step (eval at iteration 2 only, logged at it=1).
  assert [e.step for e in acc.Scalars("gmm/kl_to_uniform")] == [0, 1]
  assert [e.step for e in acc.Scalars("eval/cvar10")] == [1]


def test_nonfinite_detected_once_per_iteration(tmp_path):
  runner = _runner(tmp_path)
  try:
    env = runner.rsdr_env
    actions = torch.zeros(env.num_envs, env.num_actions, device=DEVICE)
    env.step(actions)
    assert not bool(env._nonfinite)
    inner_step = env.env.step

    def nan_reward_step(a):
      obs, rew, dones, extras = inner_step(a)
      rew = rew.clone()
      rew[3] = float("nan")
      return obs, rew, dones, extras

    env.env.step = nan_reward_step
    env.step(actions)
    env.env.step = inner_step
    env.step(actions)  # the flag stays set until the iteration check
    assert bool(env._nonfinite)
    with pytest.raises(ValueError, match="non-finite"):
      env.end_iteration()
  finally:
    runner.env.close()
