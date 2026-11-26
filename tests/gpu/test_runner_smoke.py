"""End-to-end smoke of RsdrRunner on the parity task with a tiny budget."""

import json
from dataclasses import asdict

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.gpu
DEVICE = "cuda:0"


def _runner(tmp_path, sampler="gmmvi", schedule="per_iteration", num_envs=64):
  import mjlab.tasks  # noqa: F401
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import RslRlVecEnvWrapper
  from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

  from rsdr_mjwarp.rl.runner import RsdrRunner

  env_cfg = load_env_cfg("Rsdr-Cartpole-Swingup-Parity")
  env_cfg.scene.num_envs = num_envs
  rl = load_rl_cfg("Rsdr-Cartpole-Swingup-Parity")
  rl.num_steps_per_env = 50
  rl.algorithm.num_learning_epochs = 1
  rl.algorithm.num_mini_batches = 2
  rl.save_interval = 1
  rl.rsdr.sampler = sampler
  rl.rsdr.schedule = schedule
  rl.rsdr.per_episode_batch = num_envs
  rl.rsdr.eval_interval = 2
  rl.rsdr.eval_grid_size = 4
  rl.rsdr.eval_num_seeds = 2
  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=env_cfg, device=DEVICE))
  return RsdrRunner(env, asdict(rl), str(tmp_path), DEVICE)


def test_per_iteration_runner(tmp_path):
  runner = _runner(tmp_path)
  try:
    sampler = runner.rsdr_env.sampler
    xi_before = runner.rsdr_env.state.active_xi.clone()
    # The env holds the sampler's xi from the start (no nominal xi in the first rollout).
    assert not torch.allclose(xi_before, torch.tensor([1.0, -9.81], device=DEVICE).expand_as(xi_before))
    runner.learn(num_learning_iterations=4)
    assert runner.rsdr_env.iteration == 4
    assert sampler.gmmvi.num_updates == 4
    assert not torch.allclose(runner.rsdr_env.state.active_xi, xi_before)
    torch.testing.assert_close(runner.rsdr_env.state.active_xi, runner.rsdr_env.state.adapter.read(runner.env.unwrapped))
    # Grid evaluations at iterations 0, 2, 4 with [seed, xi] returns.
    tags = [json.loads(line)["tag"] for line in (tmp_path / "eval" / "summary.jsonl").read_text().splitlines()]
    assert tags == ["0", "2", "4"]
    ev = np.load(tmp_path / "eval" / "eval_4.npz")
    assert ev["returns"].shape == (2, 16) and ev["grid"].shape == (16, 2)
    assert np.all(ev["returns"] >= 0) and np.all(ev["returns"] <= 1000)
    assert "sampler_log_density" in ev
    # Checkpoint carries the sampler; loading it restores the GMM.
    ckpt = sorted(tmp_path.glob("model_*.pt"))[-1]
    saved = torch.load(ckpt, weights_only=False)["infos"]["rsdr"]
    assert saved["sampler"]["gmmvi"]["num_updates"] == 4
    means = sampler.gmmvi.state.means.clone()
    sampler.gmmvi.state.means.zero_()
    runner.load(str(ckpt))
    torch.testing.assert_close(sampler.gmmvi.state.means, means)
  finally:
    runner.env.close()
    if runner._evaluator is not None:
      runner._evaluator.close()


@pytest.mark.parametrize("sampler", ["uniform", "nominal"])
def test_baseline_samplers(tmp_path, sampler):
  runner = _runner(tmp_path, sampler=sampler)
  try:
    runner.rsdr_cfg.eval_interval = 0
    runner.learn(num_learning_iterations=2)
    xi = runner.rsdr_env.state.active_xi
    if sampler == "nominal":
      torch.testing.assert_close(xi, torch.tensor([1.0, -9.81], device=DEVICE).expand_as(xi))
    else:
      assert torch.all(xi[:, 0] >= 0.01) and torch.all(xi[:, 0] <= 30.0)
      assert torch.all(xi[:, 1] >= -12.0) and torch.all(xi[:, 1] <= 0.0)
  finally:
    runner.env.close()


def test_per_episode_runner_updates_from_finished_episodes(tmp_path):
  runner = _runner(tmp_path, schedule="per_episode", num_envs=32)
  try:
    runner.rsdr_cfg.eval_interval = 0
    env = runner.rsdr_env
    env.episode_length_buf[:] = env.max_episode_length - 10  # episodes end in the first rollout
    runner.learn(num_learning_iterations=2)
    assert runner.rsdr_env.sampler.gmmvi.num_updates == 1
    assert env.generation == 1
    assert bool(env.state.pending.all())  # every env has its next xi queued
  finally:
    runner.env.close()
