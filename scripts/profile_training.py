"""Where one RSL-RL training iteration spends its time on the parity task (RsdrRunner).

Reproduces OnPolicyRunner.learn's rollout loop step by step and times each part.
Two passes: unsynchronized (the real wall-clock, as in training) and synchronized after
every component (attribution; adds sync cost). Learning is timed as a whole, per
minibatch, and for the RSDR sampler update. Physics-only stepping and a torch.profiler
kernel count per env step are reported for comparison.

  CUDA_VISIBLE_DEVICES=0 env -u PYTHONPATH .venv/bin/python scripts/profile_training.py \
      --out docs/reports/profile_training.json
"""

import argparse
import json
import time
from dataclasses import asdict

import torch

DEVICE = "cuda:0"


def build(num_envs: int, sampler: str, steps: int):
  import mjlab.tasks  # noqa: F401
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import RslRlVecEnvWrapper
  from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

  from rsdr_mjwarp.rl.runner import RsdrRunner

  env_cfg = load_env_cfg("Rsdr-Cartpole-Swingup-Parity")
  env_cfg.scene.num_envs = num_envs
  rl = load_rl_cfg("Rsdr-Cartpole-Swingup-Parity")
  rl.num_steps_per_env = steps
  rl.rsdr.sampler = sampler
  rl.rsdr.eval_interval = 0
  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=env_cfg, device=DEVICE))
  return RsdrRunner(env, asdict(rl), None, DEVICE)


def sync():
  torch.cuda.synchronize()


def rollout(runner, steps: int, timed: bool) -> dict:
  from rsl_rl.utils import check_nan

  env, alg = runner.env, runner.alg
  parts = dict(act=0.0, env_step=0.0, check_nan=0.0, process_env_step=0.0, logger=0.0)
  obs = env.get_observations().to(runner.device)
  sync()
  t_all = time.perf_counter()
  with torch.inference_mode():
    for _ in range(steps):
      t = time.perf_counter()
      actions = alg.act(obs)
      if timed:
        sync(); parts["act"] += time.perf_counter() - t; t = time.perf_counter()
      obs, rewards, dones, extras = env.step(actions.to(env.device))
      if timed:
        sync(); parts["env_step"] += time.perf_counter() - t; t = time.perf_counter()
      if runner.cfg.get("check_for_nan", True):
        check_nan(obs, rewards, dones)
      if timed:
        sync(); parts["check_nan"] += time.perf_counter() - t; t = time.perf_counter()
      alg.process_env_step(obs, rewards, dones, extras)
      if timed:
        sync(); parts["process_env_step"] += time.perf_counter() - t; t = time.perf_counter()
      runner.logger.process_env_step(rewards, dones, extras, None)
      if timed:
        sync(); parts["logger"] += time.perf_counter() - t
    sync()
    total = time.perf_counter() - t_all
    t = time.perf_counter()
    alg.compute_returns(obs)
    sync()
    returns_s = time.perf_counter() - t
  return {"total_s": total, "compute_returns_s": returns_s, **{f"{k}_s": v for k, v in parts.items()}}


def learn_parts(runner, ppo_update) -> dict:
  sync()
  t = time.perf_counter()
  losses = ppo_update()
  sync()
  ppo_s = time.perf_counter() - t
  t = time.perf_counter()
  runner.rsdr_env.end_iteration()
  sync()
  return {"ppo_update_s": ppo_s, "sampler_update_and_xi_s": time.perf_counter() - t, "num_losses": len(losses)}


def env_step_split(runner, steps: int) -> dict:
  """mjlab env.step vs. its physics call alone (same worlds, random actions)."""
  base = runner.env.unwrapped
  n = base.num_envs
  a = torch.zeros(n, base.action_manager.total_action_dim, device=DEVICE)
  with torch.inference_mode():
    for _ in range(20):
      base.step(a)
    sync(); t = time.perf_counter()
    for _ in range(steps):
      base.step(a)
    sync(); full = (time.perf_counter() - t) / steps
    for _ in range(20):
      base.sim.step()
    sync(); t = time.perf_counter()
    for _ in range(steps):
      base.sim.step()
    sync(); phys = (time.perf_counter() - t) / steps
    # RSDR wrapper overhead: RsdrVecEnv.step vs mjlab's RslRlVecEnvWrapper.step.
    inner = runner.rsdr_env.env
    for _ in range(20):
      inner.step(a)
    sync(); t = time.perf_counter()
    for _ in range(steps):
      inner.step(a)
    sync(); wrapped = (time.perf_counter() - t) / steps
    for _ in range(20):
      runner.env.step(a)
    sync(); t = time.perf_counter()
    for _ in range(steps):
      runner.env.step(a)
    sync(); rsdr = (time.perf_counter() - t) / steps
  return {
    "mjlab_env_step_ms": full * 1e3,
    "physics_only_ms": phys * 1e3,
    "rslrl_wrapper_step_ms": wrapped * 1e3,
    "rsdr_vecenv_step_ms": rsdr * 1e3,
  }


def kernel_count(runner, steps: int) -> dict:
  from torch.profiler import ProfilerActivity, profile

  env, alg = runner.env, runner.alg
  obs = env.get_observations().to(runner.device)
  with torch.inference_mode(), profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
    for _ in range(steps):
      actions = alg.act(obs)
      obs, rewards, dones, extras = env.step(actions.to(env.device))
      alg.process_env_step(obs, rewards, dones, extras)
    sync()
  evs = prof.events()
  kernels = [e for e in evs if e.device_type == torch.autograd.DeviceType.CUDA]
  gpu_us = sum(e.device_time for e in kernels)
  alg.storage.clear()
  return {"cuda_kernels_per_step": len(kernels) / steps, "gpu_busy_ms_per_step": gpu_us / steps / 1e3}


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--num-envs", type=int, default=1024)
  ap.add_argument("--steps", type=int, default=960)
  ap.add_argument("--iters", type=int, default=3)
  ap.add_argument("--sampler", default="gmmvi")
  ap.add_argument("--check-for-nan", type=int, default=None, help="override the task's RSL-RL check_for_nan")
  ap.add_argument("--out", default=None)
  args = ap.parse_args()

  t0 = time.perf_counter()
  runner = build(args.num_envs, args.sampler, args.steps)
  if args.check_for_nan is not None:
    runner.cfg["check_for_nan"] = bool(args.check_for_nan)
  sync()
  build_s = time.perf_counter() - t0
  # The runner shadows alg.update with PPO + sampler update; time them separately.
  ppo_update = None
  for cell in runner.alg.update.__closure__ or ():
    if callable(cell.cell_contents) and getattr(cell.cell_contents, "__name__", "") == "update":
      ppo_update = cell.cell_contents
  assert ppo_update is not None
  runner.alg.train_mode()

  rows = []
  for i in range(args.iters + 1):  # first iteration is warm-up
    timed = i % 2 == 0 and i > 0
    r = rollout(runner, args.steps, timed=timed)
    r.update(learn_parts(runner, ppo_update))
    r["synchronized"] = timed
    if i > 0:
      rows.append(r)
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)

  split = env_step_split(runner, 200)
  print(json.dumps(split), flush=True)
  kc = kernel_count(runner, 20)
  print(json.dumps(kc), flush=True)

  cfg = runner.alg_cfg if hasattr(runner, "alg_cfg") else runner.cfg["algorithm"]
  mb = cfg["num_learning_epochs"] * cfg["num_mini_batches"]
  out = {
    "num_envs": args.num_envs, "steps_per_env": args.steps, "sampler": args.sampler,
    "build_s": build_s, "iterations": rows, "env_step_split": split, "kernels": kc,
    "minibatch_steps_per_update": mb, "check_for_nan": bool(runner.cfg.get("check_for_nan", True)),
  }
  if args.out:
    with open(args.out, "w") as f:
      json.dump(out, f, indent=1)
  runner.env.close()


if __name__ == "__main__":
  main()
