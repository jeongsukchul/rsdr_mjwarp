"""FR3 benchmark matrix (work order 6.5), measured on the Phase 2 main task
(Rsdr-FR3-PickCube-IntGrip-Tanh: reference box, integrated gripper, tanh actions).

A  no DR: physics steps/s (sim.step, CUDA graph) and policy steps/s (env.step, 4
   physics steps + managers), GPU memory, for 256 / 1024 / 4096 worlds.
B  fast DR (pad friction, damping, kp): latency of one write to all worlds, and policy
   steps/s when every step writes new fast xi to all worlds.
C  slow DR (cube mass) + set_const: set_const latency, and policy steps/s with per-episode
   xi under different reset patterns: synchronized time-outs every L steps, or
   asynchronous resets (random initial episode lengths, every step resets ~N/L worlds),
   each with set_const (consistent) and without (jax_compat).
D  evaluation: 1024 Sobol xi x 4 seeds on 4096 worlds (seed batch 4) vs 1 seed at a time;
   wall-clock and episodes/s.
E  fast DR drift during the episode (4096 worlds): xi random-walks every step; overhead and
   readback consistency.

  python scripts/bench_fr3.py --out docs/reports/bench_fr3.json
"""

from __future__ import annotations

import argparse
import json
import time

import torch

DEVICE = "cuda:0"


def _sync():
  torch.cuda.synchronize()


def make_env(num_envs: int, episode_s: float | None = None, mode: str = "consistent"):
  import mjlab.tasks  # noqa: F401
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import RslRlVecEnvWrapper

  from rsdr_mjwarp.attach.adapters.fr3 import Fr3DynamicsAdapter
  from rsdr_mjwarp.attach.terms import RsdrEnvState
  adapter = Fr3DynamicsAdapter()
  cfg = main_task_cfg(adapter)
  cfg.scene.num_envs = num_envs
  if episode_s is not None:
    cfg.episode_length_s = episode_s
  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=DEVICE))
  u = env.unwrapped
  u.rsdr = RsdrEnvState(u, adapter, mode)
  return env, adapter


def main_task_cfg(adapter):
  from rsdr_mjwarp.tasks.fr3 import fr3_pick_cube_ref_env_cfg

  return fr3_pick_cube_ref_env_cfg(adapter=adapter, gripper="integrated", squash=True)


def random_xi(adapter, n, gen=None):
  low, high, _ = adapter.domain.tensors(DEVICE)
  return low + (high - low) * torch.rand(n, adapter.domain.dim, device=DEVICE, generator=gen)


def timed(fn, n, warmup=20):
  for _ in range(warmup):
    fn()
  _sync()
  t0 = time.perf_counter()
  for _ in range(n):
    fn()
  _sync()
  return (time.perf_counter() - t0) / n


def bench_a(sizes, steps):
  out = []
  for n in sizes:
    torch.cuda.reset_peak_memory_stats()
    t_build = time.perf_counter()
    env, _ = make_env(n)
    build = time.perf_counter() - t_build
    sim = env.unwrapped.sim
    a = torch.zeros(n, env.num_actions, device=DEVICE)
    phys = timed(sim.step, steps)
    pol = timed(lambda: env.step(a), steps)
    free, total = torch.cuda.mem_get_info()
    out.append({
      "num_envs": n,
      "build_s": build,
      "physics_ms": phys * 1e3,
      "physics_steps_per_s": n / phys,
      "policy_ms": pol * 1e3,
      "policy_steps_per_s": n / pol,
      "decimation": int(env.unwrapped.cfg.decimation),
      "torch_peak_mb": torch.cuda.max_memory_allocated() / 2**20,
      "gpu_used_mb": (total - free) / 2**20,
    })
    print("A", out[-1], flush=True)
    env.close()
  return out


def bench_b(n, steps):
  env, adapter = make_env(n)
  u = env.unwrapped
  ids = torch.arange(n, device=DEVICE)
  fast = torch.tensor([g.slow is False for g in adapter.params], device=DEVICE)
  xi0 = adapter.read(u).clone()

  def write_fast():
    xi = torch.where(fast, random_xi(adapter, n), xi0)
    u.rsdr.apply_now(u, xi, ids)

  a = torch.zeros(n, env.num_actions, device=DEVICE)
  base = timed(lambda: env.step(a), steps)
  write = timed(write_fast, steps)
  both = timed(lambda: (write_fast(), env.step(a)), steps)
  res = {
    "num_envs": n,
    "write_fast_all_ms": write * 1e3,
    "policy_ms": base * 1e3,
    "policy_ms_with_fast_write_every_step": both * 1e3,
    "set_const_calls": u.rsdr.num_set_const,
  }
  print("B", res, flush=True)
  env.close()
  return res


def bench_c(n, steps, lengths):
  out = []
  env, adapter = make_env(n)
  u = env.unwrapped
  ids = torch.arange(n, device=DEVICE)
  slow_xi = lambda: random_xi(adapter, n)  # noqa: E731
  setc = timed(lambda: u.sim.recompute_constants(adapter.set_const_groups), 50, warmup=5)
  write_slow = timed(lambda: u.rsdr.apply_now(u, slow_xi(), ids), 50, warmup=5)
  out.append({"num_envs": n, "set_const_all_ms": setc * 1e3, "write_slow_all_ms_incl_set_const": write_slow * 1e3})
  print("C", out[-1], flush=True)
  env.close()
  for mode in ("consistent", "jax_compat"):
    for length in lengths:
      for pattern in ("sync", "async"):
        env, adapter = make_env(n, episode_s=length * 0.02, mode=mode)
        u = env.unwrapped
        state = u.rsdr
        if pattern == "async":
          env.episode_length_buf = torch.randint_like(env.episode_length_buf, high=int(env.max_episode_length))
        a = torch.zeros(n, env.num_actions, device=DEVICE)

        def step():
          state.set_pending(random_xi(adapter, n), ids)  # every reset gets a new xi
          env.step(a)

        calls0 = state.num_set_const
        n_steps = max(steps, 2 * length)  # cover at least two synchronized resets
        dt = timed(step, n_steps, warmup=0)
        res = {
          "num_envs": n,
          "mode": mode,
          "pattern": pattern,
          "episode_steps": length,
          "policy_ms": dt * 1e3,
          "policy_steps_per_s": n / dt,
          "steps": n_steps,
          "set_const_per_step": (state.num_set_const - calls0) / n_steps,
        }
        out.append(res)
        print("C", res, flush=True)
        env.close()
  return out


def bench_d(points, seeds, batches, episode_s=None):
  import mjlab.tasks  # noqa: F401

  from rsdr_mjwarp.attach.adapters.fr3 import Fr3DynamicsAdapter
  from rsdr_mjwarp.evaluation.evaluator import GridEvaluator
  from rsdr_mjwarp.evaluation.metrics import sobol_points
  out = []
  adapter = Fr3DynamicsAdapter()
  pts = sobol_points(points, adapter.domain.low, adapter.domain.high, 0)
  cfg = main_task_cfg(Fr3DynamicsAdapter())
  if episode_s is not None:
    cfg.episode_length_s = episode_s
  num_actions = 8
  torch.manual_seed(0)
  w = {}

  def policy(obs):
    x = obs["actor"]
    if "w" not in w:
      w["w"] = torch.randn(x.shape[-1], num_actions, device=DEVICE) * 0.1
    return x @ w["w"]

  for b in batches:
    t0 = time.perf_counter()
    ev = GridEvaluator(cfg, Fr3DynamicsAdapter(), "consistent", 0, seeds, 0, DEVICE, seed_batch=b, points=pts)
    build = time.perf_counter() - t0
    _, stats = ev.evaluate(policy)
    episodes = points * seeds
    res = {
      "points": points,
      "seeds": seeds,
      "seed_batch": b,
      "worlds": ev.env.num_envs,
      "build_s": build,
      "eval_s": stats["eval_seconds"],
      "episodes_per_s": episodes / stats["eval_seconds"],
    }
    out.append(res)
    print("D", res, flush=True)
    ev.close()
  return out


def bench_e(n, steps):
  env, adapter = make_env(n)
  u = env.unwrapped
  ids = torch.arange(n, device=DEVICE)
  low, high, _ = adapter.domain.tensors(DEVICE)
  fast = torch.tensor([not g.slow for g in adapter.params], device=DEVICE)
  xi = adapter.read(u).clone()
  a = torch.zeros(n, env.num_actions, device=DEVICE)
  max_err = torch.zeros((), device=DEVICE)

  def drift():
    nonlocal xi, max_err
    step = 0.01 * (high - low) * torch.randn_like(xi)
    xi = torch.where(fast, (xi + step).clamp(low, high), xi)
    u.rsdr.apply_now(u, xi, ids)
    env.step(a)
    max_err = torch.maximum(max_err, (adapter.read(u) - xi).abs().max())

  base = timed(lambda: env.step(a), steps)
  dt = timed(drift, steps)
  obs = env.get_observations()
  res = {
    "num_envs": n,
    "policy_ms": base * 1e3,
    "policy_ms_with_drift": dt * 1e3,
    "overhead_pct": 100 * (dt / base - 1),
    "max_readback_error": float(max_err),
    "obs_finite": bool(all(torch.isfinite(v).all() for v in obs.values())),
    "set_const_calls": u.rsdr.num_set_const,
  }
  print("E", res, flush=True)
  env.close()
  return res


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--sizes", type=int, nargs="+", default=[256, 1024, 4096])
  ap.add_argument("--steps", type=int, default=200)
  ap.add_argument("--lengths", type=int, nargs="+", default=[50, 500])
  ap.add_argument("--only", default="ABCDE")
  ap.add_argument("--eval-points", type=int, default=1024)
  ap.add_argument("--eval-episode-s", type=float, default=None, help="shorter episodes for a dry run")
  ap.add_argument("--out", default=None)
  args = ap.parse_args()
  res = {"gpu": torch.cuda.get_device_name(0)}
  if "A" in args.only:
    res["A"] = bench_a(args.sizes, args.steps)
  if "B" in args.only:
    res["B"] = [bench_b(n, args.steps) for n in args.sizes]
  if "C" in args.only:
    res["C"] = [r for n in args.sizes for r in bench_c(n, args.steps, args.lengths)]
  if "D" in args.only:
    res["D"] = bench_d(args.eval_points, 4, [1, 2, 4], args.eval_episode_s)
  if "E" in args.only:
    res["E"] = bench_e(4096, args.steps)
  if args.out:
    with open(args.out, "w") as f:
      json.dump(res, f, indent=1)


if __name__ == "__main__":
  main()
