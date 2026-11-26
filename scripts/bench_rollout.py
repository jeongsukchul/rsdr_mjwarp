"""Random-action rollouts on the RSDR Cartpole tasks: correctness smoke + throughput.

Reports, per world count: env construction time, warm-up time, steady-state env
steps/s over the timed window (after warm-up), total wall-clock, and the cost of
writing xi to every world (with and without set_const).

  CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/bench_rollout.py --task parity --num-envs 1 256 1024 4096
"""

import argparse
import json
import time

import torch


def build(task: str, num_envs: int):
  from mjlab.envs import ManagerBasedRlEnv

  from rsdr_mjwarp.tasks.cartpole import rsdr_cartpole_parity_env_cfg, rsdr_cartpole_swingup_env_cfg

  cfg = rsdr_cartpole_parity_env_cfg() if task == "parity" else rsdr_cartpole_swingup_env_cfg()
  cfg.scene.num_envs = num_envs
  return ManagerBasedRlEnv(cfg=cfg, device="cuda:0")


def bench(task: str, num_envs: int, warmup: int, steps: int, seed: int) -> dict:
  from rsdr_mjwarp.attach.adapters.cartpole import CartpoleDynamicsAdapter
  from rsdr_mjwarp.attach.terms import RsdrEnvState

  torch.manual_seed(seed)
  t_start = time.perf_counter()
  env = build(task, num_envs)
  torch.cuda.synchronize()
  t_built = time.perf_counter()
  gen = torch.Generator(device="cuda:0").manual_seed(seed)
  act = lambda: torch.rand(num_envs, 1, generator=gen, device="cuda:0") * 2 - 1
  obs, _ = env.reset()
  for _ in range(warmup):
    env.step(act())
  torch.cuda.synchronize()
  t_warm = time.perf_counter()
  bad = 0
  ret = torch.zeros(num_envs, device="cuda:0")
  for _ in range(steps):
    obs, rew, term, trunc, _ = env.step(act())
    ret += rew
  bad += int((~torch.isfinite(obs["actor"])).any()) + int((~torch.isfinite(ret)).any())
  torch.cuda.synchronize()
  t_end = time.perf_counter()

  # Cost of writing xi to all worlds (per-iteration schedule), without / with set_const.
  xi_cost = {}
  ids = torch.arange(num_envs, device="cuda:0")
  for mode in ("jax_compat", "consistent"):
    state = RsdrEnvState(env, CartpoleDynamicsAdapter(), mode)
    lo, hi = torch.tensor([0.01, -12.0], device="cuda:0"), torch.tensor([30.0, 0.0], device="cuda:0")
    reps = 50
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
      xi = lo + (hi - lo) * torch.rand(num_envs, 2, generator=gen, device="cuda:0")
      state.apply_now(env, xi, ids)
    torch.cuda.synchronize()
    xi_cost[mode] = (time.perf_counter() - t0) / reps * 1e3
  env.close()
  return {
    "task": task,
    "num_envs": num_envs,
    "decimation": env.cfg.decimation,
    "construct_s": t_built - t_start,
    "warmup_s": t_warm - t_built,
    "steady_env_steps_per_s": num_envs * steps / (t_end - t_warm),
    "steady_physics_steps_per_s": num_envs * steps * env.cfg.decimation / (t_end - t_warm),
    "total_wall_s": t_end - t_start,
    "timed_steps": steps,
    "nonfinite": bad,
    "mean_return_random": float(ret.mean()),
    "xi_write_ms": xi_cost["jax_compat"],
    "xi_write_set_const_ms": xi_cost["consistent"],
  }


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--task", default="parity", choices=["parity", "native"])
  ap.add_argument("--num-envs", type=int, nargs="+", default=[1, 256, 1024, 4096])
  ap.add_argument("--warmup", type=int, default=100)
  ap.add_argument("--steps", type=int, default=1000)
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--out", default=None)
  args = ap.parse_args()
  rows = []
  for n in args.num_envs:
    r = bench(args.task, n, args.warmup, args.steps, args.seed)
    rows.append(r)
    print(
      f"[{r['task']}] N={n:5d}  build {r['construct_s']:.1f}s  warmup {r['warmup_s']:.2f}s  "
      f"steady {r['steady_env_steps_per_s']:,.0f} env-steps/s ({r['steady_physics_steps_per_s']:,.0f} physics)  "
      f"total {r['total_wall_s']:.1f}s  xi write {r['xi_write_ms']:.3f} ms / +set_const {r['xi_write_set_const_ms']:.3f} ms  "
      f"nonfinite={r['nonfinite']}",
      flush=True,
    )
  if args.out:
    with open(args.out, "w") as f:
      json.dump(rows, f, indent=1)


if __name__ == "__main__":
  main()
