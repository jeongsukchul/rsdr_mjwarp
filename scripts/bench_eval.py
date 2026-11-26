"""Grid evaluation wall-clock vs. eval_seed_batch (parity task, 64x64 grid, 10 seeds).

Uses an untrained policy network of the parity actor's shape (4 x 32 swish), so the
policy cost per step matches training.

  CUDA_VISIBLE_DEVICES=0 env -u PYTHONPATH .venv/bin/python scripts/bench_eval.py --batches 1 2 5 10
"""

import argparse
import json
import time

import torch


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--batches", type=int, nargs="+", default=[1, 2, 5, 10])
  ap.add_argument("--repeats", type=int, default=2)
  ap.add_argument("--out", default=None)
  args = ap.parse_args()
  import mjlab.tasks  # noqa: F401
  from mjlab.tasks.registry import load_env_cfg

  from rsdr_mjwarp.attach.adapters.cartpole import CartpoleDynamicsAdapter
  from rsdr_mjwarp.evaluation.evaluator import GridEvaluator

  dev = "cuda:0"
  torch.manual_seed(0)
  layers, d = [], 11
  for _ in range(4):
    layers += [torch.nn.Linear(d, 32), torch.nn.SiLU()]
    d = 32
  net = torch.nn.Sequential(*layers, torch.nn.Linear(d, 1)).to(dev)
  policy = lambda obs: net(obs["actor"])  # noqa: E731
  rows = []
  for b in args.batches:
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    ev = GridEvaluator(load_env_cfg("Rsdr-Cartpole-Swingup-Parity"), CartpoleDynamicsAdapter(), "jax_compat",
                       64, 10, 0, dev, seed_batch=b)
    build = time.perf_counter() - t0
    times = []
    for _ in range(args.repeats):
      _, stats = ev.evaluate(policy)
      times.append(stats["eval_seconds"])
    free, total = torch.cuda.mem_get_info()
    ev.close()
    row = {"seed_batch": b, "worlds": 4096 * b, "build_s": build, "eval_s": times,
           "torch_peak_mem_mb": torch.cuda.max_memory_allocated() / 2**20, "gpu_used_mb": (total - free) / 2**20,
           "mean": stats["mean"]}
    rows.append(row)
    print(json.dumps(row), flush=True)
  if args.out:
    with open(args.out, "w") as f:
      json.dump(rows, f, indent=1)


if __name__ == "__main__":
  main()
