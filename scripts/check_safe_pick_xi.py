"""Phase 3 pre-check: do SafePickCube costs depend on xi? (before any constrained training)

Evaluates trained Phase 2 pick policies (Rsdr-FR3-PickCube-IntGrip-Tanh, unconstrained) on
the Sobol xi set with candidate costs at several thresholds, 16 evaluation seeds. Per cost:
mean, split-half reliability of the per-xi mean (eval seeds 0-7 vs 8-15; ~0 means per-xi
differences are noise) and Spearman correlation with each xi dimension. A cost is usable
for a Safe-RSDR comparison only if its per-xi values repeat (r well above 0).

  .venv/bin/python scripts/check_safe_pick_xi.py runs/fr3_tanh_long/*/*_udr_s0/model_1999.pt --sampler uniform
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict

import numpy as np
import torch
from mjlab.managers.reward_manager import RewardTermCfg

DEVICE = "cuda:0"
TASK = "Rsdr-FR3-PickCube-IntGrip-Tanh"


def candidate_costs():
  from rsdr_mjwarp.tasks.fr3_safe import DropCost, GripForceCost, table_force_cost

  c = {"drop": RewardTermCfg(func=DropCost, weight=1.0)}
  for f in (3.0, 5.0, 6.0, 6.8):
    c[f"grip_gt{f:g}"] = RewardTermCfg(func=GripForceCost, weight=1.0, params={"limit": f})
  for f in (5.0, 10.0, 20.0):
    c[f"table_gt{f:g}"] = RewardTermCfg(func=table_force_cost, weight=1.0, params={"limit": f})
  return c


def rank(x):
  return np.argsort(np.argsort(x)).astype(float)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("checkpoints", nargs="+")
  ap.add_argument("--sampler", default="uniform")
  ap.add_argument("--num-seeds", type=int, default=16)
  ap.add_argument("--seed-batch", type=int, default=8)
  ap.add_argument("--out", default="")
  args = ap.parse_args()

  import mjlab.tasks  # noqa: F401
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import RslRlVecEnvWrapper
  from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

  from rsdr_mjwarp.attach.adapters.fr3 import Fr3DynamicsAdapter
  from rsdr_mjwarp.evaluation.evaluator import GridEvaluator
  from rsdr_mjwarp.evaluation.metrics import evaluation_points
  from rsdr_mjwarp.tasks.fr3_safe import fr3_safe_pick_env_cfg

  env_cfg = load_env_cfg(TASK)
  env_cfg.scene.num_envs = 512
  agent_cfg = load_rl_cfg(TASK)
  agent_cfg.rsdr.eval_interval = 0
  agent_cfg.rsdr.sampler = args.sampler
  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=env_cfg, device=DEVICE), clip_actions=agent_cfg.clip_actions)
  runner = load_runner_cls(TASK)(env, asdict(agent_cfg), device=DEVICE)
  adapter = Fr3DynamicsAdapter()
  c = agent_cfg.rsdr
  points = evaluation_points("sobol", c.eval_grid_size, c.eval_num_points, adapter.domain.low, adapter.domain.high, c.eval_seed)
  ev = GridEvaluator(
    fr3_safe_pick_env_cfg(adapter=Fr3DynamicsAdapter(), costs=candidate_costs()), adapter, c.set_const_mode, 0,
    args.num_seeds, c.eval_seed, DEVICE, seed_batch=args.seed_batch, points=points, success_command="lift_height",
  )
  names = adapter.domain.names
  report = {}
  for ck in args.checkpoints:
    runner.load(ck)
    policy = runner.get_inference_policy(device=DEVICE)
    returns, stats = ev.evaluate(policy)
    C, S, g = ev.last_costs, ev.last_success, ev.grid
    h = C.shape[0] // 2
    rows = {"success_mean": float(S.mean()), "return_mean": float(returns.mean())}
    succ = S.mean(0)
    rows["success_split_half_r"] = float(np.corrcoef(S[:h].mean(0), S[h:].mean(0))[0, 1])
    print(f"\n{ck}\n  success {S.mean():.3f}, split-half r {rows['success_split_half_r']:.2f}, "
          + " ".join(f"rho({n})={np.corrcoef(rank(succ), rank(g[:, i]))[0, 1]:+.2f}" for i, n in enumerate(names[:2])))
    for k, name in enumerate(ev.cost_names):
      x = C[:, :, k]
      per = x.mean(0)
      r = float(np.corrcoef(x[:h].mean(0), x[h:].mean(0))[0, 1]) if per.std() > 0 else float("nan")
      rho = {n: float(np.corrcoef(rank(per), rank(g[:, i]))[0, 1]) if per.std() > 0 else float("nan") for i, n in enumerate(names)}
      top = np.argsort(per)[-len(per) // 10 :]
      rows[name] = {"mean": float(x.mean()), "violation_rate": float((x > 0).mean()), "split_half_r": r, "spearman": rho,
                    "cvar10": float(per[top].mean()), "top10_mass_scale": float(g[top, 0].mean()), "top10_friction": float(g[top, 1].mean())}
      print(f"  {name:12s} mean {x.mean():7.2f}  viol {(x > 0).mean():.3f}  cvar10 {per[top].mean():7.2f}  split-half r {r:+.2f}  "
            + " ".join(f"rho({n[:8]})={v:+.2f}" for n, v in rho.items())
            + f"  top10%: mass x{g[top, 0].mean():.2f} mu {g[top, 1].mean():.2f}")
    report[ck] = rows
  if args.out:
    with open(args.out, "w") as f:
      json.dump(report, f, indent=1)


if __name__ == "__main__":
  main()
