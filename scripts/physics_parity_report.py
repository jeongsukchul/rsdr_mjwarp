"""mjlab (MuJoCo Warp 4.0.1) vs the JAX reference (MJX impl=warp / impl=jax) on Cartpole.

Uses tests/fixtures/physics/cartpole.npz (tools/jax_reference/gen_physics_fixture.py).
One world per scenario on Rsdr-Cartpole-Swingup-Parity; xi written with the RSDR adapter.

  CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/physics_parity_report.py --out docs/reports/physics_parity.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "physics" / "cartpole.npz"


def run_mjlab(fx: dict, set_const_mode: str) -> dict[str, np.ndarray]:
  from mjlab.envs import ManagerBasedRlEnv

  from rsdr_mjwarp.attach.adapters.cartpole import CartpoleDynamicsAdapter
  from rsdr_mjwarp.attach.terms import RsdrEnvState
  from rsdr_mjwarp.tasks.cartpole import rsdr_cartpole_parity_env_cfg

  n, t_len = fx["actions"].shape[:2]
  cfg = rsdr_cartpole_parity_env_cfg()
  cfg.scene.num_envs = n
  env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
  dev = env.device
  try:
    state = RsdrEnvState(env, CartpoleDynamicsAdapter(), set_const_mode)
    env.rsdr = state
    state.apply_now(env, torch.as_tensor(fx["xi"], device=dev), torch.arange(n, device=dev))
    asset = env.scene["cartpole"]
    actions = torch.as_tensor(fx["actions"], device=dev)

    env.reset()
    asset.write_joint_state_to_sim(torch.as_tensor(fx["q0"], device=dev), torch.as_tensor(fx["v0"], device=dev))
    q, v = [asset.data.joint_pos.clone()], [asset.data.joint_vel.clone()]
    for t in range(t_len):
      env.step(actions[:, t])
      q.append(asset.data.joint_pos.clone())
      v.append(asset.data.joint_vel.clone())
    open_q = torch.stack(q, 1).cpu().numpy()
    open_v = torch.stack(v, 1).cpu().numpy()

    env.reset()
    q_in = torch.as_tensor(fx["onestep_qpos_in"], device=dev)
    v_in = torch.as_tensor(fx["onestep_qvel_in"], device=dev)
    qo, vo = [], []
    for t in range(t_len):
      asset.write_joint_state_to_sim(q_in[:, t], v_in[:, t])
      # The fixture builds fresh MJX data for every one-step call (qacc_warmstart = 0);
      # with 1 solver iteration the warm start matters, so match it.
      env.sim.data.qacc_warmstart[:] = 0.0
      env.step(actions[:, t])
      qo.append(asset.data.joint_pos.clone())
      vo.append(asset.data.joint_vel.clone())
    return {
      "open_qpos": open_q,
      "open_qvel": open_v,
      "onestep_qpos": torch.stack(qo, 1).cpu().numpy(),
      "onestep_qvel": torch.stack(vo, 1).cpu().numpy(),
    }
  finally:
    env.close()


def errors(a: np.ndarray, b: np.ndarray) -> dict[str, list[float]]:
  """Max |a-b| over state dims, per scenario: overall and at a few horizons."""
  e = np.abs(a - b).max(axis=-1)  # [scenario, time]
  out = {"max": e.max(axis=1).tolist()}
  for h in (1, 10, 50, 100, e.shape[1] - 1):
    out[f"t{h}"] = e[:, h].tolist()
  return out


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--out", default=None)
  args = ap.parse_args()
  with np.load(FIXTURE) as f:
    fx = {k: f[k] for k in f.files}
  names = [f"xi=({x[0]:g},{x[1]:g}) {s}" for x, s in zip(fx["xi"], fx["state_kind"])]
  report = {"scenarios": names}
  # Steps that start at the slider limit (|x| near 1.8). With 1 solver iteration the
  # limit response depends on the solver's initial guess (warm start), and even the
  # two MJX backends disagree there; free steps are compared separately.
  at_limit = np.abs(fx["onestep_qpos_in"][..., 0]) > 1.75
  report["onestep_limit_steps"] = at_limit.sum(axis=1).tolist()
  spread = np.abs(fx["onestep_qvel_warp"] - fx["onestep_qvel_jax"]).max(axis=-1)
  report["mjx_warp_vs_mjx_jax/onestep_qvel/limit"] = np.where(at_limit, spread, 0).max(axis=1).tolist()
  report["mjx_warp_vs_mjx_jax/onestep_qvel/free"] = np.where(~at_limit, spread, 0).max(axis=1).tolist()
  runs = {mode: run_mjlab(fx, mode) for mode in ("jax_compat", "consistent")}
  for mode, r in runs.items():
    for impl in ("warp", "jax"):
      report[f"{mode}/open_qpos_vs_mjx_{impl}"] = errors(r["open_qpos"], fx[f"open_qpos_{impl}"])
      for k in ("qpos", "qvel"):
        diff = np.abs(r[f"onestep_{k}"] - fx[f"onestep_{k}_{impl}"]).max(axis=-1)  # [scenario, t]
        report[f"{mode}/onestep_{k}_vs_mjx_{impl}/free"] = np.where(~at_limit, diff, 0).max(axis=1).tolist()
        report[f"{mode}/onestep_{k}_vs_mjx_{impl}/limit"] = np.where(at_limit, diff, 0).max(axis=1).tolist()
  report["mjx_warp_vs_mjx_jax/open_qpos"] = errors(fx["open_qpos_warp"], fx["open_qpos_jax"])
  report["consistent_vs_compat/open_qpos"] = errors(runs["consistent"]["open_qpos"], runs["jax_compat"]["open_qpos"])

  print(f"{'scenario':28s} {'1step free':>10s} {'1step lim':>9s} {'w-j lim':>8s} {'open t10':>9s} {'open t100':>9s} {'open max':>9s} {'mjx w-j max':>11s} {'set_const max':>13s}")
  for i, name in enumerate(names):
    print(
      f"{name:28s} {report['jax_compat/onestep_qvel_vs_mjx_warp/free'][i]:10.2e} "
      f"{report['jax_compat/onestep_qvel_vs_mjx_warp/limit'][i]:9.2e} "
      f"{report['mjx_warp_vs_mjx_jax/onestep_qvel/limit'][i]:8.2e} "
      f"{report['jax_compat/open_qpos_vs_mjx_warp']['t10'][i]:9.2e} "
      f"{report['jax_compat/open_qpos_vs_mjx_warp']['t100'][i]:9.2e} "
      f"{report['jax_compat/open_qpos_vs_mjx_warp']['max'][i]:9.2e} "
      f"{report['mjx_warp_vs_mjx_jax/open_qpos']['max'][i]:11.2e} "
      f"{report['consistent_vs_compat/open_qpos']['max'][i]:13.2e}"
    )
  if args.out:
    Path(args.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
  main()
