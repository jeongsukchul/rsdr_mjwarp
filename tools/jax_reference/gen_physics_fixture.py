"""Cartpole physics fixture from the JAX reference (MJX impl=warp and impl=jax).

xi is applied with the reference's own domain_randomize_eval, data is built with its
mjx_env.make_data and stepped with mjx_env.step, so the fixture matches training.
For every scenario it records
  open-loop:  qpos/qvel over T steps from the same initial state and action sequence;
  one-step:   next state from each state of the impl=warp open-loop trajectory
              (identical inputs for every simulator, isolating per-step differences).

  CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1 env -u LD_LIBRARY_PATH \
    /home/sonic/anaconda3/envs/rsdr-env/bin/python tools/jax_reference/gen_physics_fixture.py \
    --ref-repo /home/sonic/tjrjcf410/rsdr_mujoco-panda-jax-reference --out tests/fixtures/physics/cartpole.npz
"""

import argparse
import os
import sys

import numpy as np

T = 300
XIS = [(1.0, -9.81), (0.01, -12.0), (30.0, -12.0), (30.0, -0.5), (5.0, -6.0)]
STATES = {
  "swingup": ((0.01, np.pi + 0.01), (0.01, -0.01)),
  "limit": ((1.6, 0.3), (2.0, 0.0)),  # cart runs into the slider limit at 1.8
}


def scenarios(seed):
  rng = np.random.default_rng(seed)
  out = []
  for xi in XIS:
    for state, (q0, v0) in STATES.items():
      if state == "limit":
        actions = np.ones((T, 1), np.float32)
      else:
        actions = rng.uniform(-1, 1, size=(T, 1)).astype(np.float32)
      out.append((xi, state, np.array(q0, np.float32), np.array(v0, np.float32), actions))
  return out


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--ref-repo", required=True)
  ap.add_argument("--out", required=True)
  ap.add_argument("--seed", type=int, default=0)
  args = ap.parse_args()
  sys.path.insert(0, os.path.abspath(args.ref_repo))
  import jax
  import jax.numpy as jnp
  from mujoco import mjx

  from custom_envs import mjx_env
  from custom_envs.dm_control_suite import cartpole

  sc = scenarios(args.seed)
  rec = {
    "xi": np.array([s[0] for s in sc], np.float32),
    "state_kind": np.array([s[1] for s in sc]),
    "q0": np.stack([s[2] for s in sc]),
    "v0": np.stack([s[3] for s in sc]),
    "actions": np.stack([s[4] for s in sc]),
  }
  trajectories = {}
  for impl in ("warp", "jax"):
    cfg = cartpole.default_config()
    cfg.impl = impl
    env = cartpole.Balance(swing_up=True, sparse=False, config=cfg)
    step = jax.jit(lambda m, d, a: mjx_env.step(m, d, a))

    def data(q, v):
      return mjx_env.make_data(
        env.mj_model, qpos=jnp.asarray(q), qvel=jnp.asarray(v), impl=impl, nconmax=0, njmax=2
      )

    qs, vs = [], []
    for xi, _, q0, v0, actions in sc:
      m, _ = cartpole.domain_randomize_eval(env.mjx_model, None, params=jnp.asarray(xi))
      d = mjx.forward(m, data(q0, v0))
      q, v = [np.asarray(d.qpos)], [np.asarray(d.qvel)]
      for a in actions:
        d = step(m, d, jnp.asarray(a))
        q.append(np.asarray(d.qpos))
        v.append(np.asarray(d.qvel))
      qs.append(np.stack(q))
      vs.append(np.stack(v))
    trajectories[impl] = (np.stack(qs), np.stack(vs))
    rec[f"open_qpos_{impl}"], rec[f"open_qvel_{impl}"] = trajectories[impl]

  # One-step from the impl=warp open-loop states.
  q_in, v_in = trajectories["warp"][0][:, :-1], trajectories["warp"][1][:, :-1]
  rec["onestep_qpos_in"], rec["onestep_qvel_in"] = q_in, v_in
  for impl in ("warp", "jax"):
    cfg = cartpole.default_config()
    cfg.impl = impl
    env = cartpole.Balance(swing_up=True, sparse=False, config=cfg)
    step = jax.jit(lambda m, d, a: mjx_env.step(m, d, a))
    qo = np.zeros_like(q_in)
    vo = np.zeros_like(v_in)
    for i, (xi, _, _, _, actions) in enumerate(sc):
      m, _ = cartpole.domain_randomize_eval(env.mjx_model, None, params=jnp.asarray(xi))
      for t in range(T):
        d = mjx_env.make_data(
          env.mj_model, qpos=jnp.asarray(q_in[i, t]), qvel=jnp.asarray(v_in[i, t]), impl=impl, nconmax=0, njmax=2
        )
        d = step(m, d, jnp.asarray(actions[t]))
        qo[i, t], vo[i, t] = np.asarray(d.qpos), np.asarray(d.qvel)
    rec[f"onestep_qpos_{impl}"], rec[f"onestep_qvel_{impl}"] = qo, vo

  import mujoco

  rec["mujoco_version"] = np.str_(mujoco.__version__)
  rec["jax_version"] = np.str_(jax.__version__)
  os.makedirs(os.path.dirname(args.out), exist_ok=True)
  np.savez_compressed(args.out, **rec)
  dq = np.abs(rec["open_qpos_warp"] - rec["open_qpos_jax"]).max(axis=(1, 2))
  print("max |qpos warp - jax| per scenario:", np.round(dq, 4))
  print(f"wrote {args.out}")


if __name__ == "__main__":
  main()
