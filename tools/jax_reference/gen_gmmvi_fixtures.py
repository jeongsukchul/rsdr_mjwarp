"""Generate GMMVI parity fixtures with the original JAX implementation.

Run in the JAX reference environment, on CPU, from this project's root:

  JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1 \
    /home/sonic/anaconda3/envs/rsdr-env/bin/python tools/jax_reference/gen_gmmvi_fixtures.py \
    --ref-repo /home/sonic/tjrjcf410/rsdr_mujoco-panda-jax-reference --out tests/fixtures/gmmvi

The reference repository is only imported (PYTHONDONTWRITEBYTECODE avoids writing
__pycache__ into it). Two kinds of fixtures are written:
  replay_*.npz  every batch (xi, component, target) and the state after each update,
                so the PyTorch port can replay the same batches and compare states;
  long_*.npz    states every `record_every` updates of a long run with JAX's own RNG,
                for distribution-level comparison.
"""

import argparse
import os
import sys

import numpy as np


def cos2d(xi):
  return 0.75 + 0.125 * np.cos(4 * np.pi * xi).sum(-1)


def ring3(xi):
  x = 2.0 * (xi[..., 0] - 0.5)
  y = 2.0 * (xi[..., 1] - 0.5)
  r = np.hypot(x, y)
  theta = np.arctan2(y, x)
  ring = np.exp(-0.5 * ((r - 0.65) / 0.12) ** 2)
  return -np.tanh(1.6 * ring * np.cos(3 * theta))


def cartpole_like(xi):
  m = xi[..., 0] / 30.0
  g = xi[..., 1] / 12.0
  return 0.05 + 0.9 * np.exp(-1.5 * (m**2 + g**2))


TARGETS = {
  "cos2d": (cos2d, (0.0, 0.0), (1.0, 1.0)),
  "ring3": (ring3, (0.0, 0.0), (1.0, 1.0)),
  "cartpole_like": (cartpole_like, (0.01, -12.0), (30.0, 0.0)),
}

# name, target, beta, iters, prior_scale, uniform_components, kind, record_every
SCENARIOS = [
  ("replay_cartpole_like_bm10", "cartpole_like", -10.0, 30, 0.1, False, "replay", 1),
  ("replay_cos2d_bm10", "cos2d", -10.0, 30, 0.5, False, "replay", 1),
  ("replay_ring3_bp1_uniform", "ring3", 1.0, 20, 0.5, True, "replay", 1),
  ("long_cartpole_like_bm10", "cartpole_like", -10.0, 414, 0.1, False, "long", 46),
] + [
  (f"long_{t}_b{'m' if b < 0 else 'p'}{abs(int(b))}", t, b, iters, 0.5, False, "long", 50)
  for t, iters in (("cos2d", 400), ("ring3", 1000))
  for b in (-10.0, 0.0, 1.0)
] + [
  (f"long_ring3_b{'m' if b < 0 else 'p'}{abs(int(b))}_uniform", "ring3", b, 1000, 0.5, True, "long", 100)
  for b in (-10.0, 1.0)
]


def _state_arrays(state):
  ms = state.model_state
  return {
    "log_weights": np.asarray(ms.gmm_state.log_weights),
    "means": np.asarray(ms.gmm_state.means),
    "chols": np.asarray(ms.gmm_state.chol_covs),
    "l2": np.asarray(ms.l2_regularizers),
    "last_etas": np.asarray(ms.last_log_etas),
    "kl_bounds": np.asarray(ms.stepsizes),
    "reward_last": np.asarray(ms.reward_history[:, -1]),
    "reward_prev": np.asarray(ms.reward_history[:, -2]),
  }


def run(name, target, beta, iters, prior_scale, uniform, kind, record_every, n, seed, out_dir):
  import jax
  import jax.numpy as jnp
  from learning.agents.sampler_ppo.sampler_losses import make_gmm_update
  from learning.module.gmmvi.network import create_gmm_network_and_state

  fn, low, high = TARGETS[target]
  low = jnp.asarray(low, dtype=jnp.float32)
  high = jnp.asarray(high, dtype=jnp.float32)
  key = jax.random.PRNGKey(seed)
  key, init_key = jax.random.split(key)
  state, net = create_gmm_network_and_state(
    2, n, n, init_key, prior_scale=prior_scale, bound_info=(low, high)
  )
  update = jax.jit(make_gmm_update(net))
  record = {f"init_{k}": v for k, v in _state_arrays(state).items()}
  steps = []
  per_step = {}
  for t in range(iters):
    key, k_sample, k_update = jax.random.split(key, 3)
    if uniform:
      xi, mapping = net.sample_selector.select_samples(state.model_state, k_sample)
    else:
      xi, mapping = net.model.sample(state.model_state.gmm_state, k_sample, n)
    target_lnpdf = jnp.asarray(beta * fn(np.asarray(xi)), dtype=jnp.float32)
    db = net.sample_selector.save_samples(
      state.model_state, state.sample_db_state, xi, target_lnpdf, jnp.zeros_like(xi), mapping
    )
    state = update(state._replace(sample_db_state=db), k_update)
    if kind == "replay":
      for k, v in (("xi", xi), ("mapping", mapping), ("target_lnpdf", target_lnpdf)):
        per_step.setdefault(k, []).append(np.asarray(v))
    if kind == "replay" or (t + 1) % record_every == 0 or t + 1 == iters:
      steps.append(t + 1)
      for k, v in _state_arrays(state).items():
        per_step.setdefault(k, []).append(v)
  record.update({k: np.stack(v) for k, v in per_step.items()})
  record.update(
    steps=np.asarray(steps),
    low=np.asarray(low),
    high=np.asarray(high),
    beta=np.float32(beta),
    prior_scale=np.float32(prior_scale),
    num_samples=np.int64(n),
    uniform_components=np.bool_(uniform),
    target_name=np.str_(target),
    seed=np.int64(seed),
  )
  path = os.path.join(out_dir, f"{name}.npz")
  np.savez_compressed(path, **record)
  w = np.exp(record["log_weights"][-1])
  print(f"{name}: {iters} updates, final weight entropy {-(w * np.log(w)).sum():.3f} -> {path}")


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("--ref-repo", required=True)
  parser.add_argument("--out", required=True)
  parser.add_argument("--num-samples", type=int, default=1024)
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument("--only", default=None, help="comma-separated scenario names")
  args = parser.parse_args()
  sys.path.insert(0, os.path.abspath(args.ref_repo))
  os.makedirs(args.out, exist_ok=True)
  only = set(args.only.split(",")) if args.only else None
  for scenario in SCENARIOS:
    if only is None or scenario[0] in only:
      run(*scenario, n=args.num_samples, seed=args.seed, out_dir=args.out)


if __name__ == "__main__":
  main()
