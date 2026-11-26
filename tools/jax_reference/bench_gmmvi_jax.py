"""GMMVI update time of the original JAX code (run in rsdr-env; JAX_PLATFORMS=cpu for CPU). Pair: scripts/bench_gmmvi.py."""
import sys, time, json, numpy as np
sys.path.insert(0, "/home/sonic/tjrjcf410/rsdr_mujoco-panda-jax-reference")
import jax, jax.numpy as jnp
from learning.agents.sampler_ppo.sampler_losses import make_gmm_update
from learning.module.gmmvi.network import create_gmm_network_and_state

def target(xi):
  return 0.05 + 0.9 * jnp.exp(-1.5 * ((xi[..., 0] / 30.0) ** 2 + (xi[..., 1] / 12.0) ** 2))

n, iters, beta = 1024, 414, -10.0
low = jnp.asarray((0.01, -12.0), jnp.float32); high = jnp.asarray((30.0, 0.0), jnp.float32)
key = jax.random.PRNGKey(0); key, ik = jax.random.split(key)
state, net = create_gmm_network_and_state(2, n, n, ik, prior_scale=0.1, bound_info=(low, high))
update = jax.jit(make_gmm_update(net))
sample = jax.jit(lambda s, k: net.model.sample(s, k, n))
def save(state, xi, t, m):
  return net.sample_selector.save_samples(state.model_state, state.sample_db_state, xi, t, jnp.zeros_like(xi), m)
save = jax.jit(save)
ts, tsamp = [], []
for t in range(iters + 5):
  key, ks, ku = jax.random.split(key, 3)
  t0 = time.perf_counter()
  xi, mapping = sample(state.model_state.gmm_state, ks); xi.block_until_ready()
  t1 = time.perf_counter()
  db = save(state, xi, beta * target(xi), mapping)
  state = update(state._replace(sample_db_state=db), ku)
  jax.block_until_ready(state)
  t2 = time.perf_counter()
  if t >= 5:
    tsamp.append(t1 - t0); ts.append(t2 - t1)
print(json.dumps({"impl": "jax", "device": str(jax.devices()[0]), "update_ms_median": 1e3*np.median(ts), "update_ms_mean": 1e3*np.mean(ts), "update_ms_p90": 1e3*np.percentile(ts,90), "sample_ms_median": 1e3*np.median(tsamp), "total_s": sum(ts)+sum(tsamp)}))
