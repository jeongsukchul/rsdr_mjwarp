"""GMMVI update time of the PyTorch port: .venv/bin/python scripts/bench_gmmvi.py cpu|cuda:0. Pair: tools/jax_reference/bench_gmmvi_jax.py."""
import sys, time, json, numpy as np, torch
from rsdr_mjwarp.samplers.gmmvi.sampler import GMMVI, GMMVIConfig
dev = sys.argv[1]
n, iters, beta = 1024, 414, -10.0
def target(xi):
  return 0.05 + 0.9 * torch.exp(-1.5 * ((xi[..., 0] / 30.0) ** 2 + (xi[..., 1] / 12.0) ** 2))
g = GMMVI(torch.tensor([0.01, -12.0]), torch.tensor([30.0, 0.0]), GMMVIConfig(prior_scale=0.1, device=dev), seed=0)
sync = (lambda: torch.cuda.synchronize()) if dev.startswith("cuda") else (lambda: None)
ts, tsamp = [], []
for t in range(iters + 5):
  sync(); t0 = time.perf_counter()
  xi, mapping = g.sample(n); sync()
  t1 = time.perf_counter()
  g.update(xi, beta * target(xi), mapping); sync()
  t2 = time.perf_counter()
  if t >= 5:
    tsamp.append(t1 - t0); ts.append(t2 - t1)
print(json.dumps({"impl": "torch", "device": dev, "threads": torch.get_num_threads(), "update_ms_median": 1e3*np.median(ts), "update_ms_mean": 1e3*np.mean(ts), "update_ms_p90": 1e3*np.percentile(ts,90), "sample_ms_median": 1e3*np.median(tsamp), "total_s": sum(ts)+sum(tsamp)}))
