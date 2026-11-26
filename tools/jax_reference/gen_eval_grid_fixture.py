"""Evaluation grid from the reference (make_2d_dynamics_grid) for the Cartpole dr_range.

  JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1 /home/sonic/anaconda3/envs/rsdr-env/bin/python \
    tools/jax_reference/gen_eval_grid_fixture.py --ref-repo <ref> --out tests/fixtures/eval/grid_cartpole.npz
"""

import argparse
import os
import sys

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--ref-repo", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()
sys.path.insert(0, os.path.abspath(args.ref_repo))
from learning.agents.sampler_ppo.evaluation import make_2d_dynamics_grid  # noqa: E402

low, high = np.array([0.01, -12.0], np.float32), np.array([30.0, 0.0], np.float32)
out = {}
for n in (64 * 64, 128 * 128):
  _, _, grid = make_2d_dynamics_grid(n, low, high)
  out[f"grid_{n}"] = np.asarray(grid)
np.savez_compressed(args.out, low=low, high=high, **out)
print({k: v.shape for k, v in out.items()})
