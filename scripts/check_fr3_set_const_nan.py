"""Phase 2 set_const check: do FR3 rollouts stay finite without set_const after a mass change?

Box mass 0.5-6x x pad friction {0.5, 1, 1.25}, 600 worlds, 100 random-action steps; prints
the number of worlds whose actor observation became non-finite, per mass.

  .venv/bin/python scripts/check_fr3_set_const_nan.py jax_compat|consistent
"""
import sys, torch
import mjlab.tasks  # noqa
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from rsdr_mjwarp.attach.adapters.fr3 import Fr3DynamicsAdapter
from rsdr_mjwarp.attach.terms import RsdrEnvState
from rsdr_mjwarp.tasks.fr3 import fr3_pick_cube_ref_env_cfg
from rsdr_mjwarp.attach.terms import derived_fields
mode = sys.argv[1]; N = 600
ad = Fr3DynamicsAdapter(); cfg = fr3_pick_cube_ref_env_cfg(adapter=ad, gripper="integrated", squash=True)
cfg.scene.num_envs = N
env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device="cuda:0")); u = env.unwrapped
u.rsdr = RsdrEnvState(u, ad, mode)
print("names", ad.domain.names if hasattr(ad.domain, "names") else None, "set_const groups", ad.set_const_groups, "derived", list(derived_fields(ad.set_const_groups)))
masses = torch.tensor([0.5, 1, 2, 3, 4, 5, 6.0], device="cuda:0")
fr = torch.tensor([0.5, 1.0, 1.25], device="cuda:0")
xi = torch.ones(N, 4, device="cuda:0")
k = torch.arange(N, device="cuda:0")
xi[:, 0] = masses[k % 7]; xi[:, 1] = fr[(k // 7) % 3]
u.rsdr.apply_now(u, xi, k)
obs, _ = env.reset()
bad = torch.zeros(N, dtype=torch.bool, device="cuda:0")
g = torch.Generator(device="cuda:0").manual_seed(0)
for t in range(100):
  obs, r, d, _ = env.step(torch.randn(N, env.num_actions, device="cuda:0", generator=g))
  bad |= ~torch.isfinite(obs["actor"]).all(-1)
for m in masses.tolist():
  sel = xi[:, 0] == m
  print(mode, f"mass {m}: nonfinite {int(bad[sel].sum())}/{int(sel.sum())}")
