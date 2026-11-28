"""Phase 3 SafeReach env: DR groups, cost extras, keep-out geometry."""

import pytest
import torch

DEVICE = "cuda:0"


@pytest.fixture(scope="module")
def env():
  import mjlab.tasks  # noqa: F401
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import RslRlVecEnvWrapper

  from rsdr_mjwarp.attach.adapters.fr3 import Fr3SafeReachAdapter
  from rsdr_mjwarp.attach.terms import RsdrEnvState
  from rsdr_mjwarp.tasks.fr3_safe import fr3_safe_reach_env_cfg

  adapter = Fr3SafeReachAdapter()
  cfg = fr3_safe_reach_env_cfg(adapter=adapter)
  cfg.scene.num_envs = 8
  e = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=DEVICE))
  e.unwrapped.rsdr = RsdrEnvState(e.unwrapped, adapter, "consistent")
  yield e, adapter
  e.close()


def test_payload_and_kp_readback_and_set_const(env):
  e, adapter = env
  u = e.unwrapped
  ids = torch.arange(8, device=DEVICE)
  xi = torch.stack([torch.linspace(0.0, 3.0, 8), torch.linspace(0.3, 1.0, 8)], -1).to(DEVICE)
  n0 = u.rsdr.num_set_const
  u.rsdr.apply_now(u, xi, ids)
  assert torch.allclose(adapter.read(u), xi, atol=1e-5)
  hand = adapter.ids(u)["payload_mass"]
  base = u.sim.get_default_field("body_mass")[hand]
  assert torch.allclose(u.sim.model.body_mass[:, hand].squeeze(-1), base + xi[:, 0], atol=1e-5)
  assert u.rsdr.num_set_const == n0 + 1  # payload is slow
  xi2 = xi.clone()
  xi2[:, 1] = 0.5
  u.rsdr.apply_now(u, xi2, ids)  # kp only: fast, no set_const
  assert u.rsdr.num_set_const == n0 + 1


def test_costs_in_extras_and_zero_at_home(env):
  e, _ = env
  e.reset()
  total = None
  for _ in range(50):
    _, _, _, extras = e.step(torch.zeros(8, e.num_actions, device=DEVICE))
    assert extras["cost"].shape == (8, 2)
    assert tuple(extras["cost_names"]) == ("keepout", "joint_limit")
    total = extras["cost"] if total is None else total + extras["cost"]
  assert float(total.sum()) == 0.0  # home pose is far from the pillar and the limits


def test_box_distance():
  from rsdr_mjwarp.tasks.fr3_safe import _box_distance

  lo, hi = torch.zeros(3), torch.ones(3)
  p = torch.tensor([[0.5, 0.5, 0.5], [2.0, 0.5, 0.5], [2.0, 2.0, 0.5]])
  assert torch.allclose(_box_distance(p, lo, hi), torch.tensor([0.0, 1.0, 2.0**0.5]))
