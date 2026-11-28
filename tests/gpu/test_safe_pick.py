"""Phase 3 SafePickCube env: cost extras, drop detection."""

import pytest
import torch

DEVICE = "cuda:0"
N = 8


@pytest.fixture(scope="module")
def env():
  import mjlab.tasks  # noqa: F401
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import RslRlVecEnvWrapper

  from rsdr_mjwarp.attach.adapters.fr3 import Fr3DynamicsAdapter
  from rsdr_mjwarp.attach.terms import RsdrEnvState
  from rsdr_mjwarp.tasks.fr3_safe import fr3_safe_pick_env_cfg

  adapter = Fr3DynamicsAdapter()
  cfg = fr3_safe_pick_env_cfg(adapter=adapter)
  cfg.scene.num_envs = N
  e = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=DEVICE))
  e.unwrapped.rsdr = RsdrEnvState(e.unwrapped, adapter, "consistent")
  yield e
  e.close()


def test_costs_in_extras_and_zero_at_rest(env):
  env.reset()
  total = None
  for _ in range(50):
    _, _, _, extras = env.step(torch.zeros(N, env.num_actions, device=DEVICE))
    assert extras["cost"].shape == (N, 2)
    assert tuple(extras["cost_names"]) == ("drop", "table_force")
    total = extras["cost"] if total is None else total + extras["cost"]
  assert float(total.sum()) == 0.0  # home pose above the table, cube resting


def test_drop_fires_for_a_falling_cube(env):
  env.reset()
  u = env.unwrapped
  cube = u.scene["cube"]
  pose = torch.cat([cube.data.root_link_pos_w, cube.data.root_link_quat_w], -1).clone()
  pose[:, 2] += 0.25  # 25 cm above its resting height, away from the gripper
  cube.write_root_link_pose_to_sim(pose)
  cube.write_root_link_velocity_to_sim(torch.zeros(N, 6, device=DEVICE))
  drop = torch.zeros(N, device=DEVICE)
  for _ in range(25):
    _, _, _, extras = env.step(torch.zeros(N, env.num_actions, device=DEVICE))
    drop += extras["cost"][:, 0]
  # Free fall from 25 cm: v > 0.25 m/s after ~25 ms, lands after ~0.23 s (~11 steps at 50 Hz).
  assert bool((drop >= 5).all()), drop
  assert bool((drop <= 15).all()), drop


def test_grip_force_zero_when_open(env):
  from mjlab.managers.reward_manager import RewardTermCfg

  from rsdr_mjwarp.tasks.fr3_safe import GripForceCost

  env.reset()
  for _ in range(10):
    env.step(torch.zeros(N, env.num_actions, device=DEVICE))
  term = GripForceCost(RewardTermCfg(func=GripForceCost, weight=1.0), env.unwrapped)
  assert float(term.force().max()) < 0.5  # fingers open at home, nothing squeezed
