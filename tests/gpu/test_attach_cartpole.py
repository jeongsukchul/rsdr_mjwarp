"""RSDR attachment on the mjlab Cartpole: cfg alignment, per-world DR, readback, gravity,
set_const modes, and xi handling across resets."""

import copy
import math

import mujoco
import numpy as np
import pytest
import torch

pytestmark = pytest.mark.gpu
DEVICE = "cuda:0"


def _make_env(num_envs=4, parity=True):
  from mjlab.envs import ManagerBasedRlEnv

  from rsdr_mjwarp.tasks.cartpole import rsdr_cartpole_parity_env_cfg, rsdr_cartpole_swingup_env_cfg

  cfg = rsdr_cartpole_parity_env_cfg() if parity else rsdr_cartpole_swingup_env_cfg()
  cfg.scene.num_envs = num_envs
  return ManagerBasedRlEnv(cfg=cfg, device=DEVICE)


@pytest.fixture(scope="module")
def env():
  e = _make_env()
  yield e
  e.close()


def _state(env, mode="jax_compat"):
  from rsdr_mjwarp.attach.adapters.cartpole import CartpoleDynamicsAdapter
  from rsdr_mjwarp.attach.terms import RsdrEnvState

  env.rsdr = RsdrEnvState(env, CartpoleDynamicsAdapter(), mode)
  return env.rsdr


def _nominal(env):
  return torch.tensor([[1.0, -9.81]], device=DEVICE).repeat(env.num_envs, 1)


def _all(env):
  return torch.arange(env.num_envs, device=DEVICE)


def test_original_task_and_rsl_rl_untouched():
  import mjlab.tasks  # noqa: F401  (registers mjlab's own tasks)
  from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
  from rsl_rl.algorithms import PPO
  from rsl_rl.runners import OnPolicyRunner

  before = (repr(load_env_cfg("Mjlab-Cartpole-Swingup")), repr(load_rl_cfg("Mjlab-Cartpole-Swingup")))
  from rsdr_mjwarp.tasks import cartpole as rsdr_cartpole

  rsdr_cartpole.rsdr_cartpole_parity_env_cfg()
  rsdr_cartpole.rsdr_cartpole_swingup_env_cfg()
  rsdr_cartpole.rsdr_cartpole_parity_runner_cfg()
  after = (repr(load_env_cfg("Mjlab-Cartpole-Swingup")), repr(load_rl_cfg("Mjlab-Cartpole-Swingup")))
  assert before == after
  assert PPO.update.__module__.startswith("rsl_rl.") and OnPolicyRunner.learn.__module__.startswith("rsl_rl.")


def test_parity_cfg_alignment(env):
  m = env.sim.mj_model
  assert env.step_dt == pytest.approx(0.01) and env.physics_dt == pytest.approx(0.01)
  assert env.max_episode_length == 1000
  assert m.opt.integrator == mujoco.mjtIntegrator.mjINT_EULER
  assert m.opt.iterations == 1 and m.opt.ls_iterations == 4
  assert m.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_CONTACT
  assert m.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_EULERDAMP
  assert not env.cfg.scale_rewards_by_dt
  obs, _ = env.reset()
  assert obs["actor"].shape == (env.num_envs, 11)  # x, cos, sin, 4 x (cart vel, pole vel)
  assert obs["critic"].shape == (env.num_envs, 16)  # actor + pole mass, inertia(3), gravity z
  from rsdr_mjwarp.attach.adapters.cartpole import CartpoleDynamicsAdapter

  a = CartpoleDynamicsAdapter()
  a.read(env)
  assert m.body(a.pole_body_id).name.endswith("pole_1")
  assert float(m.body_mass[a.pole_body_id]) == pytest.approx(0.1)


def test_solver_iteration_print_disabled_on_parity_task(env):
  from mujoco_warp import OverflowType

  assert not env.sim.wp_model.opt.warn_overflow & OverflowType.ITERATIONS
  assert env.sim.wp_model.opt.warn_overflow & OverflowType.NEFC  # other warnings stay on


def test_fields_expanded_per_world(env):
  n = env.num_envs
  assert env.sim.wp_model.body_mass.shape[0] == n
  assert env.sim.wp_model.body_inertia.shape[0] == n
  assert env.sim.wp_model.opt.gravity.shape[0] == n
  for derived in ("dof_invweight0", "body_invweight0", "body_subtreemass", "actuator_acc0"):
    assert getattr(env.sim.wp_model, derived).shape[0] == n, derived


def test_per_world_dr_readback_and_dynamics(env):
  state = _state(env)
  ids = _all(env)
  state.apply_now(env, _nominal(env), ids)
  env.reset()
  xi0 = torch.tensor([[30.0, -12.0]], device=DEVICE)
  state.apply_now(env, xi0, ids[:1])
  read = state.adapter.read(env)
  torch.testing.assert_close(read[0], xi0[0])
  torch.testing.assert_close(read[1:], _nominal(env)[1:])
  torch.testing.assert_close(state.active_xi, read)
  pole = state.adapter.pole_body_id
  assert float(env.sim.model.body_mass[0, pole]) == pytest.approx(3.0)
  assert float(env.sim.model.body_mass[1, pole]) == pytest.approx(0.1)

  asset = env.scene["cartpole"]
  q = torch.tensor([[0.0, 0.3]], device=DEVICE).repeat(env.num_envs, 1)
  asset.write_joint_state_to_sim(q, torch.zeros_like(q))
  zero = torch.zeros(env.num_envs, 1, device=DEVICE)
  for _ in range(20):
    obs, *_ = env.step(zero)
  pos = asset.data.joint_pos
  assert not torch.allclose(pos[0], pos[1])  # world 0 has its own dynamics
  torch.testing.assert_close(pos[1], pos[2])  # identical nominal worlds stay identical
  # Critic observation carries the readback values: mass, inertia(3), gravity z.
  priv = obs["critic"][:, -5:]
  torch.testing.assert_close(priv[0, 0], torch.tensor(3.0, device=DEVICE))
  torch.testing.assert_close(priv[0, 4], torch.tensor(-12.0, device=DEVICE))
  torch.testing.assert_close(priv[1, 4], torch.tensor(-9.81, device=DEVICE))


def test_gravity_is_per_world_in_captured_graph(env):
  state = _state(env)
  ids = _all(env)
  g = torch.tensor([0.0, -6.0, -12.0, -9.81], device=DEVICE)
  state.apply_now(env, torch.stack([torch.ones(4, device=DEVICE), g], -1), ids)
  env.reset()
  asset = env.scene["cartpole"]
  q = torch.tensor([[0.0, math.pi / 2]], device=DEVICE).repeat(4, 1)  # pole horizontal, at rest
  asset.write_joint_state_to_sim(q, torch.zeros_like(q))
  env.step(torch.zeros(4, 1, device=DEVICE))
  hinge_vel = asset.data.joint_vel[:, 1]
  assert abs(float(hinge_vel[0])) < 1e-6  # no gravity, no motion
  assert float(hinge_vel[2]) / float(hinge_vel[1]) == pytest.approx(2.0, rel=1e-3)  # linear in g


_DERIVED = ("dof_invweight0", "body_invweight0", "body_subtreemass", "actuator_acc0")


def _cpu_set_const(mj_model, pole, scale):
  m = copy.deepcopy(mj_model)
  m.body_mass[pole] *= scale
  m.body_inertia[pole] *= scale
  mujoco.mj_setConst(m, mujoco.MjData(m))
  return {f: np.asarray(getattr(m, f)).copy() for f in _DERIVED}


def _mjwarp_convention(values):
  """MJWarp set_const copies the translational body_invweight0 into an empty rotational slot."""
  biw = values["body_invweight0"].copy()
  empty_rot = (biw[:, 1] == 0) & (biw[:, 0] > 0)
  biw[empty_rot, 1] = biw[empty_rot, 0]
  return {**values, "body_invweight0": biw}


def _as(v, like):
  return torch.as_tensor(v, dtype=like.dtype, device=DEVICE).reshape(like.shape)


@pytest.mark.parametrize("mode", ["jax_compat", "consistent"])
def test_set_const_modes(mode):
  env = _make_env(num_envs=2)
  try:
    state = _state(env, mode)
    pole = state.adapter.pole_body_id
    compiled = {f: np.asarray(getattr(env.sim.mj_model, f)).copy() for f in _DERIVED}
    state.apply_now(env, torch.tensor([[30.0, -9.81]], device=DEVICE), torch.tensor([0], device=DEVICE))
    world0 = {f: getattr(env.sim.model, f)[0].clone() for f in _DERIVED}
    world1 = {f: getattr(env.sim.model, f)[1].clone() for f in _DERIVED}
    if mode == "jax_compat":
      # Like the JAX reference: compiled constants everywhere, nothing recomputed.
      assert state.num_set_const == 0
      for f in _DERIVED:
        torch.testing.assert_close(world0[f], _as(compiled[f], world0[f]))
        torch.testing.assert_close(world1[f], _as(compiled[f], world1[f]))
      return
    assert state.num_set_const == 1
    scaled = _mjwarp_convention(_cpu_set_const(env.sim.mj_model, pole, 30.0))
    nominal = _mjwarp_convention(_cpu_set_const(env.sim.mj_model, pole, 1.0))
    for f in _DERIVED:
      torch.testing.assert_close(world0[f], _as(scaled[f], world0[f]), rtol=1e-4, atol=1e-6)
      torch.testing.assert_close(world1[f], _as(nominal[f], world1[f]), rtol=1e-4, atol=1e-6)
  finally:
    env.close()


def test_pending_xi_applied_only_at_that_envs_reset(env):
  state = _state(env)
  ids = _all(env)
  state.apply_now(env, _nominal(env), ids)
  env.reset()
  new = torch.tensor([[20.0, -2.0]], device=DEVICE)
  state.set_pending(new, ids[1:2])
  zero = torch.zeros(env.num_envs, 1, device=DEVICE)
  env.step(zero)
  torch.testing.assert_close(state.adapter.read(env), _nominal(env))  # not applied mid-episode
  env.episode_length_buf[1] = env.max_episode_length - 1
  obs, _, _, truncated, _ = env.step(zero)
  assert bool(truncated[1]) and not bool(truncated[0])
  read = state.adapter.read(env)
  torch.testing.assert_close(read[1], new[0])
  torch.testing.assert_close(read[[0, 2, 3]], _nominal(env)[[0, 2, 3]])
  assert not bool(state.pending.any())
  # The first observation of the new episode already shows the new dynamics.
  torch.testing.assert_close(obs["critic"][1, -1], torch.tensor(-2.0, device=DEVICE))


def test_auto_reset_keeps_active_xi(env):
  state = _state(env)
  ids = _all(env)
  xi = torch.tensor([[0.5, -3.0], [2.0, -6.0], [10.0, -9.0], [25.0, -11.0]], device=DEVICE)
  state.apply_now(env, xi, ids)
  env.reset()
  env.episode_length_buf[:] = env.max_episode_length - 1
  _, _, _, truncated, _ = env.step(torch.zeros(env.num_envs, 1, device=DEVICE))
  assert bool(truncated.all())
  torch.testing.assert_close(state.adapter.read(env), xi)
