"""FR3 + Franka Hand DR adapter (work order 6.4 completion criteria)."""

import mujoco
import numpy as np
import pytest
import torch

pytestmark = pytest.mark.gpu
DEVICE = "cuda:0"
LINKS = tuple(f"fr3_link{i}" for i in range(1, 8)) + ("hand", "left_finger", "right_finger")


def _env(num_envs=4, adapter=None, task="Rsdr-FR3-PickCube"):
  import mjlab.tasks  # noqa: F401
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import RslRlVecEnvWrapper

  from rsdr_mjwarp.attach.adapters.fr3 import Fr3DynamicsAdapter
  from rsdr_mjwarp.tasks.fr3 import fr3_pick_cube_env_cfg

  adapter = adapter or Fr3DynamicsAdapter()
  cfg = fr3_pick_cube_env_cfg(adapter=adapter)
  cfg.scene.num_envs = num_envs
  return RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=DEVICE)), adapter


def _state(env, adapter, mode="consistent"):
  from rsdr_mjwarp.attach.terms import RsdrEnvState

  u = env.unwrapped
  u.rsdr = RsdrEnvState(u, adapter, mode)
  return u.rsdr


def _global(env, kind: str, name: str) -> int:
  """Independent name lookup in the compiled MuJoCo model (mjlab prefixes entity names)."""
  m = env.unwrapped.sim.mj_model
  return getattr(m, kind)(f"robot/{name}").id


def _random_xi(adapter, n, seed=0):
  g = torch.Generator().manual_seed(seed)
  low, high, _ = adapter.domain.tensors("cpu")
  return (low + torch.rand(n, adapter.domain.dim, generator=g) * (high - low)).to(DEVICE)


def test_readback_equals_applied_and_nominal_at_start():
  env, adapter = _env()
  try:
    state = _state(env, adapter)
    u = env.unwrapped
    nominal = torch.tensor(adapter.domain.nominal, device=DEVICE)
    torch.testing.assert_close(adapter.read(u), nominal.expand(4, -1), rtol=1e-6, atol=1e-6)
    xi = _random_xi(adapter, 4)
    state.apply_now(u, xi, torch.arange(4, device=DEVICE))
    torch.testing.assert_close(adapter.read(u), xi, rtol=1e-6, atol=1e-6)
  finally:
    env.close()


def test_one_world_changes_and_others_keep_nominal_dynamics():
  env, adapter = _env(num_envs=3)
  try:
    state = _state(env, adapter)
    u = env.unwrapped
    m = u.sim.model
    cube = int(adapter.ids(u)["cube_mass_scale"][0])
    mass0 = float(m.body_mass[1, cube])
    xi = torch.tensor([[6.0, 1.25, 1.1, 0.9]], device=DEVICE)
    state.apply_now(u, xi, torch.tensor([0], device=DEVICE))
    assert float(m.body_mass[0, cube]) == pytest.approx(6.0 * mass0)
    assert float(m.body_mass[1, cube]) == pytest.approx(mass0)
    assert float(m.body_mass[2, cube]) == pytest.approx(mass0)
    # Same actions in every world: world 0 (kp x0.9, damping x1.1) moves differently,
    # worlds 1 and 2 (nominal) identically.
    env.reset()
    torch.manual_seed(0)
    a = torch.randn(1, env.num_actions, device=DEVICE).expand(3, -1) * 0.5
    for _ in range(40):
      env.step(a)
    q = u.scene["robot"].data.joint_pos[:, :7]
    assert torch.allclose(q[1], q[2], atol=1e-5)
    assert (q[0] - q[1]).abs().max() > 1e-4
  finally:
    env.close()


def test_both_pads_get_the_friction_and_nothing_else_changes():
  env, adapter = _env(num_envs=2)
  try:
    state = _state(env, adapter)
    u = env.unwrapped
    before = u.sim.model.geom_friction.clone()
    xi = torch.tensor([[1.0, 0.7, 1.0, 1.0]], device=DEVICE)
    state.apply_now(u, xi, torch.tensor([1], device=DEVICE))
    after = u.sim.model.geom_friction
    pads = [_global(env, "geom", f"{side}_pad{i}") for side in ("left", "right") for i in range(1, 6)]
    assert np.allclose(after[1, pads, 0].cpu().numpy(), 0.7)
    others = torch.ones(after.shape[1], dtype=torch.bool)
    others[pads] = False
    assert torch.equal(after[1, others], before[1, others])
    assert torch.equal(after[1, pads, 1:], before[1, pads, 1:])  # torsional/rolling unchanged
    assert torch.equal(after[0], before[0])
  finally:
    env.close()


def test_link_masses_land_on_the_named_bodies():
  """Regression test for the reference's mass.at[:11] bug (link i got link i+1's mass)."""
  from rsdr_mjwarp.attach.adapters.fr3 import LINK_MASS_PREFIX, Fr3DynamicsAdapter

  adapter = Fr3DynamicsAdapter(groups=("cube_mass_scale",) + tuple(LINK_MASS_PREFIX + b for b in LINKS))
  env, adapter = _env(num_envs=2, adapter=adapter)
  try:
    state = _state(env, adapter)
    u = env.unwrapped
    mj = u.sim.mj_model
    default = u.sim.get_default_field("body_mass").cpu().numpy()
    scales = 1.0 + 0.01 * np.arange(1, len(LINKS) + 1)  # distinct per body
    xi = torch.tensor([[1.0, *scales]], device=DEVICE, dtype=torch.float32)
    state.apply_now(u, xi, torch.tensor([0], device=DEVICE))
    mass = u.sim.model.body_mass[0].cpu().numpy()
    for body, s in zip(LINKS, scales, strict=True):
      i = _global(env, "body", body)
      assert mass[i] == pytest.approx(default[i] * s, rel=1e-6), body
    # Nominal masses from the MJCF (not those of the neighbouring body).
    assert mass[_global(env, "body", "hand")] == pytest.approx(0.73 * scales[LINKS.index("hand")], rel=1e-5)
    assert mass[_global(env, "body", "fr3_link1")] == pytest.approx(2.92747 * scales[0], rel=1e-5)
    world_and_base = [0, _global(env, "body", "base"), _global(env, "body", "fr3_link0")]
    assert np.allclose(mass[world_and_base], default[world_and_base])
    assert mj.nbody == len(default)
  finally:
    env.close()


def test_reset_applies_pending_xi_and_auto_reset_keeps_it():
  env, adapter = _env(num_envs=4)
  try:
    state = _state(env, adapter)
    u = env.unwrapped
    xi = _random_xi(adapter, 2, seed=1)
    ids = torch.tensor([1, 3], device=DEVICE)
    state.set_pending(xi, ids)
    before = adapter.read(u).clone()
    u.reset(env_ids=ids)  # the reset term applies the pending xi
    after = adapter.read(u)
    torch.testing.assert_close(after[ids], xi, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(after[[0, 2]], before[[0, 2]])
    assert not bool(state.pending.any())
    # Episode ends by time-out; nothing pending, so xi is kept across the auto-reset.
    a = torch.zeros(4, env.num_actions, device=DEVICE)
    for _ in range(int(env.max_episode_length) + 2):
      env.step(a)
    torch.testing.assert_close(adapter.read(u), after)
  finally:
    env.close()


def test_set_const_runs_only_for_mass_and_matches_mujoco_c():
  env, adapter = _env(num_envs=2)
  try:
    state = _state(env, adapter, "consistent")
    u = env.unwrapped
    ids = torch.tensor([0], device=DEVICE)
    n0 = state.num_set_const
    state.apply_now(u, torch.tensor([[1.0, 0.6, 1.05, 0.95]], device=DEVICE), ids)  # fast only
    assert state.num_set_const == n0
    state.apply_now(u, torch.tensor([[4.0, 0.6, 1.05, 0.95]], device=DEVICE), ids)  # cube mass
    assert state.num_set_const == n0 + 1

    # MuJoCo C on the same model with the same cube mass/inertia.
    mj = u.sim.mj_model
    model = mj.__copy__()
    cube = int(adapter.ids(u)["cube_mass_scale"][0])
    model.body_mass[cube] = float(u.sim.model.body_mass[0, cube])
    model.body_inertia[cube] = u.sim.model.body_inertia[0, cube].cpu().numpy()
    data = mujoco.MjData(model)
    mujoco.mj_setConst(model, data)
    m = u.sim.model
    np.testing.assert_allclose(m.body_subtreemass[0].cpu().numpy(), model.body_subtreemass, rtol=1e-5)
    np.testing.assert_allclose(m.dof_invweight0[0].cpu().numpy(), model.dof_invweight0, rtol=1e-4, atol=1e-6)
    # World 1 (nominal) keeps the compiled constants.
    np.testing.assert_allclose(m.body_subtreemass[1].cpu().numpy(), mj.body_subtreemass, rtol=1e-6)
  finally:
    env.close()


def test_jax_compat_mode_never_runs_set_const():
  env, adapter = _env(num_envs=2)
  try:
    state = _state(env, adapter, "jax_compat")
    u = env.unwrapped
    state.apply_now(u, torch.tensor([[4.0, 0.6, 1.05, 0.95]], device=DEVICE), torch.tensor([0], device=DEVICE))
    assert state.num_set_const == 0
    mj = u.sim.mj_model
    np.testing.assert_allclose(u.sim.model.body_subtreemass[0].cpu().numpy(), mj.body_subtreemass, rtol=1e-6)
  finally:
    env.close()


@pytest.mark.parametrize("target_z, expected", [(0.02, 1.0), (0.4, 0.0)])
def test_evaluation_success_rate(target_z, expected):
  from rsdr_mjwarp.attach.adapters.fr3 import Fr3DynamicsAdapter
  from rsdr_mjwarp.evaluation.evaluator import GridEvaluator
  from rsdr_mjwarp.evaluation.metrics import sobol_points
  from rsdr_mjwarp.tasks.fr3 import fr3_pick_cube_env_cfg

  cfg = fr3_pick_cube_env_cfg(adapter=Fr3DynamicsAdapter())
  cfg.episode_length_s = 0.4  # 20 steps
  cmd = cfg.commands["lift_height"]
  cmd.object_pose_range.x = cmd.target_position_range.x = (0.5, 0.5)
  cmd.object_pose_range.y = cmd.target_position_range.y = (0.0, 0.0)
  cmd.object_pose_range.z = (0.02, 0.02)
  cmd.target_position_range.z = (target_z, target_z)
  adapter = Fr3DynamicsAdapter()
  pts = sobol_points(8, adapter.domain.low, adapter.domain.high)
  ev = GridEvaluator(cfg, adapter, "consistent", 0, 2, 0, DEVICE, seed_batch=2, points=pts, success_command="lift_height")
  try:
    returns, stats = ev.evaluate(lambda obs: torch.zeros(obs["actor"].shape[0], 8, device=DEVICE))
  finally:
    ev.close()
  assert ev.last_success.shape == returns.shape == (2, 8)
  assert np.all(ev.last_success == expected)
  assert stats["success_mean"] == expected and stats["success_min"] == expected


def test_train_cli_keeps_the_task_adapters():
  """mjlab's train CLI rebuilds cfg objects from constructor defaults (tyro)."""
  import mjlab
  import mjlab.tasks  # noqa: F401
  import tyro
  from mjlab.scripts.train import TrainConfig

  for task, names in (
    ("Rsdr-FR3-Reach", ("joint_damping_scale", "actuator_kp_scale")),
    ("Rsdr-FR3-PickCube", ("cube_mass_scale", "pad_friction", "joint_damping_scale", "actuator_kp_scale")),
    ("Rsdr-Cartpole-Swingup-Parity", ("pole_mass_scale", "gravity_z")),
  ):
    args = tyro.cli(TrainConfig, args=[], default=TrainConfig.from_task(task), config=mjlab.TYRO_FLAGS)
    for term in (args.env.observations["critic"].terms["rsdr_dynamics"], args.env.events["rsdr_startup"]):
      assert term.params["adapter"].domain.names == names, task
