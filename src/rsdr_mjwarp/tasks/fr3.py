"""FR3 + Franka Hand tasks built from mjlab's lift-cube cfg (mjlab is not modified).

Rsdr-FR3-PickCube   the reference task (playground PandaPickCube, as used by the JAX RSDR
                    code) on FR3: integrated joint-position actions ``ctrl <- clip(ctrl +
                    0.04 a)``, its four reward terms and weights, 300-step episodes, cube
                    out-of-bounds termination. Scene, lifting command and success metric
                    come from mjlab's lift-cube cfg.
Rsdr-FR3-PickCube-MjlabReward
                    mjlab ``make_lift_cube_env_cfg`` as is (staged reach/lift reward,
                    absolute joint-position action) with the FR3 entity. Its 3000-iteration
                    runs never grasped the cube (docs/reports/phase2_fr3.md), kept for record.
Rsdr-FR3-Reach      same scene without the cube; the grasp site tracks a target position.

xi is drawn per episode (pending xi applied by the reset term). Episodes end on time-out
only, so all envs reset together and the cube-mass write (set_const ALL) runs once per
episode boundary instead of on almost every step (work order 6.3); see
``docs/reports/phase2_fr3.md``. ``terminate_on_ground_contact=True`` restores mjlab's
ee-ground termination for the reset-frequency benchmark.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import mujoco
import torch
from mjlab.entity import EntityCfg
from mjlab.actuator.actuator import TransmissionType
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.envs.mdp.actions.actions import BaseAction, BaseActionCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.manipulation.config.yam.env_cfgs import get_cube_spec
from mjlab.tasks.manipulation.config.yam.rl_cfg import yam_lift_cube_ppo_runner_cfg
from mjlab.tasks.manipulation.lift_cube_env_cfg import make_lift_cube_env_cfg
from mjlab.utils.lab_api.math import matrix_from_quat, quat_apply, quat_inv, sample_uniform

from rsdr_mjwarp.assets.fr3_hand import ACTION_SCALE, ARM_JOINTS, FINGER_OPEN, GRASP_SITE, get_fr3_hand_cfg
from rsdr_mjwarp.attach.adapters.fr3 import Fr3DynamicsAdapter, Fr3ReachAdapter
from rsdr_mjwarp.attach.terms import attach_rsdr
from rsdr_mjwarp.rl.config import RsdrCfg, RsdrRunnerCfg

# Cube: 4 cm, 0.1 kg (the reference box is 4 x 4 x 6 cm at density 1000 = 0.096 kg).
CUBE_SIZE = 0.02
CUBE_MASS = 0.1
EPISODE_S = 10.0  # 500 policy steps at 50 Hz
CUBE_YAW_RANGE = (0.0, 0.0)


def _workspace(cfg) -> None:
  cmd = cfg.commands["lift_height"]
  cmd.object_pose_range.x = (0.45, 0.65)
  cmd.object_pose_range.y = (-0.15, 0.15)
  cmd.object_pose_range.z = (CUBE_SIZE, CUBE_SIZE + 0.01)
  # The reference (playground PandaPickCube) keeps the box orientation fixed; mjlab's
  # default yaw in [-pi, pi] makes the policy rotate the hand to the cube, which the
  # 3000-iteration runs never learned (scripts/check_fr3_grasp.py: a fixed-yaw grasp
  # picks only cubes whose faces happen to be aligned with the fingers).
  cmd.object_pose_range.yaw = CUBE_YAW_RANGE
  cmd.target_position_range.x = (0.45, 0.65)
  cmd.target_position_range.y = (-0.15, 0.15)
  cmd.target_position_range.z = (0.2, 0.4)
  # One cube pose and one target per episode (resampled only at reset), so the episode
  # return is the score of a single (xi, task instance) pair.
  cmd.resampling_time_range = (1e6, 1e6)


def fr3_pick_cube_env_cfg(play: bool = False, terminate_on_ground_contact: bool = False, adapter=None):
  cfg = make_lift_cube_env_cfg()
  cfg.scene.entities = {
    "robot": get_fr3_hand_cfg(),
    "cube": EntityCfg(spec_fn=lambda: get_cube_spec(cube_size=CUBE_SIZE, mass=CUBE_MASS)),
  }
  action = cfg.actions["joint_pos"]
  assert isinstance(action, JointPositionActionCfg)
  action.scale = dict(ACTION_SCALE)
  cfg.observations["actor"].terms["ee_to_cube"].params["asset_cfg"].site_names = (GRASP_SITE,)
  cfg.observations["critic"].terms["ee_to_cube"].params["asset_cfg"].site_names = (GRASP_SITE,)
  cfg.rewards["lift"].params["asset_cfg"].site_names = (GRASP_SITE,)
  # Fingertip friction is an RSDR parameter here, not an mjlab startup randomization.
  for name in ("fingertip_friction_slide", "fingertip_friction_spin", "fingertip_friction_roll"):
    cfg.events.pop(name)
  for sensor in cfg.scene.sensors:
    if sensor.name == "ee_ground_collision":
      assert isinstance(sensor, ContactSensorCfg)
      sensor.primary.pattern = "hand"
  if not terminate_on_ground_contact:
    cfg.terminations.pop("ee_ground_collision")
  _workspace(cfg)
  cfg.viewer.body_name = "hand"
  cfg.sim.nconmax = 96
  cfg.episode_length_s = EPISODE_S
  cfg.scene.num_envs = 1 if play else 4096
  if play:
    cfg.observations["actor"].enable_corruption = False
    cfg.curriculum = {}
  return attach_rsdr(cfg, adapter or Fr3DynamicsAdapter())


# Reference-style pick (playground PandaPickCube semantics, FR3 + Franka Hand).

REF_ACTION_SCALE = 0.04  # reference ``action_scale``: ctrl change per policy step
REF_EPISODE_STEPS = 300
REF_REWARD_WEIGHTS = {"gripper_box": 0.4, "box_target": 0.8, "no_floor_collision": 0.025, "robot_target_qpos": 0.03}
REF_REWARD_MAX = sum(REF_REWARD_WEIGHTS.values())  # 1.255 per step
# Reference box (xmls/mjx_single_cube.xml): 4 x 4 x 6 cm at density 1000 (0.096 kg),
# friction (1, 0.03, 0.003), solref (0.01, 1), resting at z = 0.03. Its center starts in
# (0.5, 0) +- 0.2 and the target in that +- 0.2 at z 0.2-0.4 above the start.
REF_BOX_HALF = (0.02, 0.02, 0.03)
REF_BOX_MASS = 0.096


def get_ref_box_spec() -> mujoco.MjSpec:
  spec = mujoco.MjSpec()
  body = spec.worldbody.add_body(name="cube")  # the adapter and mjlab terms use "cube"
  body.add_freejoint(name="cube_joint")
  body.add_geom(
    name="cube_geom",
    type=mujoco.mjtGeom.mjGEOM_BOX,
    size=REF_BOX_HALF,
    mass=REF_BOX_MASS,
    friction=(1.0, 0.03, 0.003),
    solref=(0.01, 1.0),
    condim=3,
    rgba=(0.2, 0.8, 0.2, 1.0),
  )
  return spec


def _ref_workspace(cfg) -> None:
  cmd = cfg.commands["lift_height"]
  z0 = REF_BOX_HALF[2]
  cmd.object_pose_range.x = (0.3, 0.7)
  cmd.object_pose_range.y = (-0.2, 0.2)
  cmd.object_pose_range.z = (z0, z0)
  cmd.object_pose_range.yaw = (0.0, 0.0)
  cmd.target_position_range.x = (0.3, 0.7)
  cmd.target_position_range.y = (-0.2, 0.2)
  cmd.target_position_range.z = (z0 + 0.2, z0 + 0.4)


@dataclass(kw_only=True)
class IntegratedJointPositionActionCfg(BaseActionCfg):
  """Position target integrated once per policy step: target <- clip(target + scale * a)
  within the joint range, reset to the default pose (reference ``ctrl + action * 0.04``).
  squash=True applies tanh to the raw action first (Brax postprocessing for a policy
  that outputs pre-squash values, rsdr_mjwarp.rl.distributions.TanhGaussianDistribution)."""

  squash: bool = False

  def __post_init__(self):
    self.transmission_type = TransmissionType.JOINT

  def build(self, env) -> "IntegratedJointPositionAction":
    return IntegratedJointPositionAction(self, env)


class IntegratedJointPositionAction(BaseAction):
  def __init__(self, cfg: IntegratedJointPositionActionCfg, env):
    super().__init__(cfg=cfg, env=env)
    data = self._entity.data
    self._default = data.default_joint_pos[:, self._target_ids].clone()
    limits = data.default_joint_pos_limits[:, self._target_ids]
    self._lo, self._hi = limits[..., 0].clone(), limits[..., 1].clone()
    self._target = self._default.clone()

  @property
  def target(self) -> torch.Tensor:
    return self._target

  def process_actions(self, actions: torch.Tensor):
    super().process_actions(torch.tanh(actions) if self.cfg.squash else actions)  # processed = scale * a
    self._target = torch.clamp(self._target + self._processed_actions, self._lo, self._hi)

  def apply_actions(self) -> None:
    self._entity.set_joint_position_target(self._target, joint_ids=self._target_ids)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    super().reset(env_ids)
    idx = slice(None) if env_ids is None else env_ids
    self._target[idx] = self._default[idx]


def _target_minus_qpos(env, action_name: str = "joint_pos") -> torch.Tensor:
  """Reference observation ``ctrl - qpos``: where the integrated target is."""
  term = env.action_manager.get_term(action_name)
  return term.target - env.scene["robot"].data.joint_pos[:, term.target_ids]


def _cube_rot6(env, object_name: str = "cube") -> torch.Tensor:
  """First two rows of the cube rotation matrix (reference ``xmat.ravel()[:6]``)."""
  mat = matrix_from_quat(env.scene[object_name].data.root_link_quat_w)
  return mat[:, :2, :].reshape(-1, 6)


def _grasp_site_pos(env) -> torch.Tensor:
  robot = env.scene["robot"]
  return robot.data.site_pos_w[:, robot.find_sites(GRASP_SITE)[0]].squeeze(1)


def _gripper_box(env, object_name: str = "cube") -> torch.Tensor:
  dist = torch.norm(env.scene[object_name].data.root_link_pos_w - _grasp_site_pos(env), dim=-1)
  return 1.0 - torch.tanh(5.0 * dist)


class _BoxTarget:
  """Reference ``box_target * reached_box``: bring-to-target reward, on only after the
  grasp site has once come within 1.2 cm of the cube in this episode."""

  _IDENTITY6 = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0])

  def __init__(self, cfg, env):
    self.reached = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    self._eye = self._IDENTITY6.to(env.device)

  def __call__(self, env, command_name: str, object_name: str = "cube") -> torch.Tensor:
    cube = env.scene[object_name].data.root_link_pos_w
    self.reached |= torch.norm(cube - _grasp_site_pos(env), dim=-1) < 0.012
    target = env.command_manager.get_term(command_name).target_pos
    pos_err = torch.norm(target - cube, dim=-1)
    rot_err = torch.norm(_cube_rot6(env, object_name) - self._eye, dim=-1)  # target orientation: identity
    return (1.0 - torch.tanh(5.0 * (0.9 * pos_err + 0.1 * rot_err))) * self.reached

  def reset(self, env_ids=None) -> None:
    self.reached[slice(None) if env_ids is None else env_ids] = False


def _no_floor_collision(env, sensor_name: str) -> torch.Tensor:
  found = env.scene[sensor_name].data.found
  return 1.0 - torch.any(found > 0, dim=-1).float()


def _robot_target_qpos(env) -> torch.Tensor:
  robot = env.scene["robot"]
  ids = robot.find_joints(ARM_JOINTS, preserve_order=True)[0]
  err = robot.data.joint_pos[:, ids] - robot.data.default_joint_pos[:, ids]
  return 1.0 - torch.tanh(torch.norm(err, dim=-1))


def _box_grasped(env) -> torch.Tensor:
  """1 when pads of both fingers touch the box (ManiSkill-style is_grasped)."""
  left = torch.any(env.scene["left_pads_box"].data.found > 0, dim=-1)
  right = torch.any(env.scene["right_pads_box"].data.found > 0, dim=-1)
  return (left & right).float()


def _pad_box_sensor(side: str) -> ContactSensorCfg:
  return ContactSensorCfg(
    name=f"{side}_pads_box",
    primary=ContactMatch(mode="geom", pattern=rf"{side}_pad\d", entity="robot"),
    secondary=ContactMatch(mode="body", pattern="cube", entity="cube"),
    fields=("found",),
  )


def _cube_out_of_bounds(env, object_name: str = "cube") -> torch.Tensor:
  pos = env.scene[object_name].data.root_link_pos_w - env.scene.env_origins
  return torch.any(pos.abs() > 1.0, dim=-1) | (pos[:, 2] < 0.0)


def fr3_pick_cube_ref_env_cfg(
  play: bool = False, adapter=None, gripper: str = "absolute", grasp_bonus: float = 0.0, squash: bool = False
):
  """Reference PandaPickCube task definition on the FR3 scene (see module docstring).

  gripper="absolute" (default) commands the finger opening directly, 0.02 + 0.02 a
  (a = 1 open, -1 closed), instead of integrating it like the arm. With the integrated
  gripper the target sits clipped at fully open once the policy mean is positive, and
  exploration noise no longer closes it: 3 of 3 runs held the open gripper around the
  box for 750 iterations (docs/reports/phase2_fr3.md). "integrated" is the reference.
  """
  cfg = fr3_pick_cube_env_cfg(play=play, adapter=adapter)
  cfg.scene.entities["cube"] = EntityCfg(spec_fn=get_ref_box_spec)
  _ref_workspace(cfg)
  if squash and gripper != "integrated":
    raise ValueError("squash=True needs gripper='integrated' (every action dim goes through tanh)")
  if gripper == "integrated":
    cfg.actions = {
      "joint_pos": IntegratedJointPositionActionCfg(
        entity_name="robot", actuator_names=(*ARM_JOINTS, "finger_joint1"), preserve_order=True,
        scale=REF_ACTION_SCALE, squash=squash,
      )
    }
  elif gripper == "absolute":
    half = 0.5 * FINGER_OPEN
    cfg.actions = {
      "joint_pos": IntegratedJointPositionActionCfg(
        entity_name="robot", actuator_names=ARM_JOINTS, preserve_order=True, scale=REF_ACTION_SCALE
      ),
      "gripper": JointPositionActionCfg(
        entity_name="robot", actuator_names=("finger_joint1",), scale=half, offset=half, use_default_offset=False
      ),
    }
  else:
    raise ValueError(f"gripper must be 'absolute' or 'integrated', got {gripper!r}")
  for group in ("actor", "critic"):
    terms = cfg.observations[group].terms
    terms["target_minus_qpos"] = ObservationTermCfg(func=_target_minus_qpos)
    terms["cube_rot6"] = ObservationTermCfg(func=_cube_rot6)
  w = REF_REWARD_WEIGHTS
  cfg.rewards = {
    "gripper_box": RewardTermCfg(func=_gripper_box, weight=w["gripper_box"]),
    "box_target": RewardTermCfg(func=_BoxTarget, weight=w["box_target"], params={"command_name": "lift_height"}),
    "no_floor_collision": RewardTermCfg(
      func=_no_floor_collision, weight=w["no_floor_collision"], params={"sensor_name": "ee_ground_collision"}
    ),
    "robot_target_qpos": RewardTermCfg(func=_robot_target_qpos, weight=w["robot_target_qpos"]),
  }
  if grasp_bonus > 0.0:
    # Not in the reference: reward both fingers touching the box (exploration aid).
    cfg.scene.sensors = (*cfg.scene.sensors, _pad_box_sensor("left"), _pad_box_sensor("right"))
    cfg.rewards["box_grasped"] = RewardTermCfg(func=_box_grasped, weight=grasp_bonus)
  cfg.observations["actor"].enable_corruption = False  # the reference adds no observation noise
  cfg.curriculum = {}  # mjlab's curriculum ramps a reward term that is not used here
  cfg.terminations["cube_out_of_bounds"] = TerminationTermCfg(func=_cube_out_of_bounds)
  cfg.episode_length_s = round(REF_EPISODE_STEPS * cfg.decimation * cfg.sim.mujoco.timestep, 9)
  return cfg


# Reach: target position for the grasp site, no cube.


class ReachCommand(CommandTerm):
  cfg: "ReachCommandCfg"

  def __init__(self, cfg: "ReachCommandCfg", env):
    super().__init__(cfg, env)
    self.target_pos = torch.zeros(self.num_envs, 3, device=self.device)
    robot = env.scene[cfg.entity_name]
    self._site = robot.find_sites(cfg.site_name)[0]
    self._robot = robot
    self.metrics["position_error"] = torch.zeros(self.num_envs, device=self.device)

  @property
  def command(self) -> torch.Tensor:
    return self.target_pos

  def site_pos_w(self) -> torch.Tensor:
    return self._robot.data.site_pos_w[:, self._site].squeeze(1)

  def _update_metrics(self) -> None:
    self.metrics["position_error"] = torch.norm(self.target_pos - self.site_pos_w(), dim=-1)

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    lo = torch.tensor([r[0] for r in self.cfg.ranges], device=self.device)
    hi = torch.tensor([r[1] for r in self.cfg.ranges], device=self.device)
    pos = sample_uniform(lo, hi, (len(env_ids), 3), device=self.device)
    self.target_pos[env_ids] = pos + self._env.scene.env_origins[env_ids]

  def _update_command(self, env_ids=None) -> None:
    pass



@dataclass(kw_only=True)
class ReachCommandCfg(CommandTermCfg):
  entity_name: str = "robot"
  site_name: str = GRASP_SITE
  ranges: tuple[tuple[float, float], ...] = ((0.35, 0.65), (-0.25, 0.25), (0.15, 0.5))

  def build(self, env) -> ReachCommand:
    return ReachCommand(self, env)


def _target_in_base(env, command_name: str) -> torch.Tensor:
  cmd = env.command_manager.get_term(command_name)
  robot = env.scene["robot"]
  delta = cmd.target_pos - cmd.site_pos_w()
  return quat_apply(quat_inv(robot.data.root_link_quat_w), delta)


def _reach_tracking(env, command_name: str, std: float) -> torch.Tensor:
  cmd = env.command_manager.get_term(command_name)
  err = torch.sum(torch.square(cmd.target_pos - cmd.site_pos_w()), dim=-1)
  return torch.exp(-err / std**2)


def fr3_reach_env_cfg(play: bool = False, adapter=None):
  cfg = make_lift_cube_env_cfg()
  cfg.scene.entities = {"robot": get_fr3_hand_cfg()}
  action = cfg.actions["joint_pos"]
  action.actuator_names = ARM_JOINTS
  action.scale = {j: ACTION_SCALE[j] for j in ARM_JOINTS}
  cfg.commands = {"ee_target": ReachCommandCfg(resampling_time_range=(4.0, 6.0))}
  for group in ("actor", "critic"):
    terms = cfg.observations[group].terms
    terms.pop("ee_to_cube")
    terms.pop("cube_to_goal")
    terms["ee_to_target"] = ObservationTermCfg(func=_target_in_base, params={"command_name": "ee_target"})
  cfg.rewards = {
    "track": RewardTermCfg(func=_reach_tracking, weight=1.0, params={"command_name": "ee_target", "std": 0.2}),
    "track_precise": RewardTermCfg(func=_reach_tracking, weight=1.0, params={"command_name": "ee_target", "std": 0.05}),
    **{k: cfg.rewards[k] for k in ("action_rate_l2", "joint_pos_limits", "joint_vel_hinge")},
  }
  for k in ("joint_pos_limits", "joint_vel_hinge"):
    cfg.rewards[k].params["asset_cfg"] = SceneEntityCfg("robot", joint_names=ARM_JOINTS)
  for name in ("fingertip_friction_slide", "fingertip_friction_spin", "fingertip_friction_roll"):
    cfg.events.pop(name)
  cfg.events["reset_robot_joints"].params["asset_cfg"] = SceneEntityCfg("robot", joint_names=(".*",))
  cfg.scene.sensors = ()
  cfg.terminations.pop("ee_ground_collision")
  cfg.viewer.body_name = "hand"
  cfg.episode_length_s = EPISODE_S
  cfg.scene.num_envs = 1 if play else 4096
  if play:
    cfg.observations["actor"].enable_corruption = False
    cfg.curriculum = {}
  return attach_rsdr(cfg, adapter or Fr3ReachAdapter())


def _with_rsdr(base, rsdr: RsdrCfg) -> RsdrRunnerCfg:
  return RsdrRunnerCfg(**{f.name: getattr(base, f.name) for f in fields(base)}, rsdr=rsdr, check_for_nan=False)


def fr3_runner_cfg(
  experiment: str, adapter: str, success_command: str = "", sampler_reward_scale: float = 1.0 / 3.0, gamma: float | None = None,
  max_iterations: int = 3000, ppo_epochs: int | None = None, ppo_minibatches: int | None = None,
  distribution: str | None = None,
) -> RsdrRunnerCfg:
  """mjlab's Yam lift-cube PPO settings; xi per episode, physically consistent set_const."""
  cfg = yam_lift_cube_ppo_runner_cfg()
  cfg.experiment_name = experiment
  cfg.logger = "tensorboard"
  cfg.max_iterations = max_iterations
  cfg.save_interval = 250
  rsdr = RsdrCfg(
    adapter=adapter,
    schedule="per_episode",
    set_const_mode="consistent",
    init_at_random_ep_len=False,  # synchronized resets (see module docstring)
    per_episode_batch=4096,
    per_episode_max_lag=1,  # synchronized resets: see RsdrCfg.per_episode_max_lag
    # Score J = episode mean of max(raw reward, 0) * scale. Reference-style pick: scale 1
    # (the reference's ``reward_scale_for_sampler``; per-step reward <= 1.255). mjlab
    # lift reward (<= 3 per step): 1/3, which keeps J in [0, 1].
    sampler_reward_scale=sampler_reward_scale,
    eval_interval=250,
    eval_num_seeds=4,
    eval_seed_batch=4,
    eval_points="sobol",
    eval_num_points=1024,
    eval_success_command=success_command,
  )
  if gamma is not None:
    cfg.algorithm.gamma = gamma
  if distribution is not None:
    from rsdr_mjwarp.tasks.cartpole import POLICY_DISTRIBUTIONS

    cfg.actor.distribution_cfg = dict(POLICY_DISTRIBUTIONS[distribution])
  if ppo_epochs is not None:
    cfg.algorithm.num_learning_epochs = ppo_epochs
  if ppo_minibatches is not None:
    cfg.algorithm.num_mini_batches = ppo_minibatches
  return _with_rsdr(cfg, rsdr)

