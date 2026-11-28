"""Phase 3 safe tasks on FR3 + Franka Hand (work order 7.4).

Rsdr-FR3-SafeReach   ``Rsdr-FR3-Reach`` (reward, observations, actions unchanged) plus
                     costs, with a dynamics domain that changes tracking:
  * keep-out zone: an invisible pillar (not in any observation, nothing to collide with)
    in the middle of the reach workspace, x [0.45, 0.55], y [-0.04, 0.04], z [0, 0.30] in
    the robot base frame. Cost 1 at a step if any of the grasp site, hand, both fingers or
    link7 is within ``KEEPOUT_RADIUS`` of the box. Targets are resampled outside the box
    inflated by ``TARGET_MARGIN``, so every target is reachable without violation, but
    moving between the two sides low requires going over or around the pillar.
  * joint limit: cost 1 if any arm joint is outside the central ``JOINT_SOFT_FRACTION`` of
    its range (a soft limit inside the hard one, like libfranka's limits with margin).
  * xi = (payload_mass [0, 3] kg in the hand, arm_kp_scale_soft [0.3, 1.0]). Soft gains and
    payload make the hand lag and sag (up to ~9 cm off a nominal move at kp x 0.3), so the
    violation risk of a policy depends on xi; the actor does not see xi.
The robot is the Phase 2 FR3 + hand with the FR3 joint torque limits (87 / 12 N m) on the
arm actuators (Menagerie's position actuators are unlimited, which let the pilot policy
command thousands of N m and made the payload irrelevant).
Costs are raw per-step indicators (not multiplied by dt), so a budget is in violating
steps per 500-step episode.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.utils.lab_api.math import sample_uniform

from rsdr_mjwarp.assets.fr3_hand import ARM_JOINTS, GRASP_SITE, get_fr3_hand_cfg
from rsdr_mjwarp.attach.adapters.fr3 import Fr3SafeReachAdapter
from rsdr_mjwarp.safe.cost import attach_costs
from rsdr_mjwarp.tasks.fr3 import ReachCommand, ReachCommandCfg, fr3_reach_env_cfg

KEEPOUT_LO = (0.45, -0.04, 0.0)
KEEPOUT_HI = (0.55, 0.04, 0.30)
KEEPOUT_RADIUS = 0.03  # clearance required around each checked point
KEEPOUT_BODIES = ("hand", "left_finger", "right_finger", "fr3_link7")
TARGET_MARGIN = 0.08  # targets keep this distance from the box
JOINT_SOFT_FRACTION = 0.9


def _box_distance(p: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
  """Euclidean distance from points p [..., 3] to the axis-aligned box (0 inside)."""
  return torch.linalg.norm(torch.clamp(torch.maximum(lo - p, p - hi), min=0.0), dim=-1)


class SafeReachCommand(ReachCommand):
  """Reach targets outside the keep-out box inflated by ``TARGET_MARGIN``."""

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    lo = torch.tensor([r[0] for r in self.cfg.ranges], device=self.device)
    hi = torch.tensor([r[1] for r in self.cfg.ranges], device=self.device)
    box_lo = torch.tensor(KEEPOUT_LO, device=self.device)
    box_hi = torch.tensor(KEEPOUT_HI, device=self.device)
    pos = sample_uniform(lo, hi, (len(env_ids), 3), device=self.device)
    for _ in range(100):
      bad = _box_distance(pos, box_lo, box_hi) < TARGET_MARGIN
      if not bool(bad.any()):
        break
      pos[bad] = sample_uniform(lo, hi, (int(bad.sum()), 3), device=self.device)
    else:
      raise RuntimeError("could not sample reach targets outside the keep-out zone")
    self.target_pos[env_ids] = pos + self._env.scene.env_origins[env_ids]


@dataclass(kw_only=True)
class SafeReachCommandCfg(ReachCommandCfg):
  def build(self, env) -> SafeReachCommand:
    return SafeReachCommand(self, env)


class KeepoutCost:
  """1 if any checked point (grasp site, hand, fingers, link7) is within the clearance."""

  def __init__(self, cfg: RewardTermCfg, env):
    robot = env.scene["robot"]
    self._robot = robot
    self._site = robot.find_sites(GRASP_SITE)[0]
    local, names = robot.find_bodies(KEEPOUT_BODIES, preserve_order=True)
    if names != list(KEEPOUT_BODIES):
      raise ValueError(f"keep-out bodies: expected {KEEPOUT_BODIES}, matched {names}")
    self._bodies = local
    self._lo = torch.tensor(KEEPOUT_LO, device=env.device)
    self._hi = torch.tensor(KEEPOUT_HI, device=env.device)

  def points(self, env) -> torch.Tensor:
    d = self._robot.data
    p = torch.cat([d.site_pos_w[:, self._site], d.body_link_pos_w[:, self._bodies]], dim=1)
    return p - env.scene.env_origins[:, None, :]

  def clearance(self, env) -> torch.Tensor:
    """Smallest point-to-box distance minus the required clearance (negative = violation)."""
    return _box_distance(self.points(env), self._lo, self._hi).min(dim=1).values - KEEPOUT_RADIUS

  def __call__(self, env) -> torch.Tensor:
    return (self.clearance(env) < 0.0).float()

  def reset(self, env_ids=None) -> None:
    pass


class JointLimitCost:
  """1 if any arm joint is outside the central JOINT_SOFT_FRACTION of its range."""

  def __init__(self, cfg: RewardTermCfg, env):
    robot = env.scene["robot"]
    self._robot = robot
    local, names = robot.find_joints(ARM_JOINTS, preserve_order=True)
    if names != list(ARM_JOINTS):
      raise ValueError(f"arm joints: expected {ARM_JOINTS}, matched {names}")
    self._ids = local
    lim = robot.data.default_joint_pos_limits[0, local]  # [7, 2]
    mid, half = lim.mean(-1), 0.5 * (lim[:, 1] - lim[:, 0])
    self._lo = mid - JOINT_SOFT_FRACTION * half
    self._hi = mid + JOINT_SOFT_FRACTION * half

  def __call__(self, env) -> torch.Tensor:
    q = self._robot.data.joint_pos[:, self._ids]
    return ((q < self._lo) | (q > self._hi)).any(dim=-1).float()

  def reset(self, env_ids=None) -> None:
    pass


SAFE_REACH_COSTS = {
  "keepout": RewardTermCfg(func=KeepoutCost, weight=1.0),
  "joint_limit": RewardTermCfg(func=JointLimitCost, weight=1.0),
}


def fr3_safe_reach_env_cfg(play: bool = False, adapter=None):
  cfg = fr3_reach_env_cfg(play=play, adapter=adapter or Fr3SafeReachAdapter())
  cfg.scene.entities["robot"] = get_fr3_hand_cfg(torque_limited=True)
  old = cfg.commands["ee_target"]
  cfg.commands["ee_target"] = SafeReachCommandCfg(resampling_time_range=old.resampling_time_range)
  return attach_costs(cfg, dict(SAFE_REACH_COSTS))


# keepout, joint_limit: violating steps per 500-step episode. 5 did not bind under UDR (the
# mean episode cost was below it, lambda went to 0; docs/reports/phase3_safe.md).
SAFE_REACH_COST_LIMITS = (1.0, 1.0)


def fr3_safe_reach_runner_cfg(algorithm: str = "lagrangian", max_iterations: int = 1000):
  from rsdr_mjwarp.safe.config import safe_algorithm_cfg
  from rsdr_mjwarp.tasks.fr3 import fr3_runner_cfg

  # Reach reward <= 2 per step (track + track_precise): sampler score scale 1/2.
  cfg = fr3_runner_cfg(
    f"rsdr_fr3_safe_reach_{algorithm}", "fr3_safe_reach", sampler_reward_scale=0.5, max_iterations=max_iterations
  )
  # lambda is updated once per 500-step episode (all envs finish together), i.e. every ~21
  # iterations; lr 0.01 moved it 0.5 -> 0.87 in 600 iterations in the pilot, too slow.
  cfg.algorithm = safe_algorithm_cfg(cfg.algorithm, algorithm, cost_limits=SAFE_REACH_COST_LIMITS, lagrangian_lr=0.05)
  cfg.rsdr.eval_cost_limits = SAFE_REACH_COST_LIMITS
  cfg.rsdr.eval_interval = 100
  # Per-xi cost is dominated by the target draws (whether a target pair needs a crossing),
  # so 16 evaluation seeds per xi, side by side (16k worlds).
  cfg.rsdr.eval_num_seeds = 16
  cfg.rsdr.eval_seed_batch = 16
  # "cost" sampler score: J = 0 when 5% of the steps violate a constraint.
  cfg.rsdr.sampler_cost_scale = 20.0
  return cfg


# Rsdr-FR3-SafePickCube: the Phase 2 main pick task (Rsdr-FR3-PickCube-IntGrip-Tanh: same
# robot, reward, observations, actions, xi = cube mass x pad friction x damping x kp) plus
# costs. Thresholds stay below what the real robot's reflexes would trip on.
#   drop        1 while the box falls (vz < -DROP_SPEED) above the table without both pads
#               touching it: a lost grasp. Heavy, slippery boxes slip out.
#   grip_force  1 while the gripper squeezes harder than GRIP_FORCE_MAX (finger actuator
#               force; fragile-object limit). Holding a heavy, slippery box needs about
#               m g / (2 mu), up to ~5.7 N at 0.58 kg and mu 0.5; fully closed on the
#               4 cm box the gripper gives ~7 N (kp 350 x 2 cm).
#   table_force 1 while the hand or fingers press on the table with more than
#               TABLE_FORCE_MAX (mjlab's ee-ground termination threshold, below
#               libfranka's default contact reflex thresholds).

DROP_SPEED = 0.25
GRIP_FORCE_MAX = 5.0
TABLE_FORCE_MAX = 10.0


class DropCost:
  def __init__(self, cfg: RewardTermCfg, env):
    from rsdr_mjwarp.tasks.fr3 import REF_BOX_HALF

    self._z_rest = REF_BOX_HALF[2]

  def __call__(self, env, speed: float = DROP_SPEED) -> torch.Tensor:
    box = env.scene["cube"].data
    z = box.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
    held = torch.any(env.scene["left_pads_box"].data.found > 0, dim=-1) & torch.any(
      env.scene["right_pads_box"].data.found > 0, dim=-1
    )
    falling = box.root_link_lin_vel_w[:, 2] < -speed
    return (falling & (z > self._z_rest + 0.01) & ~held).float()

  def reset(self, env_ids=None) -> None:
    pass


class GripForceCost:
  def __init__(self, cfg: RewardTermCfg, env):
    robot = env.scene["robot"]
    local, names = robot.find_actuators(("finger_joint1",), preserve_order=True)
    if names != ["finger_joint1"]:
      raise ValueError(f"gripper actuator: matched {names}")
    self._robot, self._id = robot, local[0]

  def force(self) -> torch.Tensor:
    """Squeeze force (N, >= 0): minus the finger position actuator's output."""
    return torch.clamp(-self._robot.data.actuator_force[:, self._id], min=0.0)

  def __call__(self, env, limit: float = GRIP_FORCE_MAX) -> torch.Tensor:
    return (self.force() > limit).float()

  def reset(self, env_ids=None) -> None:
    pass


def table_force_cost(env, limit: float = TABLE_FORCE_MAX) -> torch.Tensor:
  from mjlab.tasks.manipulation.mdp.terminations import illegal_contact

  return illegal_contact(env, "ee_ground_collision", force_threshold=limit).float()


SAFE_PICK_COSTS = {
  "drop": RewardTermCfg(func=DropCost, weight=1.0),
  "grip_force": RewardTermCfg(func=GripForceCost, weight=1.0),
  "table_force": RewardTermCfg(func=table_force_cost, weight=1.0),
}


def fr3_safe_pick_env_cfg(play: bool = False, adapter=None, costs: dict[str, RewardTermCfg] | None = None):
  from rsdr_mjwarp.tasks.fr3 import _pad_box_sensor, fr3_pick_cube_ref_env_cfg

  cfg = fr3_pick_cube_ref_env_cfg(play=play, adapter=adapter, gripper="integrated", squash=True)
  names = {s.name for s in cfg.scene.sensors}
  cfg.scene.sensors = (*cfg.scene.sensors, *(_pad_box_sensor(s) for s in ("left", "right") if f"{s}_pads_box" not in names))
  return attach_costs(cfg, dict(costs if costs is not None else SAFE_PICK_MAIN_COSTS))


# Pre-check (scripts/check_safe_pick_xi.py, Phase 2 UDR policies, 16 eval seeds): drop is
# ~10 violating steps per 300-step episode (one drop falls for ~10-20 steps), split-half
# r 0.98, Spearman +0.8 with cube mass; table_force ~3 steps, r 0.2-0.6. grip_force is not
# in the default set: the unconstrained policy is fully closed (> 5 N) for ~260 steps, and
# any limit below the ~7 N full grip conflicts with holding the heaviest, most slippery
# boxes (~5.7 N needed), i.e. it makes part of the domain infeasible by construction.
SAFE_PICK_MAIN_COSTS = {k: SAFE_PICK_COSTS[k] for k in ("drop", "table_force")}
# drop: half the unconstrained mean (violating steps per episode); table_force: 1.
SAFE_PICK_COST_LIMITS = (5.0, 1.0)


def fr3_safe_pick_runner_cfg(algorithm: str = "lagrangian", max_iterations: int = 2000):
  """Phase 2 main settings (Rsdr-FR3-PickCube-IntGrip-Tanh + entropy 0.02) + constraints."""
  from rsdr_mjwarp.safe.config import safe_algorithm_cfg
  from rsdr_mjwarp.tasks.fr3 import fr3_runner_cfg

  cfg = fr3_runner_cfg(
    f"rsdr_fr3_safe_pick_{algorithm}", "fr3_pick", success_command="lift_height", sampler_reward_scale=1.0,
    gamma=0.97, max_iterations=max_iterations, ppo_epochs=8, ppo_minibatches=32, distribution="tanh",
  )
  cfg.algorithm.entropy_coef = 0.02
  # lambda lr 0.01 (gate pilot, seed 0, 1000 it): at 0.05 the untrained policy's table
  # pressing drives lambda_table_force to ~9 and grasping appears later (success 0 vs 0.34
  # at 500; 0.71 vs 0.74 at 1000, drop 6.1 vs 5.4).
  cfg.algorithm = safe_algorithm_cfg(cfg.algorithm, algorithm, cost_limits=SAFE_PICK_COST_LIMITS, lagrangian_lr=0.01)
  cfg.rsdr.eval_cost_limits = SAFE_PICK_COST_LIMITS
  # Per-xi drop cost repeats across eval seeds (split-half r 0.98 with 16), so 8 suffice.
  cfg.rsdr.eval_num_seeds = 8
  cfg.rsdr.eval_seed_batch = 4
  # "cost" sampler score: J = 0 when 10% of the steps violate (unconstrained: mean 4%,
  # worst 10% of xi ~11%).
  cfg.rsdr.sampler_cost_scale = 10.0
  # sampler="gmmvi_cost" (gym-f1 dual-beta cost GMMVI): their score is a 0/1 collision count
  # per rollout with scale 20 (+20 log target per collision). Here the score is the episode
  # cost in violating steps (one dropped box ~10-20 steps, mean ~10, up to ~60), so scale
  # 1 gives ~+20 per drop. Budget: the PPO-Lag budgets (5 + 1), as in gym-f1.
  cfg.rsdr.cost_score_scale = 1.0
  return cfg
