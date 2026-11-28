"""FR3 + Franka Hand dynamics parameters (work order 6.2: four DR groups first).

Default xi (ranges of the JAX PandaPickCube ``dr_range``, one scalar per group):
  cube_mass_scale      [0.5, 6.0]  cube mass and inertia x s (uniform density change)  slow
  pad_friction         [0.5, 1.25] sliding friction of all 10 pad geoms, both fingers fast
  joint_damping_scale  [0.9, 1.1]  dof_damping of the 7 arm + 2 finger joints x s     fast
  actuator_kp_scale    [0.9, 1.1]  kp of the 7 arm position actuators x s (bias too)   fast
Optional per-body ``link_mass_scale/<body>`` groups ([0.9, 1.1], slow) cover the
reference's link-mass randomization.

Safe reach (Phase 3) groups, not in the reference:
  payload_mass         [0, 3] kg  point mass added to the hand at its COM (FR3 payload 3 kg) slow
  arm_kp_scale_soft    [0.3, 1.0] kp of the 7 arm position actuators x s (kv unchanged)    fast

Every index is looked up by name through the mjlab entity and cached, so the two bugs of
the reference (``mass.at[:11]`` shifting link masses by one body; the right pad overwriting
the left pad's friction) cannot occur; tests/gpu/test_fr3_adapter.py checks both.
Differences from the reference, by design: the cube's inertia is scaled with its mass
(the reference scales mass only), and the scales multiply the compiled values, never
the current ones.

Slow parameters (masses) change derived constants: RsdrEnvState runs set_const only when
a slow dimension of xi actually changes. Fast ones (friction, damping, gains) need none.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from mujoco_warp import SetConstGroup

from rsdr_mjwarp.assets.fr3_hand import ARM_JOINTS, FINGER_JOINTS, PAD_GEOMS
from rsdr_mjwarp.domain import BoxDomain


@dataclass(frozen=True)
class ParamGroup:
  name: str
  low: float
  high: float
  nominal: float
  slow: bool
  kind: str = ""  # field family; defaults to the name

  @property
  def family(self) -> str:
    return self.kind or self.name


GROUPS: dict[str, ParamGroup] = {
  "cube_mass_scale": ParamGroup("cube_mass_scale", 0.5, 6.0, 1.0, True),
  "pad_friction": ParamGroup("pad_friction", 0.5, 1.25, 1.0, False),
  "joint_damping_scale": ParamGroup("joint_damping_scale", 0.9, 1.1, 1.0, False),
  "actuator_kp_scale": ParamGroup("actuator_kp_scale", 0.9, 1.1, 1.0, False),
  "payload_mass": ParamGroup("payload_mass", 0.0, 3.0, 0.0, True),
  "arm_kp_scale_soft": ParamGroup("arm_kp_scale_soft", 0.3, 1.0, 1.0, False, kind="actuator_kp_scale"),
}
DEFAULT_GROUPS = ("cube_mass_scale", "pad_friction", "joint_damping_scale", "actuator_kp_scale")
LINK_MASS_PREFIX = "link_mass_scale/"


def group(name: str) -> ParamGroup:
  if name in GROUPS:
    return GROUPS[name]
  if name.startswith(LINK_MASS_PREFIX):
    return ParamGroup(name, 0.9, 1.1, 1.0, True, kind="link_mass")
  raise KeyError(f"unknown FR3 parameter group {name!r}")


class Fr3DynamicsAdapter:
  uses_gravity = False
  set_const_groups = SetConstGroup.ALL  # mjlab maps body_mass -> ALL

  def __init__(self, groups: tuple[str, ...] = DEFAULT_GROUPS, robot: str = "robot", cube: str = "cube"):
    # mjlab's train CLI (tyro) rebuilds objects found in the env cfg by calling their
    # constructor with its default arguments, so a variant with other groups must be a
    # subclass with its own defaults (Fr3ReachAdapter), not an instance with arguments.
    self.groups = tuple(groups)
    self.params = tuple(group(g) for g in groups)
    self.domain = BoxDomain(
      names=tuple(g.name for g in self.params),
      low=tuple(g.low for g in self.params),
      high=tuple(g.high for g in self.params),
      nominal=tuple(g.nominal for g in self.params),
    )
    self.slow_dims = tuple(i for i, g in enumerate(self.params) if g.slow)
    self.privileged_dim = len(self.params)
    self.robot, self.cube = robot, cube
    fields: list[str] = []
    for g in self.params:
      if g.family in ("cube_mass_scale", "link_mass"):
        fields += ["body_mass", "body_inertia"]
      elif g.family == "payload_mass":
        fields += ["body_mass"]
      elif g.family == "pad_friction":
        fields += ["geom_friction"]
      elif g.family == "joint_damping_scale":
        fields += ["dof_damping"]
      elif g.family == "actuator_kp_scale":
        fields += ["actuator_gainprm", "actuator_biasprm"]
    self.model_fields = tuple(dict.fromkeys(fields))
    self._ids: dict[str, torch.Tensor] | None = None

  # Name -> global index lookups, cached at the first call.

  def _bind(self, env) -> dict[str, torch.Tensor]:
    if self._ids is not None:
      return self._ids
    dev = env.device
    robot = env.scene[self.robot]
    sim = env.sim
    ids: dict[str, torch.Tensor] = {}
    defaults: dict[str, torch.Tensor] = {}

    def one(found, what):
      local, names = found
      if not local:
        raise ValueError(f"{what}: no match")
      return local, names

    for g in self.params:
      if g.family == "payload_mass":
        local, names = one(robot.find_bodies("^hand$"), f"body 'hand' in {self.robot!r}")
        ids[g.name] = robot.indexing.body_ids[local].to(dev, torch.long)
      elif g.family == "cube_mass_scale":
        cube = env.scene[self.cube]
        local, _ = one(cube.find_bodies(self.cube), f"body {self.cube!r} in {self.cube!r}")
        ids[g.name] = cube.indexing.body_ids[local].to(dev, torch.long)
      elif g.family == "link_mass":
        body = g.name[len(LINK_MASS_PREFIX):]
        local, names = one(robot.find_bodies(f"^{body}$"), f"body {body!r} in {self.robot!r}")
        if names != [body]:
          raise ValueError(f"expected body {body!r}, matched {names}")
        ids[g.name] = robot.indexing.body_ids[local].to(dev, torch.long)
      elif g.family == "pad_friction":
        local, names = one(robot.find_geoms(PAD_GEOMS, preserve_order=True), "pad geoms")
        if names != list(PAD_GEOMS):
          raise ValueError(f"pad geoms: expected {PAD_GEOMS}, matched {names}")
        ids[g.name] = robot.indexing.geom_ids[local].to(dev, torch.long)
      elif g.family == "joint_damping_scale":
        joints = (*ARM_JOINTS, *FINGER_JOINTS)
        local, names = one(robot.find_joints(joints, preserve_order=True), "robot joints")
        if names != list(joints):
          raise ValueError(f"joints: expected {joints}, matched {names}")
        ids[g.name] = robot.indexing.joint_v_adr[local].to(dev, torch.long)
      elif g.family == "actuator_kp_scale":
        local, names = one(robot.find_actuators(ARM_JOINTS, preserve_order=True), "arm actuators")
        if names != list(ARM_JOINTS):
          raise ValueError(f"actuators: expected {ARM_JOINTS}, matched {names}")
        ids[g.name] = robot.indexing.ctrl_ids[local].to(dev, torch.long)

    for g in self.params:
      i = ids[g.name]
      if g.family in ("cube_mass_scale", "link_mass", "payload_mass"):
        defaults[g.name + "/mass"] = sim.get_default_field("body_mass")[i].clone()
        defaults[g.name + "/inertia"] = sim.get_default_field("body_inertia")[i].clone()
      elif g.family == "joint_damping_scale":
        defaults[g.name] = sim.get_default_field("dof_damping")[i].clone()
      elif g.family == "actuator_kp_scale":
        defaults[g.name + "/gain"] = sim.get_default_field("actuator_gainprm")[i, 0].clone()
        defaults[g.name + "/bias"] = sim.get_default_field("actuator_biasprm")[i, 1].clone()
    self._ids, self._defaults = ids, defaults
    return ids

  def ids(self, env) -> dict[str, torch.Tensor]:
    return self._bind(env)

  def apply(self, env, xi: torch.Tensor, env_ids: torch.Tensor) -> None:
    """Write xi [len(env_ids), dim] into the worlds env_ids."""
    ids = self._bind(env)
    model = env.sim.model
    w = env_ids[:, None]
    for d, g in enumerate(self.params):
      i, x = ids[g.name], xi[:, d : d + 1]
      if g.family in ("cube_mass_scale", "link_mass"):
        model.body_mass[w, i] = self._defaults[g.name + "/mass"] * x
        model.body_inertia[w, i] = self._defaults[g.name + "/inertia"] * x[:, :, None]
      elif g.family == "payload_mass":
        # Point mass at the body COM: mass grows, the inertia about the COM does not.
        model.body_mass[w, i] = self._defaults[g.name + "/mass"] + x
      elif g.family == "pad_friction":
        model.geom_friction[w, i, 0] = x.expand(-1, len(i))
      elif g.family == "joint_damping_scale":
        model.dof_damping[w, i] = self._defaults[g.name] * x
      elif g.family == "actuator_kp_scale":
        model.actuator_gainprm[w, i, 0] = self._defaults[g.name + "/gain"] * x
        model.actuator_biasprm[w, i, 1] = self._defaults[g.name + "/bias"] * x

  def read(self, env, env_ids: torch.Tensor | None = None) -> torch.Tensor:
    """xi currently in the model (readback; the first element of each group)."""
    ids = self._bind(env)
    model = env.sim.model
    idx = slice(None) if env_ids is None else env_ids
    cols = []
    for g in self.params:
      i = ids[g.name][0]
      if g.family in ("cube_mass_scale", "link_mass"):
        cols.append(model.body_mass[idx, i] / self._defaults[g.name + "/mass"][0])
      elif g.family == "payload_mass":
        cols.append(model.body_mass[idx, i] - self._defaults[g.name + "/mass"][0])
      elif g.family == "pad_friction":
        cols.append(model.geom_friction[idx, i, 0])
      elif g.family == "joint_damping_scale":
        cols.append(model.dof_damping[idx, i] / self._defaults[g.name][0])
      elif g.family == "actuator_kp_scale":
        cols.append(model.actuator_gainprm[idx, i, 0] / self._defaults[g.name + "/gain"][0])
    n = env.num_envs if env_ids is None else len(env_ids)
    return torch.stack([c.expand(n) for c in cols], -1)

  def privileged(self, env) -> torch.Tensor:
    """xi normalized to [-1, 1] over the domain (critic input)."""
    low, high, _ = self.domain.tensors(env.device)
    return 2.0 * (self.read(env) - low) / (high - low) - 1.0


class Fr3ReachAdapter(Fr3DynamicsAdapter):
  """Reach (no cube): joint damping and kp only."""

  def __init__(self, groups: tuple[str, ...] = ("joint_damping_scale", "actuator_kp_scale"), robot: str = "robot", cube: str = "cube"):
    super().__init__(groups, robot, cube)


class Fr3SafeReachAdapter(Fr3DynamicsAdapter):
  """Safe reach: payload in the hand and softer arm position gains (both change tracking)."""

  def __init__(self, groups: tuple[str, ...] = ("payload_mass", "arm_kp_scale_soft"), robot: str = "robot", cube: str = "cube"):
    super().__init__(groups, robot, cube)
