"""Cartpole dynamics parameters, as in the JAX reference (custom_envs/dm_control_suite/cartpole.py).

xi = (pole mass multiplier, gravity z). The multiplier scales the pole's mass and
inertia from their compiled values (never compounding); gravity z is replaced.
Bodies are looked up by name.
"""

from __future__ import annotations

import torch
from mujoco_warp import SetConstGroup

from rsdr_mjwarp.domain import BoxDomain

CARTPOLE_DOMAIN = BoxDomain(
  names=("pole_mass_scale", "gravity_z"),
  low=(0.01, -12.0),  # dr_range (not dr_range_wide)
  high=(30.0, 0.0),
  nominal=(1.0, -9.81),
)


class CartpoleDynamicsAdapter:
  domain = CARTPOLE_DOMAIN
  model_fields = ("body_mass", "body_inertia")
  uses_gravity = True
  set_const_groups = SetConstGroup.ALL  # mjlab maps body_mass -> ALL
  slow_dims = (0,)  # pole mass needs set_const; gravity needs none
  privileged_dim = 5

  def __init__(self, entity: str = "cartpole", pole_body: str = "pole_1"):
    self.entity = entity
    self.pole_body = pole_body
    self._pole: int | None = None

  def _bind(self, env) -> None:
    if self._pole is not None:
      return
    asset = env.scene[self.entity]
    local_ids, names = asset.find_bodies(self.pole_body)
    if len(local_ids) != 1:
      raise ValueError(f"expected one body named {self.pole_body!r} in {self.entity!r}, got {names}")
    self._pole = int(asset.indexing.body_ids[local_ids[0]])
    self._mass0 = env.sim.get_default_field("body_mass")[self._pole].clone()
    self._inertia0 = env.sim.get_default_field("body_inertia")[self._pole].clone()

  @property
  def pole_body_id(self) -> int:
    assert self._pole is not None, "adapter not bound"
    return self._pole

  def apply(self, env, xi: torch.Tensor, env_ids: torch.Tensor) -> None:
    """Write xi [len(env_ids), 2] into the worlds env_ids."""
    self._bind(env)
    model = env.sim.model
    scale = xi[:, 0]
    model.body_mass[env_ids, self._pole] = self._mass0 * scale
    model.body_inertia[env_ids, self._pole] = self._inertia0[None, :] * scale[:, None]
    model.opt.gravity[env_ids, 2] = xi[:, 1]

  def read(self, env, env_ids: torch.Tensor | None = None) -> torch.Tensor:
    """xi currently in the model (readback)."""
    self._bind(env)
    model = env.sim.model
    idx = slice(None) if env_ids is None else env_ids
    scale = model.body_mass[idx, self._pole] / self._mass0
    gravity = model.opt.gravity[idx, 2]
    return torch.stack([scale, gravity.expand_as(scale)], -1)

  def privileged(self, env) -> torch.Tensor:
    """Raw physical values the reference critic sees: pole mass, pole inertia (3), gravity z."""
    self._bind(env)
    model = env.sim.model
    n = env.num_envs
    mass = model.body_mass[:, self._pole].expand(n)
    inertia = model.body_inertia[:, self._pole].expand(n, 3)
    gravity = model.opt.gravity[:, 2].expand(n)
    return torch.cat([mass[:, None], inertia, gravity[:, None]], -1)
