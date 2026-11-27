"""Terms that attach RSDR to an existing mjlab env cfg, plus the per-env xi state.

``attach_rsdr`` only adds terms; it changes nothing that is already in the cfg:
  * startup event: declares the adapter's model fields so mjlab expands them (and the
    fields set_const writes) per world, and expands opt.gravity if needed;
  * reset event: applies a pending xi to the envs being reset (per-episode schedule);
  * critic observation: the dynamics parameters read back from the model.
The reset term deliberately declares no model fields, so mjlab never runs set_const
on its own after resets; RSDR decides when to recompute (see SetConstMode).
"""

from __future__ import annotations

import torch
from mjlab.managers.event_manager import _DERIVED_FIELDS, EventTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mujoco_warp import OverflowType

from rsdr_mjwarp.attach.model_fields import SetConstMode, expand_gravity


def derived_fields(groups) -> tuple[str, ...]:
  """Model fields that mujoco_warp.set_const writes for ``groups`` (mjlab's table)."""
  return tuple(f for g, fields in _DERIVED_FIELDS.items() if g & groups for f in fields)


class RsdrEnvState:
  """xi bookkeeping shared by the reset term and the RSDR env wrapper (``env.rsdr``).

  ``active_xi`` is what the model currently holds. ``pending_xi`` is applied by the
  reset term at the env's next reset, so the reset observation and the rollout
  dynamics use the same xi.

  In ``jax_compat`` mode the derived constants are reset to the compiled (MuJoCo C)
  values, because mjlab's EventManager runs set_const once after the startup term
  and MJWarp's set_const differs from MuJoCo C in places (e.g. it copies the
  translational body_invweight0 into the rotational slot of bodies without
  rotational dofs, where MuJoCo C stores 0). The JAX reference never recomputes.
  """

  def __init__(self, env, adapter, set_const_mode: SetConstMode):
    self.adapter = adapter
    self.set_const_mode = set_const_mode
    n, d = env.num_envs, adapter.domain.dim
    self.pending_xi = torch.zeros(n, d, device=env.device)
    self.pending = torch.zeros(n, dtype=torch.bool, device=env.device)
    self.active_xi = adapter.read(env).clone()
    self.num_set_const = 0
    if set_const_mode == "jax_compat":
      model = env.sim.model
      for field in derived_fields(adapter.set_const_groups):
        if field in env.sim.expanded_fields:
          values = getattr(model, field)
          # MuJoCo C stores e.g. cam_mat0 flat (ncam, 9); Warp uses (ncam, 3, 3).
          values[:] = env.sim.get_default_field(field).reshape(values.shape[1:])

  def apply_now(self, env, xi: torch.Tensor, env_ids: torch.Tensor) -> None:
    slow = getattr(self.adapter, "slow_dims", None)
    if slow is None:
      slow = tuple(range(xi.shape[1]))
    # set_const (all worlds) only if a parameter that derived constants depend on changes.
    changed = len(slow) > 0 and bool((xi[:, slow] != self.active_xi[env_ids][:, slow]).any())
    self.adapter.apply(env, xi, env_ids)
    self.active_xi[env_ids] = xi
    if self.set_const_mode == "consistent" and changed:
      env.sim.recompute_constants(self.adapter.set_const_groups)
      self.num_set_const += 1

  def set_pending(self, xi: torch.Tensor, env_ids: torch.Tensor) -> None:
    self.pending_xi[env_ids] = xi
    self.pending[env_ids] = True


def make_startup_term(adapter):
  def rsdr_startup(env, env_ids, adapter, quiet_solver_iterations=False):
    if adapter.uses_gravity:
      expand_gravity(env)
    if quiet_solver_iterations:
      # With a 1-iteration solver (the JAX reference setting) MuJoCo Warp printf's a
      # warning from every world on every unconverged step. Only the print is disabled;
      # the overflow flag is still recorded. The bit is a compile-time constant of the
      # solver kernels, so the CUDA graphs are recaptured.
      opt = env.sim.wp_model.opt
      opt.warn_overflow = int(opt.warn_overflow) & ~int(OverflowType.ITERATIONS | OverflowType.LS_ITERATIONS)
      env.sim.create_graph()

  rsdr_startup.model_fields = tuple(adapter.model_fields)
  return rsdr_startup


def rsdr_apply_pending(env, env_ids: torch.Tensor) -> None:
  state: RsdrEnvState | None = getattr(env, "rsdr", None)
  if state is None:
    return
  ids = env_ids[state.pending[env_ids]]
  if len(ids) == 0:
    return
  state.apply_now(env, state.pending_xi[ids], ids)
  state.pending[ids] = False


def rsdr_privileged(env, adapter) -> torch.Tensor:
  return adapter.privileged(env)


def attach_rsdr(cfg, adapter, critic_group: str = "critic", quiet_solver_iterations: bool = False):
  """Adds the RSDR terms to ``cfg`` in place and returns it."""
  cfg.events["rsdr_startup"] = EventTermCfg(
    func=make_startup_term(adapter),
    mode="startup",
    params={"adapter": adapter, "quiet_solver_iterations": quiet_solver_iterations},
  )
  cfg.events["rsdr_apply_pending"] = EventTermCfg(func=rsdr_apply_pending, mode="reset")
  cfg.observations[critic_group].terms["rsdr_dynamics"] = ObservationTermCfg(
    func=rsdr_privileged, params={"adapter": adapter}
  )
  return cfg
