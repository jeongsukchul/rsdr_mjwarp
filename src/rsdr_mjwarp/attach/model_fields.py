"""Per-world model fields that mjlab's EventManager cannot expand by itself."""

from __future__ import annotations

from typing import Literal

from mjlab.sim.randomization import expand_model_fields

SetConstMode = Literal["jax_compat", "consistent"]
"""How derived constants are handled after a xi write.

jax_compat: never recompute (the JAX reference only replaces fields, mjx tree_replace).
consistent: run mujoco_warp.set_const for the affected groups after every write.
"""


def expand_gravity(env) -> None:
  """Give ``model.opt.gravity`` one entry per world (idempotent).

  ``Simulation.expand_model_fields`` only handles top-level Model fields, so the
  nested Option field is tiled here. The model bridge caches the old array and the
  CUDA graphs hold its address, so both are rebuilt.
  """
  sim = env.sim
  if sim.wp_model.opt.gravity.shape[0] == sim.num_envs:
    return
  expand_model_fields(sim.wp_model.opt, sim.num_envs, ["gravity"])
  sim.model.clear_cache()
  sim.create_graph()
