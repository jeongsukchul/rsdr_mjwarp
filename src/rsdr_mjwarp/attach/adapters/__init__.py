"""Dynamics adapters by name."""

from functools import partial

from rsdr_mjwarp.attach.adapters.cartpole import CartpoleDynamicsAdapter
from rsdr_mjwarp.attach.adapters.fr3 import Fr3DynamicsAdapter

ADAPTERS = {
  "cartpole": CartpoleDynamicsAdapter,
  "fr3_pick": Fr3DynamicsAdapter,
  "fr3_reach": partial(Fr3DynamicsAdapter, groups=("joint_damping_scale", "actuator_kp_scale")),
}
