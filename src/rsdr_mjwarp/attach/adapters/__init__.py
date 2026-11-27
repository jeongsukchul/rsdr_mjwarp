"""Dynamics adapters by name."""

from rsdr_mjwarp.attach.adapters.cartpole import CartpoleDynamicsAdapter
from rsdr_mjwarp.attach.adapters.fr3 import Fr3DynamicsAdapter, Fr3ReachAdapter

ADAPTERS = {
  "cartpole": CartpoleDynamicsAdapter,
  "fr3_pick": Fr3DynamicsAdapter,
  "fr3_reach": Fr3ReachAdapter,
}
