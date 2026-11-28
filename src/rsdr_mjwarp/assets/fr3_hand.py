"""Franka FR3 arm + Franka Hand as an mjlab entity, composed from MuJoCo Menagerie.

Menagerie ``franka_fr3`` has the arm only (7 position actuators). The hand
(``franka_emika_panda/hand.xml``) is attached at the FR3 flange site with MjSpec, rotated
by -45 deg about z as on the real robot (Menagerie panda.xml uses the same hand pose).
Nothing from Menagerie is copied or edited on disk; the files are read from
``RSDR_MENAGERIE_DIR`` (see ``menagerie_dir``) and changed in memory only:

* Collision follows Menagerie's MJX Panda (the model the JAX PandaPickCube uses): arm and
  hand meshes do not collide; a primitive hand capsule collides with the floor only, and
  the fingers collide through the five pad boxes per finger of hand.xml (named
  ``left_pad1..5`` / ``right_pad1..5``). Pads have collision priority 1, so contact
  friction is the pad friction (MuJoCo would otherwise take the max over the pair).
* Gripper: hand.xml drives a tendon with a general actuator on a 0..255 ctrl scale.
  It is replaced by a position actuator on ``finger_joint1`` (the second finger follows
  through hand.xml's equality constraint), with the MJX Panda gains
  (kp 350, kv 10, force +-200 N, ctrl 0..0.04 m) and finger damping 10.
* ``grasp_site`` sits between the fingertips (hand frame z = 0.1, as MJX Panda's
  ``gripper`` site).
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import mujoco
from mjlab.actuator import XmlActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

# Menagerie commit the model was validated against (franka_fr3, franka_emika_panda).
MENAGERIE_COMMIT = "14ceccf"
_DEFAULT_MENAGERIE = Path(
  "/home/sonic/tjrjcf410/rsdr_mujoco-panda-jax-reference/external_deps/mujoco_menagerie"
)

ARM_JOINTS = tuple(f"fr3_joint{i}" for i in range(1, 8))
FINGER_JOINTS = ("finger_joint1", "finger_joint2")
LINK_BODIES = tuple(f"fr3_link{i}" for i in range(8))  # link0 = fixed base link
HAND_BODIES = ("hand", "left_finger", "right_finger")
LEFT_PADS = tuple(f"left_pad{i}" for i in range(1, 6))
RIGHT_PADS = tuple(f"right_pad{i}" for i in range(1, 6))
PAD_GEOMS = LEFT_PADS + RIGHT_PADS
GRASP_SITE = "grasp_site"

# Real FR3 hand mounting: -45 deg about the flange z axis.
_HAND_QUAT = (math.cos(math.pi / 8), 0.0, 0.0, -math.sin(math.pi / 8))
_FINGER_OPEN = 0.04
FINGER_OPEN = _FINGER_OPEN  # finger_joint1 range is [0, FINGER_OPEN]

# Home pose: the reference PandaPickCube home (joint2 0.3, joint6 2.0), gripper open.
HOME_ARM_QPOS = (0.0, 0.3, 0.0, -1.57079, 0.0, 2.0, -0.7853)


def menagerie_dir() -> Path:
  path = Path(os.environ.get("RSDR_MENAGERIE_DIR", _DEFAULT_MENAGERIE))
  for rel in ("franka_fr3/fr3.xml", "franka_emika_panda/hand.xml"):
    if not (path / rel).exists():
      raise FileNotFoundError(
        f"{path / rel} not found; set RSDR_MENAGERIE_DIR to a mujoco_menagerie checkout "
        f"(validated at {MENAGERIE_COMMIT})"
      )
  return path


def _load(path: Path) -> mujoco.MjSpec:
  spec = mujoco.MjSpec.from_file(str(path))
  mesh_dir = path.parent / spec.meshdir
  for mesh in spec.meshes:
    mesh.file = str(mesh_dir / mesh.file)
  spec.meshdir = ""
  return spec


def get_fr3_hand_spec() -> mujoco.MjSpec:
  root = menagerie_dir()
  arm = _load(root / "franka_fr3" / "fr3.xml")
  hand = _load(root / "franka_emika_panda" / "hand.xml")

  # Gripper drive: replaced below by a joint position actuator.
  for actuator in list(hand.actuators):
    hand.delete(actuator)
  for tendon in list(hand.tendons):
    hand.delete(tendon)
  # Material names clash with fr3.xml ("white", "black").
  for material in hand.materials:
    material.name = f"hand_{material.name}"
  for geom in hand.geoms:
    if geom.material:
      geom.material = f"hand_{geom.material}"

  hand_body = hand.body("hand")
  hand_body.quat = _HAND_QUAT
  hand_body.add_site(name=GRASP_SITE, pos=(0.0, 0.0, 0.1), size=(0.005,) * 3, group=4)
  capsule = hand_body.add_geom(
    name="hand_capsule",
    type=mujoco.mjtGeom.mjGEOM_CAPSULE,
    size=(0.04, 0.06, 0.0),
    quat=(math.sqrt(0.5), math.sqrt(0.5), 0.0, 0.0),
    pos=(0.0, 0.0, 0.03),
    group=3,
  )
  capsule.mass = 0.0  # keep the hand inertial from hand.xml
  for side in ("left", "right"):
    body = hand.body(f"{side}_finger")
    pads = [g for g in body.geoms if g.type == mujoco.mjtGeom.mjGEOM_BOX]
    if len(pads) != 5:
      raise ValueError(f"expected 5 pad boxes on {side}_finger, found {len(pads)}")
    for i, geom in enumerate(pads, start=1):
      geom.name = f"{side}_pad{i}"
  for joint in hand.joints:
    if joint.name in FINGER_JOINTS:
      joint.damping = (10.0, 0.0, 0.0)  # MuJoCo 4: damping polynomial coefficients

  site = arm.site("attachment_site")
  site.attach_body(hand_body, "", "")

  arm.add_actuator(
    name="finger_joint1",
    target="finger_joint1",
    trntype=mujoco.mjtTrn.mjTRN_JOINT,
  ).set_to_position(kp=350.0, kv=10.0)
  gripper = arm.actuator("finger_joint1")
  gripper.ctrlrange = (0.0, _FINGER_OPEN)
  gripper.ctrllimited = mujoco.mjtLimited.mjLIMITED_TRUE
  gripper.forcerange = (-200.0, 200.0)
  gripper.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE

  # The home keyframe of fr3.xml has arm joints only; mjlab sets the initial state.
  for key in list(arm.keys):
    arm.delete(key)
  return arm


COLLISION = CollisionCfg(
  geom_names_expr=(r"(left|right)_pad\d", "hand_capsule"),
  contype={"hand_capsule": 0, ".*": 1},
  conaffinity=1,
  condim=3,
  priority={r"(left|right)_pad\d": 1, ".*": 0},
  friction={r"(left|right)_pad\d": (1.0, 0.005, 0.0001), ".*": (1.0, 0.005, 0.0001)},
  solref=(0.01, 1.0),
  solimp=(0.99, 0.995, 0.01, 0.5, 2.0),
)

HOME_KEYFRAME = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 0.0),
  joint_pos={**{j: q for j, q in zip(ARM_JOINTS, HOME_ARM_QPOS, strict=True)}, "finger_joint.*": _FINGER_OPEN},
  joint_vel={".*": 0.0},
)

ARTICULATION = EntityArticulationInfoCfg(
  actuators=(XmlActuatorCfg(target_names_expr=(*ARM_JOINTS, "finger_joint1"), command_field="position"),),
  soft_joint_pos_limit_factor=0.95,
)

# Joint-position action scale (target = home + scale * action): 0.5 rad on the arm,
# full stroke on the gripper (action -1 closes from the open home position).
ACTION_SCALE: dict[str, float] = {**{j: 0.5 for j in ARM_JOINTS}, "finger_joint1": _FINGER_OPEN}


# FR3 joint torque limits (N m, Franka FR3 datasheet). Menagerie's fr3.xml position
# actuators have no force limit, so an aggressive policy can command thousands of N m.
FR3_TORQUE_LIMITS = (87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0)


def get_fr3_hand_spec_torque_limited() -> mujoco.MjSpec:
  """``get_fr3_hand_spec`` with the arm position actuators clipped to the FR3 torque limits."""
  spec = get_fr3_hand_spec()
  for joint, limit in zip(ARM_JOINTS, FR3_TORQUE_LIMITS, strict=True):
    act = spec.actuator(joint)
    act.forcerange = (-limit, limit)
    act.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
  return spec


def get_fr3_hand_cfg(torque_limited: bool = False) -> EntityCfg:
  """Phase 1-2 tasks use the Menagerie actuators as they are; the Phase 3 safe tasks use
  ``torque_limited=True``."""
  return EntityCfg(
    init_state=HOME_KEYFRAME,
    collisions=(COLLISION,),
    spec_fn=get_fr3_hand_spec_torque_limited if torque_limited else get_fr3_hand_spec,
    articulation=ARTICULATION,
  )
