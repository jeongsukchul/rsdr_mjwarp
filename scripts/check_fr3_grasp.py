"""Scripted grasp on Rsdr-FR3-PickCube: can the robot pick the cube at all?

Moves the grasp site above the cube, descends, closes the gripper and lifts, through the
env's own action interface (joint-position actions), with arm targets from damped
least-squares IK on a CPU copy of the model. Prints cube height, finger opening and
pad-cube contacts per phase, for a few worlds and xi values.

  .venv/bin/python scripts/check_fr3_grasp.py [--num-envs 4] [--xi 1 1 1 1]
"""

from __future__ import annotations

import argparse

import mujoco
import numpy as np
import torch

DEVICE = "cuda:0"


def ik(m, d, site_id, qadr, target_pos, target_mat, q0, iters=200):
  """Position + orientation DLS IK for the arm joints (others held)."""
  d.qpos[:] = q0
  for _ in range(iters):
    mujoco.mj_kinematics(m, d)
    mujoco.mj_comPos(m, d)
    err_p = target_pos - d.site_xpos[site_id]
    cur = d.site_xmat[site_id].reshape(3, 3)
    r = target_mat @ cur.T
    err_r = 0.5 * np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    err = np.concatenate([err_p, err_r])
    if np.linalg.norm(err) < 1e-5:
      break
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    mujoco.mj_jacSite(m, d, jp, jr, site_id)
    j = np.vstack([jp, jr])[:, qadr]
    dq = j.T @ np.linalg.solve(j @ j.T + 1e-4 * np.eye(6), err)
    d.qpos[qadr] += dq
  return d.qpos[qadr].copy(), float(np.linalg.norm(err_p))


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--num-envs", type=int, default=4)
  ap.add_argument("--xi", type=float, nargs=4, default=None, help="cube_mass, pad_friction, damping, kp")
  ap.add_argument("--align", action="store_true", help="vertical hand yawed to the cube")
  ap.add_argument("--task", choices=("ref", "mjlab"), default="ref", help="ref: integrated delta actions (Rsdr-FR3-PickCube)")
  ap.add_argument("--grasp-bonus", type=float, default=0.0, help="ref task: weight of the box_grasped term")
  ap.add_argument("--grasp-dz", type=float, default=0.0, help="grasp site height above the cube center")
  args = ap.parse_args()

  import mjlab.tasks  # noqa: F401
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import RslRlVecEnvWrapper

  from rsdr_mjwarp.assets.fr3_hand import ACTION_SCALE, ARM_JOINTS, GRASP_SITE, HOME_ARM_QPOS, PAD_GEOMS
  from rsdr_mjwarp.attach.adapters.fr3 import Fr3DynamicsAdapter
  from rsdr_mjwarp.attach.terms import RsdrEnvState
  from rsdr_mjwarp.tasks.fr3 import REF_ACTION_SCALE, fr3_pick_cube_env_cfg, fr3_pick_cube_ref_env_cfg

  adapter = Fr3DynamicsAdapter()
  if args.task == "ref":
    cfg = fr3_pick_cube_ref_env_cfg(adapter=adapter, grasp_bonus=args.grasp_bonus)
  else:
    cfg = fr3_pick_cube_env_cfg(adapter=adapter)
  cfg.scene.num_envs = args.num_envs
  cfg.observations["actor"].enable_corruption = False
  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=DEVICE))
  u = env.unwrapped
  u.rsdr = RsdrEnvState(u, adapter, "consistent")
  n = args.num_envs
  ids = torch.arange(n, device=DEVICE)
  if args.xi is not None:
    u.rsdr.apply_now(u, torch.tensor([args.xi] * n, device=DEVICE), ids)
  env.reset()

  m = u.sim.mj_model
  d = mujoco.MjData(m)
  names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_SITE, i) for i in range(m.nsite)]
  site_id = next(i for i, s in enumerate(names) if s.endswith(GRASP_SITE))
  jnames = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(m.njnt)]
  arm_j = [next(i for i, s in enumerate(jnames) if s.endswith(j)) for j in ARM_JOINTS]
  qadr = np.array([m.jnt_qposadr[j] for j in arm_j])
  gids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, g) for g in PAD_GEOMS]
  if min(gids) < 0:
    gnames = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or "" for i in range(m.ngeom)]
    gids = [next(i for i, s in enumerate(gnames) if s.endswith(g)) for g in PAD_GEOMS]
  print("model: nq", m.nq, "ngeom", m.ngeom, "site", names[site_id])

  robot, cube = u.scene["robot"], u.scene["cube"]
  env_origin = u.scene.env_origins.cpu().numpy()
  cube_w = cube.data.root_link_pos_w.cpu().numpy()
  cube_local = cube_w - env_origin
  # Joint-position action: target = default + scale * a.
  act_names = list(u.action_manager.get_term("joint_pos")._joint_names) if hasattr(u.action_manager.get_term("joint_pos"), "_joint_names") else None
  print("action joints:", act_names)
  q_home = np.zeros(m.nq)
  q_home[qadr] = HOME_ARM_QPOS
  mujoco.mj_kinematics(m, d)
  d.qpos[:] = q_home
  mujoco.mj_kinematics(m, d)
  down = d.site_xmat[site_id].reshape(3, 3).copy()
  print("home grasp site (robot frame):", d.site_xpos[site_id].round(3), "z axis:", down[:, 2].round(3))

  # Hand exactly vertical, yawed to the cube's nearest face (cube yaw mod 90 deg).
  zdown = down.copy()
  zdown[:, 2] = np.array([0.0, 0.0, -1.0])
  x = down[:, 0] - down[:, 0] @ zdown[:, 2] * zdown[:, 2]
  zdown[:, 0] = x / np.linalg.norm(x)
  zdown[:, 1] = np.cross(zdown[:, 2], zdown[:, 0])
  q = cube.data.root_link_quat_w.cpu().numpy()  # wxyz
  cube_yaw = np.arctan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
  rel = (cube_yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4
  print("cube yaw (deg):", np.degrees(cube_yaw).round(1), "hand yaw offset:", np.degrees(rel).round(1) if args.align else 0)

  def rz(t):
    c, s_ = np.cos(t), np.sin(t)
    return np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]])

  def arm_action(target_local):
    a = np.zeros((n, 8), dtype=np.float32)
    errs = []
    for k in range(n):
      rot = rz(rel[k]) @ zdown if args.align else down
      q, e = ik(m, d, site_id, qadr, target_local[k], rot, q_home)
      a[k, :7] = q if args.task == "ref" else (q - np.array(HOME_ARM_QPOS)) / ACTION_SCALE[ARM_JOINTS[0]]
      errs.append(e)
    return a, max(errs)

  # Robot base at the env origin (FR3 entity root at 0).
  above = cube_local + np.array([0, 0, 0.12])
  at = cube_local + np.array([0, 0, args.grasp_dz])
  lift = cube_local + np.array([0, 0, 0.25])
  plans = []
  # ref: a = desired absolute joint targets, turned into integrated steps of at most 0.04.
  for name, tgt, grip, steps in (("pregrasp", above, 1.0, 60), ("descend", at, 1.0, 60), ("close", at, -1.0, 40), ("lift", lift, -1.0, 100)):
    a, e = arm_action(tgt)
    a[:, 7] = grip  # absolute gripper command in both tasks: 1 open, -1 closed
    plans.append((name, torch.tensor(a, device=DEVICE), steps, e))

  term = u.action_manager.get_term("joint_pos")
  rm = u.reward_manager
  for name, a, steps, e in plans:
    max_abs = 0.0
    rsum = torch.zeros(n, len(rm.active_terms), device=DEVICE)
    for _ in range(steps):
      act = a.clone()
      if args.task == "ref":  # arm: integrated steps of at most 0.04 rad toward the IK targets
        act[:, :7] = torch.clamp((a[:, :7] - term.target) / REF_ACTION_SCALE, -1.0, 1.0)
      max_abs = max(max_abs, float(act[:, :7].abs().max()))
      env.step(act)
      rsum += rm.term_rewards / u.step_dt
    print(f"  rewards/step (mean over worlds) {dict(zip(rm.active_terms, (rsum.mean(0) / steps).cpu().numpy().round(3)))}")
    pad_cube = 0
    cz = (cube.data.root_link_pos_w[:, 2] - u.scene.env_origins[:, 2]).cpu().numpy()
    site = robot.data.site_pos_w[:, robot.find_sites(GRASP_SITE)[0]].squeeze(1).cpu().numpy() - env_origin
    fj = robot.data.joint_pos[:, robot.find_joints(("finger_joint1", "finger_joint2"), preserve_order=True)[0]].cpu().numpy()
    # contacts of world 0 from the warp data
    con = u.sim.data
    try:
      geom = con.contact.geom.cpu().numpy() if hasattr(con.contact.geom, "cpu") else con.contact.geom.numpy()
      world = con.contact.worldid.numpy() if not hasattr(con.contact.worldid, "cpu") else con.contact.worldid.cpu().numpy()
      ncon = int(con.nacon.numpy()[0]) if not hasattr(con.nacon, "cpu") else int(con.nacon.cpu().numpy()[0])
      geom, world = geom[:ncon], world[:ncon]
      cube_geoms = set(np.nonzero(m.geom_bodyid == m.body(cube_body_name(m)).id)[0].tolist())
      pad_cube = int(sum(1 for (g1, g2), w in zip(geom, world) if w == 0 and ((g1 in gids and g2 in cube_geoms) or (g2 in gids and g1 in cube_geoms))))
    except Exception as ex:  # noqa: BLE001
      pad_cube = f"n/a ({type(ex).__name__}: {ex})"
    print(
      f"{name:9s} ik_err {e:.4f} |a|max {max_abs:.2f}  cube_z {np.round(cz, 3)}  site-cube {np.round(np.linalg.norm(site - (cube.data.root_link_pos_w.cpu().numpy() - env_origin), axis=1), 3)}"
      f"  fingers {np.round(fj.mean(1), 4)}  pad-cube contacts(w0) {pad_cube}"
    )
  print("xi readback:", adapter.read(u).cpu().numpy().round(3))
  env.close()


def cube_body_name(m):
  names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) or "" for i in range(m.nbody)]
  return next(s for s in names if s.startswith("cube"))


if __name__ == "__main__":
  main()
