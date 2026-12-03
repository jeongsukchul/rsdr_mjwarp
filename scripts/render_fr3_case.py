"""Record trained FR3 pick policies at one fixed xi for report media (replayed in MuJoCo / Blender).

Every policy runs one episode in N worlds that all hold the same xi (seeded resets, so world
k starts from the same cube / target pose for every policy). One pass per policy records, for
all worlds and steps, qpos, the lift target and the cube height, plus success (the
lift_height command's at_goal at any step) and whether the cube is still lifted at the end.
MJWarp rollouts are not bit-reproducible across runs, so the showcase world is chosen from
these recorded trajectories (default: first world where every policy matches its majority
outcome and a successful policy still holds the cube at the end) and replayed from them:
MuJoCo-native frames here (CPU mujoco.Renderer), Blender via blender_pipeline/ (USD).

  MUJOCO_GL=egl .venv/bin/python scripts/render_fr3_case.py \
      --policy UDR=uniform=runs/fr3_tanh_long/.../udr_s0/model_1999.pt \
      --policy RSDR=gmmvi=runs/fr3_tanh_long/.../rsdr_s0/model_1999.pt \
      --xi 5.5 0.6 1.0 1.0 --out /path/to/media/fr3_pick_hard

Output: <NAME>_traj.npz (chosen world), scene.mjb, summary.json,
mujoco_side_by_side.mp4 / .gif, mujoco_keyframes.png.
"""

from __future__ import annotations

import argparse
import copy
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

DEVICE = "cuda:0"


def load_policy(task: str, ckpt: str, sampler: str):
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import RslRlVecEnvWrapper
  from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

  env_cfg = load_env_cfg(task)
  env_cfg.scene.num_envs = 4
  agent_cfg = load_rl_cfg(task)
  agent_cfg.rsdr.eval_interval = 0
  agent_cfg.rsdr.eval_at_start = False
  agent_cfg.rsdr.sampler = sampler
  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=env_cfg, device=DEVICE), clip_actions=agent_cfg.clip_actions)
  runner = load_runner_cls(task)(env, asdict(agent_cfg), device=DEVICE)
  runner.load(ckpt)
  return runner.get_inference_policy(device=DEVICE), env


def make_env(task: str, xi: np.ndarray, n: int):
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import RslRlVecEnvWrapper
  from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

  from rsdr_mjwarp.attach.adapters import ADAPTERS
  from rsdr_mjwarp.attach.terms import RsdrEnvState

  agent_cfg = load_rl_cfg(task)
  cfg = copy.deepcopy(load_env_cfg(task))
  cfg.scene.num_envs = n
  for group in cfg.observations.values():
    group.enable_corruption = False
  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=DEVICE))
  u = env.unwrapped
  adapter = ADAPTERS[agent_cfg.rsdr.adapter]()
  state = RsdrEnvState(u, adapter, agent_cfg.rsdr.set_const_mode)
  u.rsdr = state
  state.apply_now(u, torch.as_tensor(np.tile(xi, (n, 1)), dtype=torch.float32, device=env.device), torch.arange(n, device=env.device))
  return env, adapter


@torch.inference_mode()
def rollout(env, policy, seed: int) -> dict[str, np.ndarray]:
  """One episode in every world; qpos / target are the state shown at each step (before acting)."""
  u = env.unwrapped
  term = u.command_manager.get_term("lift_height")
  cube = u.scene["cube"]
  T, n = int(env.max_episode_length), env.num_envs
  torch.manual_seed(seed)
  obs, _ = env.reset()
  origin = u.scene.env_origins.clone()
  reached = torch.zeros(n, dtype=torch.bool, device=env.device)
  first = torch.full((n,), -1, dtype=torch.long, device=env.device)
  qpos, target, z = [], [], []
  for t in range(T):
    qpos.append(u.sim.data.qpos.clone())
    target.append(term.target_pos.clone())
    z.append(cube.data.root_link_pos_w[:, 2] - origin[:, 2])
    obs, _, _, _ = env.step(policy(obs))
    if t < T - 1:
      at = term.metrics["at_goal"] > 0.5
      first = torch.where(at & ~reached, torch.full_like(first, t), first)
      reached |= at
  # z[-1] is the state before the last (time-out) step; the step after it resets the env.
  return {"success": reached.cpu().numpy(), "first": first.cpu().numpy(), "z": torch.stack(z).cpu().numpy(),
          "qpos": torch.stack(qpos).cpu().numpy(), "target": torch.stack(target).cpu().numpy(),
          "origin": origin.cpu().numpy(), "robot_base": u.scene["robot"].data.root_link_pos_w.cpu().numpy()}


def replay_frames(model, traj: dict, width: int, height: int, cam: dict) -> np.ndarray:
  """MuJoCo-native frames from recorded qpos, in the world's local frame (CPU renderer)."""
  import mujoco

  m = copy.copy(model)
  m.vis.global_.offwidth, m.vis.global_.offheight = width, height
  m.mat_reflectance[:] = 0.0
  data = mujoco.MjData(m)
  cube_adr = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "cube/cube_joint")]
  data.mocap_pos[0] = traj["robot_base"] - traj["env_origin"]
  r = mujoco.Renderer(m, height=height, width=width)
  c = mujoco.MjvCamera()
  mujoco.mjv_defaultFreeCamera(m, c)
  c.lookat[:], c.distance, c.elevation, c.azimuth = cam["lookat"], cam["distance"], cam["elevation"], cam["azimuth"]
  frames = []
  for q, tgt in zip(traj["qpos"], traj["target"]):
    data.qpos[:] = q
    data.qpos[cube_adr:cube_adr + 3] -= traj["env_origin"]
    mujoco.mj_kinematics(m, data)
    r.update_scene(data, camera=c)
    s = r.scene
    if s.ngeom < s.maxgeom:  # lift target: orange sphere
      mujoco.mjv_initGeom(s.geoms[s.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.02, 0, 0]),
                          tgt - traj["env_origin"], np.eye(3).ravel(), np.array([1.0, 0.45, 0.05, 0.7], np.float32))
      s.ngeom += 1
    frames.append(r.render().copy())
  r.close()
  return np.stack(frames)


def label(img: np.ndarray, text: str, sub: str, font_path: str) -> np.ndarray:
  from PIL import Image, ImageDraw, ImageFont

  im = Image.fromarray(img)
  d = ImageDraw.Draw(im)
  f1 = ImageFont.truetype(font_path, size=max(18, img.shape[0] // 20), index=1)
  f2 = ImageFont.truetype(font_path, size=max(14, img.shape[0] // 30), index=1)
  pad = img.shape[0] // 40
  d.rectangle([0, 0, img.shape[1], pad * 3 + f1.size + f2.size], fill=(255, 255, 255))
  d.text((pad, pad), text, fill=(31, 58, 95), font=f1)
  d.text((pad, pad * 2 + f1.size), sub, fill=(80, 80, 80), font=f2)
  return np.asarray(im)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--task", default="Rsdr-FR3-PickCube-IntGrip-Tanh")
  ap.add_argument("--policy", action="append", required=True, help="NAME=SAMPLER=CHECKPOINT")
  ap.add_argument("--xi", type=float, nargs="+", required=True)
  ap.add_argument("--num-worlds", type=int, default=64)
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--world", type=int, default=None, help="world to show (default: representative)")
  ap.add_argument("--width", type=int, default=640)
  ap.add_argument("--height", type=int, default=480)
  ap.add_argument("--lookat", type=float, nargs=3, default=(0.30, -0.03, 0.22))
  ap.add_argument("--distance", type=float, default=1.35)
  ap.add_argument("--elevation", type=float, default=-24.0)
  ap.add_argument("--azimuth", type=float, default=125.0)
  ap.add_argument("--font", default="/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")
  ap.add_argument("--caption", default="", help="sub-caption under each name (xi description)")
  ap.add_argument("--out", required=True)
  args = ap.parse_args()

  import mediapy
  import mujoco

  import mjlab.tasks  # noqa: F401

  out = Path(args.out)
  out.mkdir(parents=True, exist_ok=True)
  xi = np.asarray(args.xi, np.float32)
  specs = [p.split("=", 2) for p in args.policy]
  env, adapter = make_env(args.task, xi, args.num_worlds)
  readback = adapter.read(env.unwrapped).cpu().numpy()
  assert np.allclose(readback, xi, atol=1e-5), readback[:2]
  model = env.unwrapped.sim.mj_model
  mujoco.mj_saveModel(model, str(out / "scene.mjb"))
  res = {}
  for name, sampler, ckpt in specs:
    pol, tmp = load_policy(args.task, ckpt, sampler)
    tmp.close()
    res[name] = rollout(env, pol, args.seed)
    r = res[name]
    r["held"] = r["z"][-1] > 0.1
    print(f"{name}: success {r['success'].mean():.3f}, cube still lifted at the end {r['held'].mean():.3f} over {args.num_worlds} worlds")
  env.close()

  names = [s[0] for s in specs]
  if args.world is None:
    ok = np.ones(args.num_worlds, bool)
    for k in names:
      maj = res[k]["success"].mean() >= 0.5
      ok &= res[k]["success"] == maj
      if maj:
        ok &= res[k]["held"]
    if not ok.any():
      world = 0
    else:  # among the candidates, the one whose successful policies keep the cube lifted longest
      lifted = sum((res[k]["z"] > 0.1).mean(0) for k in names if res[k]["success"].mean() >= 0.5)
      cand = np.flatnonzero(ok)
      world = int(cand[np.argmax(np.asarray(lifted)[cand])]) if np.ndim(lifted) else int(cand[0])
    print(f"candidate worlds {int(ok.sum())} of {args.num_worlds}")
  else:
    world = args.world
  print("show world", world, {k: (bool(res[k]["success"][world]), bool(res[k]["held"][world])) for k in names})

  cam = {"lookat": list(args.lookat), "distance": args.distance, "elevation": args.elevation, "azimuth": args.azimuth}
  summary = {"xi": xi.tolist(), "xi_names": list(getattr(adapter.domain, "names", ())), "seed": args.seed,
             "num_worlds": args.num_worlds, "world": world, "camera": cam, "policies": {}}
  videos = {}
  for (name, _, ckpt) in specs:
    r = res[name]
    traj = {"qpos": r["qpos"][:, world], "target": r["target"][:, world], "env_origin": r["origin"][world],
            "robot_base": r["robot_base"][world]}
    np.savez(out / f"{name}_traj.npz", **traj, dt=0.02, success=bool(r["success"][world]),
             first_success_step=int(r["first"][world]))
    videos[name] = replay_frames(model, traj, args.width, args.height, cam)
    summary["policies"][name] = {
      "checkpoint": ckpt, "success_rate": float(r["success"].mean()), "held_at_end_rate": float(r["held"].mean()),
      "shown_success": bool(r["success"][world]), "shown_held_at_end": bool(r["held"][world]),
      "shown_first_success_step": int(r["first"][world]),
      "cube_height_shown": r["z"][:, world].round(4).tolist(),
    }
  (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))

  tiles = []
  for name in names:
    p = summary["policies"][name]
    sub = f"{args.caption}  |  이 ξ의 {args.num_worlds}회 중 목표 도달 {p['success_rate'] * 100:.0f}%"
    tiles.append(np.stack([label(f, name, sub, args.font) for f in videos[name]]))
  side = np.concatenate(tiles, axis=2)
  mediapy.write_video(out / "mujoco_side_by_side.mp4", side, fps=50)
  mediapy.write_video(out / "mujoco_side_by_side.gif", side[::3, ::2, ::2], fps=50 // 3, codec="gif")
  ts = [0, 60, 120, 180, 240, len(side) - 1]
  mediapy.write_image(out / "mujoco_keyframes.png", np.concatenate([np.concatenate([videos[n][t] for t in ts], 1) for n in names], 0))
  print("wrote", out)


if __name__ == "__main__":
  main()
