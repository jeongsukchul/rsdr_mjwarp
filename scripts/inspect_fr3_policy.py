"""Roll out a trained FR3 pick policy (nominal xi) and report what it does near the box.

  .venv/bin/python scripts/inspect_fr3_policy.py runs/fr3_box/.../model_750.pt [--num-envs 512]

Per env over one 300-step episode: closest grasp-site-to-box distance, whether the
reference ``reached_box`` condition (< 1.2 cm) fired, finger opening and gripper target
at the closest approach, max box height, floor contact fraction.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict

import numpy as np
import torch

DEVICE = "cuda:0"


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("checkpoint")
  ap.add_argument("--task", default="Rsdr-FR3-PickCube")
  ap.add_argument("--num-envs", type=int, default=512)
  ap.add_argument("--sampler", default="nominal", help="nominal (NoDR) | uniform (UDR) | gmmvi (RSDR)")
  args = ap.parse_args()

  import mjlab.tasks  # noqa: F401
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import RslRlVecEnvWrapper
  from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

  from rsdr_mjwarp.assets.fr3_hand import GRASP_SITE

  env_cfg = load_env_cfg(args.task)
  env_cfg.scene.num_envs = args.num_envs
  agent_cfg = load_rl_cfg(args.task)
  agent_cfg.rsdr.eval_interval = 0
  agent_cfg.rsdr.sampler = args.sampler  # must match the checkpoint's sampler state
  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=env_cfg, device=DEVICE), clip_actions=agent_cfg.clip_actions)
  runner = load_runner_cls(args.task)(env, asdict(agent_cfg), device=DEVICE)
  runner.load(args.checkpoint)
  policy = runner.get_inference_policy(device=DEVICE)

  u = env.unwrapped
  robot, box = u.scene["robot"], u.scene["cube"]
  site = robot.find_sites(GRASP_SITE)[0]
  fingers = robot.find_joints(("finger_joint1",), preserve_order=True)[0]
  term = u.action_manager.get_term("joint_pos")
  sensor = u.scene["ee_ground_collision"]
  obs, _ = env.reset()
  n = args.num_envs
  T = int(env.max_episode_length) - 1
  dist = torch.zeros(T, n, device=DEVICE)
  finger = torch.zeros(T, n, device=DEVICE)
  grip_target = torch.zeros(T, n, device=DEVICE)
  box_z = torch.zeros(T, n, device=DEVICE)
  floor = torch.zeros(T, n, device=DEVICE)
  raw_grip = torch.zeros(T, n, device=DEVICE)
  with torch.inference_mode():
    for t in range(T):
      a = policy(obs)
      raw_grip[t] = a[:, -1]
      obs, _, _, _ = env.step(a)
      p_site = robot.data.site_pos_w[:, site].squeeze(1)
      p_box = box.data.root_link_pos_w
      dist[t] = torch.norm(p_site - p_box, dim=-1)
      finger[t] = robot.data.joint_pos[:, fingers].squeeze(1)
      grip_target[t] = torch.clamp(0.02 + 0.02 * a[:, -1], 0.0, 0.04)  # absolute gripper command
      box_z[t] = p_box[:, 2] - u.scene.env_origins[:, 2]
      floor[t] = torch.any(sensor.data.found > 0, dim=-1).float()
  closest = dist.argmin(0)
  idx = torch.arange(n, device=DEVICE)
  q = lambda x: np.percentile(x.cpu().numpy(), [10, 50, 90]).round(4)  # noqa: E731
  print(f"closest site-box distance p10/50/90: {q(dist.min(0).values)}")
  print(f"reached (< 1.2 cm) fraction: {(dist.min(0).values < 0.012).float().mean():.3f}")
  print(f"finger opening at closest p10/50/90: {q(finger[closest, idx])}")
  print(f"gripper target at closest p10/50/90: {q(grip_target[closest, idx])}")
  print(f"gripper target over time (median every 30 steps): {[round(float(grip_target[t].median()), 4) for t in range(0, T, 30)]}")
  print(f"raw gripper action over time (mean every 30 steps): {[round(float(raw_grip[t].mean()), 3) for t in range(0, T, 30)]}")
  print(f"site-box distance over time (median every 30 steps): {[round(float(dist[t].median()), 4) for t in range(0, T, 30)]}")
  print(f"max box height p10/50/90: {q(box_z.max(0).values)}")
  print(f"floor contact fraction of steps: {floor.mean():.3f}")
  env.close()


if __name__ == "__main__":
  main()
