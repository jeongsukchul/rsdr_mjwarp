"""First-attempt S14 commands on the standard cube task. Simulation only."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

from rsdr_mjwarp.attach.adapters.leap import LeapDynamicsAdapter
from rsdr_mjwarp.rl.leap_icrl import TrialStudent
from rsdr_mjwarp.rl.runner import make_sampler
from rsdr_mjwarp.rl.vecenv import RsdrVecEnv
from rsdr_mjwarp.tasks.leap import JOINTS

TASK = "Rsdr-LeapCubeRotateZAxis"


@torch.inference_mode()
def run(weights, folder, worlds, seed, steps=(0, 7)):
    cfg, rl = load_env_cfg(TASK), load_rl_cfg(TASK)
    cfg.scene.num_envs = worlds
    cfg.seed = rl.seed = rl.rsdr.sampler_seed = seed
    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    try:
        adapter = LeapDynamicsAdapter()
        wrapped = RslRlVecEnvWrapper(env, clip_actions=rl.clip_actions)
        vec = RsdrVecEnv(wrapped, rl.rsdr, make_sampler(rl.rsdr, adapter.domain), adapter)
        vec.state.pending.zero_()
        saved = torch.load(weights, map_location="cpu", weights_only=True)
        assert saved["method"] == "s14" and env.step_dt == 0.05 and env.max_episode_length == 500
        policy = TrialStudent("s14").to(env.device).eval()
        policy.load_state_dict(saved["student"])
        robot = env.scene["robot"]
        assert tuple(robot.joint_names) == tuple(JOINTS)
        home = robot.data.default_joint_pos.clone()
        scale = cfg.actions["joints"].scale
        assert scale == 0.6
        for step in steps:
            torch.manual_seed(seed + 100)
            rng = torch.Generator(device=env.device).manual_seed(seed + 300)
            obs, _ = wrapped.reset()
            initial = torch.cat((robot.data.joint_pos, env.scene["cube"].data.root_link_pos_w,
                                 env.scene["cube"].data.root_link_quat_w, obs["actor"]), -1)
            if step == steps[0]:
                reference = initial.clone()
            else:
                torch.testing.assert_close(initial, reference, atol=0, rtol=0)
            live = torch.ones(worlds, device=env.device, dtype=torch.bool)
            done = torch.ones_like(live)
            turns = torch.zeros(worlds, device=env.device)
            hist = None
            records = []
            poses = []
            prev = torch.zeros_like(home)
            for _ in range(500):
                public = torch.cat([obs["actor"], robot.data.joint_vel], -1)
                hist = policy.append_trial(hist, public, done)
                cond, hist = policy.trial_condition(hist)
                action = policy.sample(cond, rng)
                raw = action.tanh()
                if step:
                    # Feed the actually applied command into the next observation via the action manager.
                    delta = step * np.pi / (2048 * scale)
                    target = prev + (raw - prev).clamp(-delta, delta)
                    action = torch.atanh(target.clamp(-0.999999, 0.999999))
                goal = action.tanh()
                cube = env.scene["cube"].data
                ref = env.sim.model.qpos0[:, robot.indexing.joint_q_adr.long()]
                poses.append(torch.cat((robot.data.joint_pos - ref,
                                        cube.root_link_pos_w - env.scene.env_origins,
                                        cube.root_link_quat_w), dim=1))
                records.append(torch.stack((home + scale * raw, home + scale * goal,
                                            robot.data.joint_pos, live[:, None].expand_as(goal))))
                obs, _, done, _ = wrapped.step(action)
                prev = torch.where(done.bool()[:, None], 0.0, goal)
                turns += env.reward_manager.get_term("spin").where(live, 0.0) / (2 * np.pi)
                live &= ~env.termination_manager.get_term("drop")
            raw, goal, q, valid = torch.stack(records, dim=1).cpu().numpy()
            success = live & (turns >= 1)
            tag = {0: "stock", 7: "bounded"}.get(step, f"sim{step}")
            print(seed, tag, "held", int(live.sum()), "turned", int(success.sum()), flush=True)
            np.savez_compressed(folder / f"{tag}_{seed}.npz", raw=raw, goal=goal, q=q,
                                pose=torch.stack(poses).cpu().numpy(),
                                valid=valid[:, :, 0].astype(bool), held=live.cpu().numpy(),
                                turns=turns.cpu().numpy(), success=success.cpu().numpy(),
                                seed=seed, hz=20, step=step,
                                weights_sha=hashlib.sha256(weights.read_bytes()).hexdigest())
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--worlds", type=int, default=256)
    parser.add_argument("--sweep", action="store_true", help="Simulation only: vary the command slew limit")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    for seed in [122701, 122702, 122703]:
        run(args.weights, args.out, args.worlds, seed, (0, 7, 14, 28, 56, 112) if args.sweep else (0, 7))
