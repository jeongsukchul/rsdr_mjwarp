"""Run archived LEAP cube-rotation actors and record the actuator operating range."""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

from collision_model import JOINTS, ROOT

sys.path.insert(0, str(ROOT / "scripts"))
import eval_leap_rotate as evaluator


def probe(checkpoint, worlds, seed, out, profile):
    base_env = evaluator.ManagerBasedRlEnv
    instances = []

    class InstrumentedEnv(base_env):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            robot = self.scene["robot"]
            if tuple(robot.joint_names) != JOINTS:
                raise ValueError("CubeRotateZ joint order differs from the SysID hand")
            self.q_index = robot.indexing.joint_q_adr.long()
            self.v_index = robot.indexing.joint_v_adr.long()
            self.ctrl_index = robot.indexing.ctrl_ids.long()
            self.records = []
            self.physics_tick = 0
            self.profile_state = None
            self.delay_line = []
            instances.append(self)
            self.physics_step = self.sim.step
            self.sim.step = self.measure_substep

        def measure_substep(self):
            data = self.sim.data
            q = data.qpos[:, self.q_index]
            goal = data.ctrl[:, self.ctrl_index].clone()
            # qpos0 is randomized by the task. These angles match the geometry
            # and are expressed relative to the zero used on the real hand.
            ref = self.sim.model.qpos0[:, self.q_index]
            applied = goal
            if profile:
                count = round(profile["profile_delay_s"] / self.physics_dt)
                max_step = profile["profile_rate_ticks_s"] * (math.tau/4096) * self.physics_dt
                if self.profile_state is None:
                    self.profile_state = q.clone()
                    self.delay_line = [q.clone() for _ in range(count)]
                if self.physics_tick % self.cfg.decimation == 0:
                    reset = self.episode_length_buf == 0
                    self.profile_state[reset] = q[reset]
                    for queued in self.delay_line:
                        queued[reset] = q[reset]
                self.delay_line.append(goal)
                delayed = self.delay_line.pop(0)
                self.profile_state += (delayed - self.profile_state).clamp(-max_step, max_step)
                applied = self.profile_state
                data.ctrl[:, self.ctrl_index] = applied
            self.records.append(torch.stack((q-ref, data.qvel[:, self.v_index], goal-ref, applied-ref)))
            self.physics_tick += 1
            self.physics_step()

    evaluator.ManagerBasedRlEnv = InstrumentedEnv
    out.mkdir(parents=True, exist_ok=True)
    try:
        summary = evaluator.evaluate(checkpoint, worlds, seed, trace=out / "task_trace.npz")
    finally:
        evaluator.ManagerBasedRlEnv = base_env
    env, = instances
    q, velocity, goal, applied = torch.stack(env.records, dim=1).cpu().numpy()
    with np.load(out / "task_trace.npz") as trace:
        valid = np.concatenate((np.ones((1, worlds), dtype=bool), trace["held"][:-1]), axis=0)
        turns = (trace["spin"] * valid).sum(axis=0) / math.tau
        success = trace["held"][-1] & (turns >= 1.0)
        if not np.isclose(np.mean(success), summary["survive_and_one_turn"]):
            raise ValueError("success labels do not match the stock evaluator")
        valid = np.repeat(valid, env.cfg.decimation, axis=0)
    if q.shape[:2] != valid.shape:
        raise ValueError("policy and physics traces are misaligned")
    np.savez_compressed(out / "actuators.npz", q=q, velocity=velocity, goal=goal, applied=applied,
                        success=success, valid=valid, turns=turns, dt=env.physics_dt,
                        decimation=env.cfg.decimation, names=np.array(JOINTS))
    summary.update(checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                   physics_dt=env.physics_dt, control_dt=env.step_dt, profile=profile,
                   successful_worlds=int(success.sum()))
    (out / "eval.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--worlds", type=int, default=128)
    p.add_argument("--seed", type=int, default=122212)
    p.add_argument("--profile-fit", type=Path)
    args = p.parse_args()
    profile = None
    if args.profile_fit:
        fit = json.loads(args.profile_fit.read_text())["motor_fit"]
        profile = {k: fit[k] for k in ("profile_delay_s", "profile_rate_ticks_s")}
    probe(args.checkpoint, args.worlds, args.seed, args.out, profile)


if __name__ == "__main__":
    main()
