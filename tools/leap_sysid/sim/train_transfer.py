"""Simulation-only LEAP transfer. Run from the repo root with the LEAP training scripts."""
import argparse
from dataclasses import dataclass
from functools import partial
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, register_mjlab_task

from rsdr_mjwarp.assets.leap import JOINTS, hand_spec
from rsdr_mjwarp.tasks.leap import critic_state

ROOT = Path(__file__).resolve().parents[3]
TICK = math.tau / 4096
DT = 0.005
STEP = 7
TASK = "Rsdr-LeapCubeRotateZAxis-Transfer"


def fitted_hand(params):
    spec = hand_spec()
    if tuple(a.target for a in spec.actuators) != JOINTS:
        raise ValueError("unexpected actuator order")
    for j, act in enumerate(spec.actuators):
        kp, damping, friction, bias = params[:, j]
        act.gainprm[0] = kp
        act.biasprm[:2] = (bias, -kp)
        joint = spec.joint(act.target)
        joint.damping[0] = damping
        joint.frictionloss = friction
    return spec


def step_goal(last, raw, home, low, high, incremental):
    # Internal units are encoder ticks. The previous command already includes all limits.
    move = raw.tanh()
    request = last + (STEP * move).round() if incremental else ((home + 0.6 * move) / TICK).round()
    return (last + (request - last).clamp(-STEP, STEP)).clamp(low, high)


class TransferAction(JointPositionAction):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        if tuple(self.target_names) != JOINTS:
            raise ValueError("joint order mismatch")
        limits = self._entity.data.joint_pos_limits / TICK
        self.low, self.high = limits[..., 0].ceil(), limits[..., 1].floor()
        self.goal = (self.offset / TICK).round().clamp(self.low, self.high)
        self.prior = self.goal.clone()
        self.profile = self.goal.clone()
        self.max_move = cfg.speed * DT
        self.delay = round(cfg.delay / DT)
        self.substep = 0

    def reset(self, env_ids=None):
        super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        q = self._entity.data.joint_pos[ids]
        start = (q / TICK).round().clamp(self.low[ids], self.high[ids])
        self.goal[ids] = self.prior[ids] = self.profile[ids] = start

    def process_actions(self, actions):
        self._raw_actions.copy_(actions)
        self.prior.copy_(self.goal)
        self.goal.copy_(step_goal(self.prior, actions, self.offset, self.low, self.high, self.cfg.incremental))
        self.substep = 0

    def apply_actions(self):
        target = self.prior if self.substep < self.delay else self.goal
        self.profile.add_((target - self.profile).clamp(-self.max_move, self.max_move))
        self._processed_actions.copy_(self.profile * TICK)
        self.substep += 1
        super().apply_actions()


@dataclass(kw_only=True)
class TransferCfg(JointPositionActionCfg):
    speed: float
    delay: float
    incremental: bool

    def build(self, env):
        return TransferAction(self, env)


def public_state(env, noise):
    action = env.action_manager.get_term("joints")
    q = env.scene["robot"].data.joint_pos
    if noise:
        q = q + torch.empty_like(q).uniform_(-noise, noise)
    return torch.cat((q, (action.goal * TICK - action.offset) / 0.6), -1)


def privileged_state(env):
    state = critic_state(env)
    state[:, :32] = public_state(env, 0)
    return state


def register(fit, incremental):
    import train_leap_shapes as shapes

    cfg, rl = load_env_cfg(shapes.TASK), load_rl_cfg(shapes.TASK)
    motor = json.loads(fit.read_text())
    params = np.array(motor["motor_fit"]["fitted"])
    speed, delay = motor["firmware_fit"]
    if (tuple(motor["joints"]) != JOINTS or params.shape != (4, 16)
            or not np.isfinite(params).all() or not (params[:3] > 0).all()
            or not (0 < speed < 1000 and 0 <= delay < 0.05)):
        raise ValueError("invalid SysID fit")
    cfg.scene.entities["robot"].spec_fn = partial(fitted_hand, params)
    cfg.sim.mujoco.timestep, cfg.decimation = DT, 10
    cfg.actions["joints"] = TransferCfg(entity_name="robot", actuator_names=JOINTS, scale=0.6,
                                        speed=speed, delay=delay, incremental=incremental)
    cfg.observations["actor"].terms["proprio"].func = public_state
    cfg.observations["critic"].terms["state"].func = privileged_state
    register_mjlab_task(TASK, cfg, cfg, rl)
    shapes.TASK = TASK
    return dict(fit_sha256=hashlib.sha256(fit.read_bytes()).hexdigest(), step_ticks=STEP,
                mode="delta" if incremental else "absolute", speed=speed, delay_s=round(delay / DT) * DT,
                simulation_only=True, control_s=0.05)


def main():
    sys.path.insert(0, str(ROOT / "scripts"))
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("stage", choices=("teacher", "test", "student", "attempts"))
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--mode", choices=("delta", "absolute"), required=True)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--eval-size", type=int, default=1024)
    parser.add_argument("--eval-seed", type=int, default=122705)
    parser.add_argument("--poses", type=Path)
    args, other = parser.parse_known_args()
    import train_leap_shapes as shapes
    contract = register(args.fit, args.mode == "delta")
    print("Transfer", contract, flush=True)
    if args.stage in ("teacher", "student"):
        sys.argv = [sys.argv[0], "--out", str(args.result), *other]
        args.result.parent.mkdir(parents=True, exist_ok=True)
        with args.result.with_suffix(".transfer.json").open("x") as dst:
            json.dump(contract, dst, indent=2)
        if args.stage == "teacher":
            shapes.main()
        else:
            import train_leap_icrl as icrl
            if args.mode != "delta" or not args.checkpoint:
                parser.error("distillation requires a delta teacher")
            if json.loads(args.checkpoint.parent.with_suffix(".transfer.json").read_text()) != contract:
                raise ValueError("teacher contract mismatch")
            # Distinguish incremental weights from legacy absolute S14 at load time.
            icrl.CONFIG["s14_delta7"] = icrl.CONFIG["s14"]
            sys.argv += [str(args.checkpoint), "--method", "s14_delta7"]
            icrl.main()
    else:
        if other or not args.checkpoint:
            parser.error("evaluation requires a checkpoint and no extra arguments")
        if args.stage == "test":
            import eval_leap_rotate as ev
            ev.TASK = TASK
            result = ev.evaluate(args.checkpoint, args.eval_size, args.eval_seed, trace=args.poses)
        else:
            import eval_leap_icrl as ev
            from rsdr_mjwarp.rl.leap_icrl import CONFIG
            CONFIG["s14_delta7"] = CONFIG["s14"]
            ev.TASK, ev.actor_state = TASK, public_state
            ev.evaluate(argparse.Namespace(checkpoint=args.checkpoint, worlds=args.eval_size,
                                           seed=args.eval_seed, attempts=4, out=args.result))
            result = json.loads(args.result.read_text())
        result["transfer"] = contract
        print(json.dumps(result))
        args.result.write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
