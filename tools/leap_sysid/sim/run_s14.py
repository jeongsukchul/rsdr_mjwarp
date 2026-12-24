"""Short, unloaded S14 feedback trial with applied-goal readback."""

import argparse
import hashlib
import json
import math
import signal
import time
from dataclasses import replace
from pathlib import Path

import mujoco as mj
import numpy as np
import torch

from shadow import Policy, cfg, home
from staged_sysid import (
    HZ, MARGIN, ROOT, VELOCITY_STOP, Clearance, RecoveryGuard, StrictGuard, collect,
    limits_for, load_hand_model, predict_preparation, preparation, z,
)
from task_pose_sysid import ReversedThumbBus, design, screen_motion

COMMAND_HZ = 20
MAX_STEP = 7
PROFILE_SPEED = 5
ID14 = 14
VELOCITY_SCALE = .229 * math.tau / 60


class PathClearance(Clearance):
    def __init__(self, model, zero, scale):
        super().__init__(model, zero, scale)
        self.left, self.right = np.asarray([(a[0], b[0]) for a, b, _ in self.pairs]).T
        radii = model.geom_rbound
        bound = radii[self.left] + radii[self.right] + MARGIN + 1e-6
        self.bound_squared = np.where((radii[self.left] > 0) & (radii[self.right] > 0),
                                      bound ** 2, np.inf)

    def safe(self, ticks):
        self.data.qpos[:] = (ticks - self.zero) * self.scale
        # geom_xpos must correspond to this interpolated pose, not the preceding sample.
        mj.mj_forward(self.model, self.data)
        if self.data.ncon:
            return False
        # Discard pairs only when enclosing spheres are already farther than the margin.
        offset = self.data.geom_xpos[self.left] - self.data.geom_xpos[self.right]
        nearby = np.flatnonzero(np.einsum("ij,ij->i", offset, offset) <= self.bound_squared)
        return all(mj.mj_geomDistance(self.model, self.data, int(self.left[i]), int(self.right[i]),
                                      .2, None) >= MARGIN for i in nearby)


class LiveGuard(StrictGuard):
    def __init__(self, bounds, clearance):
        super().__init__(bounds)
        self.clearance = clearance

    def observe(self, rows, targets):
        super().observe(rows, targets)
        self.clearance.require_clear([row["traj"] for row in rows])


class Feedback:
    def __init__(self, weights, zero, scale, bounds, clearance):
        self.policy = Policy(weights)
        self.zero, self.scale = zero, scale
        self.guard = LiveGuard(bounds, clearance)
        self.clearance = clearance
        self.bounds = np.asarray(bounds)

    def path_clear(self, start, end):
        steps = max(1, math.ceil(np.max(np.abs(end - start)) / 12))
        return all(self.clearance.safe(start + (end - start) * k / steps)
                   for k in range(1, steps + 1))

    def reachable(self, measured, applied):
        low = np.maximum.reduce((self.bounds[:, 0], measured - 97, applied - MAX_STEP))
        high = np.minimum.reduce((self.bounds[:, 1], measured + 97, applied + MAX_STEP))
        z.require(np.all(low <= high), "no bounded S14 goal")
        return low, high

    def next_goal(self, rows, last, first):
        started = time.perf_counter()
        measured = np.asarray([r["q"] for r in rows])
        trajectory = np.asarray([r["traj"] for r in rows])
        applied = np.asarray([r["goal"] for r in rows])
        z.require(np.array_equal(applied, last), "previous applied goal readback changed")
        previous = ((applied - self.zero) * self.scale - home) / cfg["scale"]
        velocity = np.array([r["v"] for r in rows]) * VELOCITY_SCALE
        raw_action, radians = self.policy.step((measured - self.zero) * self.scale, velocity, previous, first)
        requested = self.zero + np.rint(radians / self.scale).astype(int)
        low, high = self.reachable(measured, applied)
        limited = np.clip(requested, low, high)
        for fraction in (1, .5, .25, 0):
            candidate = applied + np.rint((limited - applied) * fraction).astype(int)
            if (np.all((candidate >= low) & (candidate <= high))
                    and self.path_clear(measured, candidate) and self.path_clear(trajectory, candidate)):
                return candidate, dict(previous_applied_ticks=applied.tolist(),
                                       previous_action=previous.tolist(), raw_action=raw_action.tolist(),
                                       policy_request_ticks=requested.tolist(), target_ticks=candidate.tolist(),
                                       collision_fraction=fraction, compute_ms=(time.perf_counter()-started)*1000)
        raise RuntimeError("no collision-screened S14 goal, including hold")


def preview(model, controller, center, count):
    data = mj.MjData(model)
    model.opt.timestep = .01
    data.qpos[:] = (center - controller.zero) * controller.scale
    data.ctrl[:] = data.qpos
    current = center.copy()
    profile = data.qpos.copy()
    restricted, min_gap = 0, .2
    for step in range(count):
        q = controller.zero + np.rint(data.qpos / controller.scale).astype(int)
        v = np.rint(data.qvel / VELOCITY_SCALE).astype(int)
        traj = controller.zero + np.rint(profile / controller.scale).astype(int)
        rows = [dict(q=int(q[i]), v=int(v[i]), traj=int(traj[i]), goal=int(current[i])) for i in range(16)]
        current, frame = controller.next_goal(rows, current, step == 0)
        controller.guard.observe(rows, current)
        restricted += frame["collision_fraction"] < 1
        for _ in range(5):
            desired = (current - controller.zero) * controller.scale
            profile += np.clip(desired - profile, -.00115525, .00115525)
            data.ctrl[:] = profile
            mj.mj_step(model, data)
            min_gap = min(min_gap, controller.clearance.require_clear(data.qpos/controller.scale + controller.zero))
            z.require(np.max(np.abs(data.qvel)) <= VELOCITY_STOP * VELOCITY_SCALE, "preview exceeds speed guard")
    z.require(not any(w.number for w in data.warning), "S14 preview generated MuJoCo warnings")
    return dict(frames=count, min_clearance_m=min_gap, reduced_for_collision=restricted)


def run(args):
    torch.set_num_threads(1)
    model, model_hash = load_hand_model(args.model)
    plan = json.loads(args.start_plan.read_text())
    z.require(model_hash == plan["model_source_sha256"], "start plan model differs")
    weights = torch.load(args.weights, map_location="cpu", weights_only=True)
    z.require(weights["method"] == "s14", "this controller requires an S14 checkpoint")
    z.require(z.PROFILE_ACCEL == 2 and not (z.CHECKS.disabled() or z.FULL.disabled()),
              "full protection and profile acceleration 2 required")
    z.STOP = replace(z.STOP, velocity_raw=VELOCITY_STOP)
    z.SETTINGS = tuple((a, n, key, PROFILE_SPEED if key == "speed" else value)
                       for a, n, key, value in z.SETTINGS)
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, signal.default_int_handler)
    bus = ReversedThumbBus(args.port, "all")
    events = []
    with args.out.open("x") as out:
        try:
            bus.open()
            old = bus.scan()
            contract, bounds = limits_for(old)
            z.require(contract["source_sha256"] == model_hash and contract["names"] == cfg["names"]
                      and contract["zero_ticks"] == cfg["zero"] and cfg["dt"] == 1/COMMAND_HZ,
                      "policy/actuator contract mismatch")
            start = np.asarray([r["q"] for r in old])
            zero = np.asarray([z.zero(i, int(q)) for i, q in enumerate(start)])
            scale = math.tau / contract["ticks_per_turn"]
            clearance = PathClearance(model, zero, scale)
            low, high = np.asarray(bounds).T
            idle_goal = np.maximum(start, zero + np.ceil((model.jnt_range[:, 0] + .05) / scale)).astype(int)
            z.require(np.all((idle_goal-start)[[i for i in range(16) if i not in (0, 4, 8, 12)]] == 0)
                      and np.all(idle_goal - start <= 100), "unexpected initial posture for recovery")
            prep = []
            last = start.copy()
            for target in preparation(start, idle_goal, command_hz=COMMAND_HZ):
                last = np.clip(target, last-MAX_STEP, last+MAX_STEP)
                prep.append(last)
            recovery = RecoveryGuard(old, idle_goal.tolist())
            sim_prep = predict_preparation(model, start, zero, scale, prep, clearance, COMMAND_HZ)
            prepared = np.asarray(sim_prep["last_ticks"])
            anchor = np.asarray(plan["anchors"][0]["q_rad"], dtype=float)
            anchor[ID14] = math.radians(12)
            center = zero + np.rint(anchor / scale).astype(int)
            represented = ((center-zero)*scale - home) / cfg["scale"]
            z.require(np.all((center >= low) & (center <= high)) and np.max(np.abs(represented)) <= 1,
                      "start pose outside policy action or model range")
            route, info = design(prepared, center, scale, large=True, return_fraction=.25,
                                 command_hz=COMMAND_HZ)
            approach_count = round((info["excitation_start_s"] - 20) * COMMAND_HZ)
            retreat_index = approach_count + round(info["excitation_seconds"] * COMMAND_HZ)
            approach, retreat = route[:approach_count], route[retreat_index:]
            staged = np.concatenate((approach, retreat))
            move_preview = screen_motion(model, prepared, staged, zero, scale, .115525, command_hz=COMMAND_HZ)
            count = round(args.seconds * COMMAND_HZ)
            preview_info = preview(model, Feedback(args.weights, zero, scale, bounds, clearance), center, count)
            feedback = Feedback(args.weights, zero, scale, bounds, clearance)
            # Warm the model before enabling torque, then reset policy history and RNG.
            feedback.policy.step((center-zero)*scale, np.zeros(16), represented, True)
            feedback.policy.hist = None
            feedback.policy.rng.manual_seed(122213)
            events.append(dict(event="pre", rows=old, command_hz=COMMAND_HZ, guard_hz=HZ,
                               max_step_ticks=MAX_STEP, reversed_id14=True, reversed_id15=True, model_hash=model_hash,
                               weights_sha256=hashlib.sha256(args.weights.read_bytes()).hexdigest(),
                               preflight=dict(recovery=sim_prep, route=move_preview, policy=preview_info)))
            print("Preflight", events[-1]["preflight"], flush=True)
            if args.arm:
                first = len(prep) + len(approach)
                finish = first + count
                route_after = finish + count
                tracked = []

                def next_command(index, rows, previous, scripted, frames):
                    if index == first:
                        z.require(np.array_equal(previous, center), "did not reach the screened policy goal")
                        print("S14 feedback active", flush=True)
                    if first <= index < finish:
                        tracked.append(np.asarray(previous))
                        target, detail = feedback.next_goal(rows, previous, index == first)
                        frames.append(dict(event="policy", frame=index-first, **detail))
                        return target
                    if index == finish:
                        print("S14 feedback complete. Returning through the checked path.", flush=True)
                    if finish <= index < route_after:
                        measured = np.asarray([r["q"] for r in rows])
                        trajectory = np.asarray([r["traj"] for r in rows])
                        low, high = feedback.reachable(measured, np.asarray(previous))
                        target = np.clip(tracked[finish - index - 1], low, high)
                        z.require(feedback.path_clear(measured, target)
                                  and feedback.path_clear(trajectory, target),
                                  "retraced policy goal failed clearance")
                        return target
                    if index == route_after:
                        z.require(np.array_equal(previous, center), "policy return did not reach its screened start")
                    return scripted

                commands = [*prep, *approach, *np.repeat(center[None, :], 2*count, axis=0), *retreat]
                rows = collect(bus, old, start, commands, clearance, recovery, events,
                               (prepared, feedback.guard), command_hz=COMMAND_HZ,
                               command_source=next_command, max_goal_step=MAX_STEP)
                events.append(dict(event="complete", rows=rows))
            return 0
        except (Exception, KeyboardInterrupt) as exc:
            z.report_failure(events, exc)
            return 1
        finally:
            if bus.p.is_open:
                bus.p.closePort()
            for event in events:
                print(json.dumps(event, allow_nan=False), file=out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "weights", "start-plan", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--port", required=True)
    parser.add_argument("--seconds", type=float, default=2)
    parser.add_argument("--arm", action="store_true")
    args = parser.parse_args()
    if not .05 <= args.seconds <= 2:
        parser.error("the S14 feedback pilot accepts up to two seconds of control")
    if args.arm and input("Clear the unloaded hand and keep the power cutoff ready. Type S14-PILOT: ") != "S14-PILOT":
        parser.error("arming cancelled")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
