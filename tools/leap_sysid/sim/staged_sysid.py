"""Screen and collect a short, staged 16-axis SysID trial with live clearance checks."""

import argparse
import gc
import json
import math
import signal
import sys
import time
from dataclasses import replace
from pathlib import Path

import mujoco as mj
import numpy as np

from check_sysid_start import screen
from collision_model import ROOT, load_hand_model
from inspect_collisions import make_pairs
from plan_collision_screen import candidate_target, closest

sys.path.insert(0, str(ROOT / "tools/leap_sysid/hardware"))
import zero_hold as z
from model_limits import RecoveryGuard, StrictGuard, limits_for

HZ = 80
COMMAND_HZ = 10
MARGIN = 0.005
MINIMUM_PREPARATION_MARGIN = 0.0045
VELOCITY_STOP = 20


class Clearance:
    def __init__(self, model, zero, scale):
        self.model = model
        self.data = mj.MjData(model)
        self.pairs = make_pairs(model)
        self.zero = zero
        self.scale = scale

    def measure(self, ticks):
        self.data.qpos[:] = (np.asarray(ticks) - self.zero) * self.scale
        mj.mj_kinematics(self.model, self.data)
        return closest(self.model, self.data, self.pairs)

    def require_clear(self, ticks, minimum=MARGIN):
        value, pair = self.measure(ticks)
        z.require(value >= minimum, ("model clearance", value, pair))
        return value

    def preparation_margin(self, start):
        initial = self.require_clear(start, MINIMUM_PREPARATION_MARGIN)
        if initial >= MARGIN:
            return MARGIN
        return max(MINIMUM_PREPARATION_MARGIN, initial - 0.00015)


def preparation(start, goal, command_hz=COMMAND_HZ):
    # Move only the four roots. A small initial lead avoids continued outward settling.
    first = start.copy()
    first[[0, 4, 8, 12]] += [10, 14, 10, 10]
    first = np.minimum(first, goal)
    for k in range(20 * command_hz):
        ticks = k * COMMAND_HZ // command_hz
        yield first + np.clip(goal - first, -ticks, ticks)


def predict_preparation(model, start, zero, scale, commands, clearance=None, command_hz=COMMAND_HZ):
    if clearance is None:
        clearance = Clearance(model, zero, scale)
    data = mj.MjData(model)
    q = (start-zero) * scale
    lower, upper = model.jnt_range.T.copy()
    lower_clearance = clearance.preparation_margin(start)
    initial_outside = q < lower
    # The real idle pose was observed below these limits. Give the simulator room
    # to represent it, while checking the original recovery envelope separately.
    model.jnt_range[initial_outside, 0] = q[initial_outside] - 0.10
    model.actuator_ctrlrange[initial_outside, 0] = q[initial_outside] - 0.10
    model.opt.timestep = .005 if command_hz == 40 else .01
    substeps = round(1 / (command_hz * model.opt.timestep))
    data.qpos[:] = q
    entered = q >= lower
    floor = lower_clearance
    minimum, velocity = 0.2, 0.0
    try:
        for j, ticks in enumerate(commands):
            minimum = min(minimum, clearance.require_clear(ticks, floor))
            data.ctrl[:] = (ticks-zero) * scale
            for _ in range(substeps):
                mj.mj_forward(model, data)
                measured = clearance.require_clear(data.qpos / scale + zero, floor)
                minimum = min(minimum, measured)
                if measured >= MARGIN + 0.0001 or j >= 5 * command_hz:
                    floor = MARGIN
                velocity = max(velocity, float(np.max(np.abs(data.qvel))) / (0.229 * math.tau / 60))
                entered |= data.qpos >= lower
                z.require(np.all(data.qpos >= np.where(entered, lower, q-2*scale))
                          and np.all(data.qpos <= upper), "simulated recovery leaves its envelope")
                z.require(velocity <= VELOCITY_STOP, "simulated recovery exceeds speed limit")
                mj.mj_step(model, data)
        z.require(np.all((data.qpos >= lower) & (data.qpos <= upper)), "simulated recovery did not enter bounds")
        z.require(not any(w.number for w in data.warning), "MuJoCo warning during recovery")
        return {"minimum_clearance_m": minimum, "initial_clearance_floor_m": lower_clearance,
                "max_speed_raw_equivalent": velocity,
                "last_ticks": np.rint(data.qpos / scale + zero).astype(int).tolist()}
    finally:
        model.jnt_range[initial_outside, 0] = lower[initial_outside]
        model.actuator_ctrlrange[initial_outside, 0] = lower[initial_outside]


def collect(bus, old, start, commands, clearance, recovery, events, transition=None, command_hz=COMMAND_HZ,
            command_source=None, max_goal_step=None, check_passive_pose=None, single_preflight=False):
    prev = None
    begin = z.clock()
    offset = HZ // command_hz
    enabled = None
    last_goal = start.tolist()
    floor = clearance.preparation_margin(start)

    def sample(stage, goal, initial=None):
        nonlocal prev, floor
        before = z.clock()
        rows = bus.sync_rows()
        end = z.clock()
        frame = dict(event=stage, rows=rows, target=goal, t=end-begin, read_ms=(end-before)*1000)
        events.append(frame)
        if initial is not None:
            frame["initial_goals"] = initial
        z.validate_all(frame, old, goal, prev, z.FULL)
        q = [row["q"] for row in rows]
        frame["clearance_m"] = clearance.require_clear(q, floor)
        if check_passive_pose is not None and stage in ("rest", "preload"):
            # A changed passive pose needs a new recovery envelope before enabling torque.
            check_passive_pose(q)
        if frame["clearance_m"] >= MARGIN + 0.0001:
            floor = MARGIN
        if isinstance(recovery, RecoveryGuard):
            recovery.observe(rows, "recover")
        else:
            recovery.observe(rows, goal)
        prev = frame
        return rows

    def send(address, size, values):
        t = z.clock()
        bus.sync_set(address, size, values)
        z.require((z.clock()-t)*1000 < z.STOP.max_transaction_ms, "write deadline")

    if single_preflight:
        # scan() already checked the idle registers. Share it across startup checks.
        z.require(max_goal_step == 7 and check_passive_pose is not None and
                  isinstance(recovery, RecoveryGuard), "missing passive envelope or slew guard")
        for row in old:
            z.check_rest(row, row["q"], z.FULL)
    for _ in range(0 if single_preflight else z.STOP.rest_samples):
        t = z.clock()
        rows = sample("rest", last_goal)
        z.require(all(abs(r["q"]-q) <= 2 for r,q in zip(rows,last_goal,strict=True)),
                  "starting pose moved during preflight")
        time.sleep(max(0, t + 1/HZ - z.clock()))

    was_gc_enabled = gc.isenabled()
    gc.disable()
    try:
        for address, size, key, value in z.SETTINGS:
            send(address, size, [value]*16)
            if single_preflight:
                # validate_all(preload) checks every setting in one synchronized frame.
                continue
            readback = bus.sync_rows()
            z.require(all(r["torque"] == r["hw"] == 0 and r[key] == value for r in readback),
                      ("setup readback", key))
        prev = None
        rows = sample("preload", last_goal)
        if single_preflight:
            # First slew step and enable readback use the actual, still unpowered position.
            last_goal = [r["q"] for r in rows]
        else:
            z.require(all(abs(r["q"]-q) <= 2 for r,q in zip(rows,last_goal,strict=True)),
                      "starting pose changed before torque enable")
        enabled = z.clock()
        send(64, 1, [1]*16)
        rows = sample("enabled", last_goal, initial=last_goal)
        origin = z.clock()
        for j in range(len(commands)*offset):
            time.sleep(max(0, origin + j/HZ-z.clock()))
            z.require(z.clock()-enabled < len(commands)/command_hz + 0.3, "enabled deadline")
            if j >= 5 * HZ:
                floor = MARGIN
            if j % offset == 0:
                requested = commands[j//offset]
                q = np.asarray([r["q"] for r in rows])
                if transition is not None and j == 20 * HZ:
                    expected, strict = transition
                    strict.observe(rows, last_goal)
                    z.require(np.max(np.abs(q-expected)) <= (50 if single_preflight else 12),
                              ("PD endpoint differs from screened start", q.tolist(), expected.tolist()))
                    recovery = strict
                    print("20-second PD preparation complete. Entering the screened SysID motion.", flush=True)
                if command_source is not None:
                    requested = command_source(j//offset, rows, last_goal, requested, events)
                lower, upper = q-97, q+97
                if max_goal_step is not None:
                    last = np.asarray(last_goal)
                    lower = np.maximum(lower, last-max_goal_step)
                    upper = np.minimum(upper, last+max_goal_step)
                    z.require(np.all(lower <= upper), "no goal satisfies tracking and slew limits")
                goal = np.clip(requested, lower, upper).tolist()
                clearance.require_clear(goal, floor)
                if isinstance(recovery, StrictGuard):
                    recovery.observe(rows, goal)
                events.append(dict(event="command", target=goal, requested=requested.tolist(), t=z.clock()-begin))
                if goal != last_goal:
                    send(116, 4, goal)
                    last_goal = goal
            rows = sample("hold", last_goal)
        return rows
    finally:
        try:
            z.protected_shutdown(z.shutdown_all, bus, old, events)
        finally:
            if was_gc_enabled:
                gc.enable()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--span", type=float, default=0.05)
    parser.add_argument("--base-hz", type=float, default=0.01)
    parser.add_argument("--arm", action="store_true")
    args = parser.parse_args()
    if not math.isfinite(args.base_hz) or args.base_hz <= 0:
        parser.error("base frequency must be positive")
    if args.arm and input("Clear the hand and keep the power cutoff ready. Type STAGED-SYSID: ") != "STAGED-SYSID":
        parser.error("arming cancelled")
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, signal.default_int_handler)
    z.STOP = replace(z.STOP, velocity_raw=VELOCITY_STOP)
    z.require(not (z.CHECKS.disabled() or z.FULL.disabled()), "all hardware checks required")
    model, model_hash = load_hand_model(args.model)
    cfg = json.loads((ROOT / "tools/leap_sysid/model_joint_limits.json").read_text())
    z.require(model_hash == cfg["source_sha256"], "model mismatch")
    bus = z.Bus(args.port, "all")
    events = []
    rc = 0
    with args.out.open("x") as out:
        try:
            bus.open()
            old = bus.scan()
            start = np.asarray([row["q"] for row in old])
            zero = np.asarray([z.zero(i, int(q)) for i,q in enumerate(start)])
            scale = math.tau / cfg["ticks_per_turn"]
            clearance = Clearance(model, zero, scale)
            goal = np.maximum(start, zero + np.ceil((model.jnt_range[:, 0] + .05)/scale)).astype(int)
            z.require(np.all((goal-start)[[i for i in range(16) if i not in (0,4,8,12)]] == 0),
                      "another joint needs clearance preparation")
            z.require(np.all(goal-start <= 100), "pose differs from the expected recovery")
            commands = list(preparation(start, goal))
            recovery = RecoveryGuard(old, goal.tolist())
            sim = {"preparation": predict_preparation(model, start, zero, scale, commands)}
            transition = None
            if args.plan is not None:
                plan = json.loads(args.plan.read_text())
                z.require(plan["model_source_sha256"] == model_hash, "plan model mismatch")
                candidates = [stage for stage in plan["stages"]
                              if stage["span_fraction_requested"] == args.span and stage["status"] == "simulated"]
                z.require(bool(candidates), "no model-screened shape for the requested span")
                item = dict(min(candidates, key=lambda stage: abs(stage["base_frequency_hz"] - args.base_hz)),
                            base_frequency_hz=args.base_hz)
                predicted = np.asarray(sim["preparation"]["last_ticks"])
                trial = screen(model, predicted, zero, cfg, item, MARGIN, VELOCITY_STOP, 60)
                sim["trial"] = trial
                z.require(trial["passes"], ("starting pose to excitation did not pass", trial))
                values = [np.asarray(item[k]) for k in ("amplitude_rad", "frequency_multipliers", "phase_rad", "anchor_rad")]
                for k in range(600 + round(trial["excitation_seconds"] * COMMAND_HZ) + 1):
                    if k < 600:
                        u = k/600
                        target = (predicted-zero)*scale*(1-u*u*(3-2*u))
                    else:
                        target = candidate_target((k-600)/COMMAND_HZ, *values, args.base_hz)
                    commands.append(zero + np.rint(target/scale).astype(int))
                _, bounds = limits_for(old)
                transition = predicted, StrictGuard(bounds)
            events.append(dict(event="pre", rows=old, model_hash=model_hash, simulation=sim,
                               command_hz=COMMAND_HZ, guard_hz=HZ,
                               span_fraction=args.span, base_frequency_hz=args.base_hz,
                               stage="prepared_start" if args.plan is None else "excitation"))
            print("Simulation:", json.dumps(sim), flush=True)
            if args.arm:
                rows = collect(bus, old, start, commands, clearance, recovery, events, transition)
                events.append(dict(event="complete", rows=rows))
        except (Exception, KeyboardInterrupt) as exc:
            z.report_failure(events, exc)
            rc = 1
        finally:
            if bus.p.is_open:
                bus.p.closePort()
            for event in events:
                print(json.dumps(event, allow_nan=False), file=out)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
