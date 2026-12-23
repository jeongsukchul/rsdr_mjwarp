"""Select cube-rotation poses and screen a short, unloaded SysID trial."""

import argparse
import json
import math
import signal
from dataclasses import replace
from pathlib import Path

import mujoco as mj
import numpy as np

from staged_sysid import (
    COMMAND_HZ, HZ, MARGIN, ROOT, VELOCITY_STOP, Clearance, RecoveryGuard,
    StrictGuard, collect, limits_for, load_hand_model, predict_preparation, preparation, z,
)


def pose_bank(run):
    slices = []
    for seed in range(3):
        folder = run / f"original_s{seed}"
        with np.load(folder / "task_trace.npz") as trace, np.load(folder / "actuators.npz") as motors:
            trajectory = trace["poses"][80::5, motors["success"], :16]
            slices.append(trajectory.reshape(-1, 16))
    return np.concatenate(slices)


def select(model, bank):
    lo, hi = model.jnt_range.T
    scale = math.tau / 4096
    clearance = Clearance(model, np.zeros(16), scale)
    p01, median, p99 = np.quantile(bank, [0.01, 0.50, 0.99], axis=0)
    width = np.maximum(p99 - p01, .05)
    rng = np.random.default_rng(3)
    indices = rng.choice(len(bank), min(len(bank), 2400), replace=False)
    candidates = bank[indices]
    gaps = np.array([clearance.measure(q / scale)[0] for q in candidates])
    eligible = (gaps >= .0058) & np.all((candidates >= lo + .025) & (candidates <= hi - .025), axis=1)
    score = np.sqrt(np.mean(((candidates - median) / width) ** 2, axis=1))
    choices = []
    for index in np.argsort(score):
        if not eligible[index]:
            continue
        q = candidates[index]
        if choices and np.max(np.abs(q - choices[0]["q_rad"])) < .20:
            continue
        path_gap = min(clearance.measure(u * q / scale)[0] for u in np.linspace(0, 1, 81))
        if path_gap < MARGIN + .0002:
            continue
        choices.append(dict(q_rad=q.tolist(), bank_index=int(indices[index]),
                            position_clearance_m=float(gaps[index]), zero_path_clearance_m=path_gap))
        if len(choices) == 2:
            break
    z.require(len(choices) == 2, "two task anchors were not found")
    return dict(anchors=choices, sampled_poses=len(indices), eligible_poses=int(eligible.sum()),
                task_percentiles_rad=[p01.tolist(), median.tolist(), p99.tolist()])


def design(start, center, scale, prior_amplitudes=None):
    # Keep enough velocity headroom for profile 2, including tick quantization.
    if prior_amplitudes is None:
        seconds, max_ticks = 12, 14
        frequencies = np.arange(2, 18) / seconds
    else:
        z.require(len(prior_amplitudes) == 16 and np.all(np.isfinite(prior_amplitudes)),
                  "invalid prior 16-axis amplitudes")
        seconds, max_ticks = 24, 20
        frequencies = np.empty(16)
        frequencies[np.argsort(prior_amplitudes)] = np.arange(2, 18) / seconds
    amplitude = np.minimum(max_ticks, np.floor(.036 / (math.tau * frequencies * scale))).astype(int)
    phase = np.random.default_rng(13).uniform(0, math.tau, 16)
    time = np.arange(seconds * COMMAND_HZ) / COMMAND_HZ
    fade = np.clip(np.minimum(time, seconds - time) / 1.0, 0, 1)
    offsets = np.rint(fade[:, None] * amplitude *
                      np.sin(math.tau * time[:, None] * frequencies + phase)).astype(int)
    duration = np.max(np.abs(center - start)) * scale / .037
    travel_frames = math.ceil(duration * COMMAND_HZ)
    approach = np.rint(np.linspace(start, center, travel_frames + 1)).astype(int)
    dwell = np.repeat(center[None, :], COMMAND_HZ * 2, axis=0)
    retreat = np.repeat(start[None, :], COMMAND_HZ * 2, axis=0)
    commands = np.concatenate((approach, dwell, center + offsets, approach[::-1], retreat))
    rank = int(np.linalg.matrix_rank(offsets - offsets.mean(axis=0)))
    z.require(rank == 16, ("planned excitation rank", rank))
    return commands, dict(center_ticks=center.tolist(), frequencies_hz=frequencies.tolist(),
                          amplitudes_ticks=amplitude.tolist(), input_rank=rank,
                          motion_seconds=len(commands) / COMMAND_HZ,
                          excitation_start_s=20 + (len(approach) + len(dwell)) / COMMAND_HZ,
                          excitation_seconds=seconds)


def screen_motion(model, start, commands, zero, scale, profile_rate=None):
    clearance = Clearance(model, zero, scale)
    sim = mj.MjData(model)
    sim.qpos[:] = (start - zero) * scale
    sim.ctrl[:] = sim.qpos
    profile = sim.qpos.copy()
    model.opt.timestep = .01
    lo, hi = model.jnt_range.T
    min_goal, min_pos, max_velocity = .2, .2, 0.0
    prev_goal = profile.copy()
    for requested in commands:
        measured_ticks = np.rint(sim.qpos / scale + zero)
        goal = (np.clip(requested, measured_ticks - 97, measured_ticks + 97) - zero) * scale
        z.require(np.all((goal >= lo) & (goal <= hi)), "screened target outside joint limits")
        min_goal = min(min_goal, clearance.require_clear(goal / scale + zero))
        for step in range(10):
            if profile_rate is None:
                sim.ctrl[:] = goal
            else:
                delayed = prev_goal if step < 4 else goal
                profile += np.clip(delayed - profile, -profile_rate * .01, profile_rate * .01)
                sim.ctrl[:] = profile
            mj.mj_step(model, sim)
            min_pos = min(min_pos, clearance.require_clear(sim.qpos / scale + zero))
            z.require(np.all((sim.qpos >= lo) & (sim.qpos <= hi)), "screened motion outside joint limits")
            max_velocity = max(max_velocity, float(np.max(np.abs(sim.qvel))) / (.229 * math.tau / 60))
            z.require(max_velocity <= VELOCITY_STOP, "screened motion exceeds velocity limit")
        prev_goal = goal
    z.require(not any(w.number for w in sim.warning), "screened motion produced MuJoCo warnings")
    return dict(minimum_target_clearance_m=min_goal, minimum_motion_clearance_m=min_pos,
                max_speed_raw_equivalent=max_velocity)


def run_trial(args, model, model_hash):
    plan = json.loads(args.plan.read_text())
    cfg = json.loads((ROOT / "tools/leap_sysid/model_joint_limits.json").read_text())
    z.require(model_hash == cfg["source_sha256"] == plan["model_source_sha256"], "model mismatch")
    z.require((z.PROFILE_ACCEL, z.PROFILE_SPEED) == (2, 2), "requires measured profile 2/2")
    z.require(not (z.CHECKS.disabled() or z.FULL.disabled()), "all hardware checks required")
    z.STOP = replace(z.STOP, velocity_raw=VELOCITY_STOP)
    bus = z.Bus(args.port, "all")
    events = []
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, signal.default_int_handler)
    with args.out.open("x") as out:
        try:
            bus.open()
            old = bus.scan()
            start = np.asarray([row["q"] for row in old])
            zero = np.asarray([z.zero(i, int(q)) for i, q in enumerate(start)])
            scale = math.tau / cfg["ticks_per_turn"]
            floor = zero + np.ceil((model.jnt_range[:, 0] + .05) / scale)
            goal = np.maximum(start, floor).astype(int)
            z.require(np.all((goal-start)[[i for i in range(16) if i not in (0, 4, 8, 12)]] == 0),
                      "unexpected axis needs initial clearance preparation")
            z.require(np.all(goal-start <= 100), "unexpected initial pose for recovery")
            recovery = RecoveryGuard(old, goal.tolist())
            setup = list(preparation(start, goal))
            sim_prep = predict_preparation(model, start, zero, scale, setup)
            prepared = np.asarray(sim_prep["last_ticks"])
            anchor = np.asarray(plan["anchors"][args.anchor]["q_rad"], dtype=float)
            z.require(anchor.shape == (16,) and np.all(np.isfinite(anchor)), "invalid task anchor")
            prior = None
            if args.prior_summary:
                previous = json.loads(args.prior_summary.read_text())["first"]
                z.require(previous["completed"] and previous["torque_off_verified"],
                          "prior in-motion trial must have completed")
                prior = previous["excitation"]["measured_ticks"]
            commands, design_info = design(prepared, zero + np.rint(anchor / scale).astype(int), scale, prior)
            nominal = screen_motion(model, prepared, commands, zero, scale)
            fitted_profile = screen_motion(model, prepared, commands, zero, scale, .04621)
            info = dict(preparation=sim_prep, design=design_info, nominal_pd=nominal,
                        fitted_profile=fitted_profile)
            events.append(dict(event="pre", rows=old, model_hash=model_hash, simulation=info,
                               command_hz=COMMAND_HZ, guard_hz=HZ, task_anchor=args.anchor))
            print(json.dumps(info), flush=True)
            if args.arm:
                _, bounds = limits_for(old)
                rows = collect(bus, old, start, [*setup, *commands], Clearance(model, zero, scale),
                               recovery, events, (prepared, StrictGuard(bounds)))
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
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run", type=Path, help="Select anchors offline from three task seeds")
    source.add_argument("--plan", type=Path, help="Screen a selected anchor from the live torque-off pose")
    parser.add_argument("--port")
    parser.add_argument("--anchor", type=int, choices=(0, 1), default=0)
    parser.add_argument("--prior-summary", type=Path,
                        help="Assign lower frequencies and larger amplitudes to weak axes")
    parser.add_argument("--arm", action="store_true")
    args = parser.parse_args()
    if args.plan and not args.port:
        parser.error("--plan requires --port")
    if args.arm and (not args.plan or input("Type TASK-SYSID with the unloaded hand clear: ") != "TASK-SYSID"):
        parser.error("arming cancelled")
    model, model_hash = load_hand_model(args.model)
    if args.run:
        design_data = dict(model_source_sha256=model_hash, **select(model, pose_bank(args.run)))
        with args.out.open("x") as out:
            print(json.dumps(design_data, indent=2, allow_nan=False), file=out)
        return 0
    return run_trial(args, model, model_hash)


if __name__ == "__main__":
    raise SystemExit(main())
