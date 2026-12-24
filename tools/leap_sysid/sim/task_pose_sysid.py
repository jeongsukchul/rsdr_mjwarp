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
    COMMAND_HZ, HZ, MARGIN, MINIMUM_PREPARATION_MARGIN, ROOT, VELOCITY_STOP, Clearance, RecoveryGuard,
    StrictGuard, collect, limits_for, load_hand_model, predict_preparation, preparation, z,
)


class ThumbRecoveryClearance(Clearance):
    def preparation_margin(self, start):
        distance, pair = self.measure(start)
        if distance >= MINIMUM_PREPARATION_MARGIN:
            return super().preparation_margin(start)
        q = (start - self.zero) * self.scale
        # The partially closed finish can leave the thumb rotated as the CMC
        # relaxes. Limit recovery to the observed positive-clearance geometry.
        z.require(set(pair) == {"th_px_collision_1", "palm_collision_10"}
                  and distance >= .003 and q[12] < self.model.jnt_range[12, 0]
                  and 60 <= start[13] - self.zero[13] <= 160,
                  ("unexpected thumb recovery start", distance, pair))
        return distance - .00015


class ReversedThumbBus(z.Bus):
    """Model positions and velocities, raw current and PWM. Never flip current limits."""
    reversed_axes = (14, 15)

    @staticmethod
    def model_row(row, axis):
        row = row.copy()
        for key in ("q", "traj", "goal", "v", "gv"):
            row[f"motor_{key}"] = row[key]
            row[key] = (0 if key in ("v", "gv") else 2 * z.ZERO[axis]) - row[key]
        return row

    def sample(self, axis):
        row = super().sample(axis)
        return self.model_row(row, axis) if axis in self.reversed_axes else row

    def sync_rows(self):
        rows = super().sync_rows()
        for axis in self.reversed_axes:
            rows[axis] = self.model_row(rows[axis], axis)
        return rows

    def sync_set(self, address, size, values):
        if address == 116:
            values = list(values)
            for axis in self.reversed_axes:
                values[axis] = 2 * z.ZERO[axis] - int(values[axis])
        super().sync_set(address, size, values)

    def set(self, a, n, value):
        if a == 116 and self.axis in self.reversed_axes:
            value = 2 * z.ZERO[self.axis] - int(value)
        super().set(a, n, value)

    def set_one(self, axis, a, n, value):
        if a == 116 and axis in self.reversed_axes:
            value = 2 * z.ZERO[axis] - int(value)
        super().set_one(axis, a, n, value)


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


def thumb_return(retreat, last, thumb, scale, travel_rate, command_hz):
    """Return the thumb to the pre-PD reading. Keep the other fingers' planned retreat."""
    target = np.asarray(thumb, dtype=int)
    z.require(target.shape == (4,), "expected initial thumb positions for IDs 12-15")
    # Start from the last excitation command, including any residual sine offset.
    first = retreat[-1].copy()
    first[12] = last[12]
    first[13:] = target[1:]
    per_tick = scale * command_hz / travel_rate
    n = max(len(retreat)-1, math.ceil(max(abs(first[13:] - last[13:])) * per_tick))
    route = np.repeat(first[None], n + 1, axis=0)
    route[:len(retreat), :12] = retreat[:, :12]
    route[:, 13:] = np.rint(np.linspace(last[13:], first[13:], n + 1))
    # Keep PD active while ID 13 settles, before allowing the base to move.
    wait = np.repeat(first[None], command_hz, axis=0)
    end = first.copy()
    end[12] = target[0]
    steps = math.ceil(abs(end[12] - first[12]) * per_tick)
    base = np.rint(np.linspace(first, end, steps + 1)[1:]).astype(int)
    return np.concatenate((route, wait, base)), len(route) + len(wait)


def ordered_return_guard(design_info):
    """Called by collect before clipping and sending each synchronized goal."""
    begin = design_info["thumb_return_frame"]
    gate = design_info["id12_return_frame"]
    target = design_info["last_goal_ticks"][13]

    def check(index, rows, last_goal, requested, events):
        if begin <= index < gate:
            # collect clips to measured +/-97. Never let that move ID 12 early.
            z.require(requested[12] == last_goal[12] and abs(rows[12]["q"] - last_goal[12]) <= 97,
                      "cannot keep ID 12 fixed during ID 13 return")
        elif index >= gate:
            axial = rows[13]
            z.require(last_goal[13] == axial["goal"] == target
                      and abs(axial["traj"] - target) <= 2
                      and abs(axial["q"] - target) <= 12,
                      ("ID 13 not at return position, blocking ID 12", target,
                       axial["goal"], axial["traj"], axial["q"]))
            if index == gate:
                events.append(dict(event="thumb_axial_return", frame=index, target=target,
                                   measured=axial["q"], trajectory=axial["traj"]))
        return requested

    return check


def design(start, center, scale, prior_amplitudes=None, alternate=False, return_fraction=0,
           large=False, phase_seed=None, extended=False, adaptive=None, command_hz=COMMAND_HZ,
           hold_seconds=2, initial_thumb=None):
    large = large or extended or adaptive is not None
    replay = adaptive is not None and "offsets_ticks" in adaptive
    if replay:
        seconds = 24
        offsets = np.asarray(adaptive["offsets_ticks"], dtype=int)
        z.require(offsets.shape == (seconds * command_hz, 16)
                  and np.all(offsets[[0, -1]] == 0)
                  and np.max(np.abs(offsets)) <= 32
                  and np.max(np.abs(np.diff(offsets, axis=0))) <= 7,
                  "policy replay outside the screened operating envelope")
        frequencies = np.zeros(0)
        amplitude = np.max(np.abs(offsets), axis=0)
    elif adaptive is not None:
        seconds = 24
        frequencies = np.asarray(adaptive["frequencies_hz"], dtype=float)
        amplitude = np.asarray(adaptive["amplitudes_ticks"], dtype=int)
        ceiling = 9 if command_hz == 40 else 3
        z.require(frequencies.shape == amplitude.shape == (16,)
                  and np.all((frequencies >= .1) & (frequencies <= ceiling))
                  and np.all((amplitude >= 2) & (amplitude <= 54))
                  and np.max(math.tau * frequencies * amplitude * scale) <= .23,
                  "adaptive excitation outside the screened operating envelope")
    elif prior_amplitudes is None:
        seconds, max_ticks = 12, 14
        frequencies = np.arange(2, 18) / seconds
    else:
        z.require(len(prior_amplitudes) == 16 and np.all(np.isfinite(prior_amplitudes)),
                  "invalid prior 16-axis amplitudes")
        seconds, max_ticks = 24, 54 if extended else (40 if large else 20)
        frequencies = np.empty(16)
        bins = np.arange(2, 18)
        if extended:
            bins = np.array([3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 15, 17, 18, 20, 22, 24])
        if alternate:
            bins = bins.reshape(-1, 2)[:, ::-1].ravel()
        frequencies[np.argsort(prior_amplitudes)] = bins / seconds
    speed_budget = .135 if extended else (.10 if large else .036)
    travel_rate = .060 if large else .037
    if adaptive is None:
        amplitude = np.minimum(max_ticks, np.floor(speed_budget / (math.tau * frequencies * scale))).astype(int)
    seed = phase_seed if phase_seed is not None else (17 if alternate else 13)
    if not replay:
        phase = np.random.default_rng(seed).uniform(0, math.tau, 16)
        time = np.arange(seconds * command_hz) / command_hz
        fade = np.clip(np.minimum(time, seconds - time) / 1.0, 0, 1)
        offsets = np.rint(fade[:, None] * amplitude *
                          np.sin(math.tau * time[:, None] * frequencies + phase)).astype(int)
    duration = np.max(np.abs(center - start)) * scale / travel_rate
    travel_frames = math.ceil(duration * command_hz)
    approach = np.linspace(start, center, travel_frames + 1)
    if large:
        # Separate the middle and ring tips along the transition. The offsets
        # vanish before the measured excitation and preserve the task center.
        spread = np.sin(np.linspace(0, math.pi, travel_frames + 1))
        approach[:, [5, 9]] += spread[:, None] * [-16, 16]
    approach = np.rint(approach).astype(int)
    dwell = np.repeat(center[None, :], command_hz * hold_seconds, axis=0)
    finish = round(return_fraction * travel_frames)
    retreat = approach[finish:][::-1]
    if initial_thumb is not None:
        retreat, gate = thumb_return(retreat, center + offsets[-1], initial_thumb,
                                     scale, travel_rate, command_hz)
    elif finish:
        # A torque-off CMC can relax before the axial joint follows. Return the
        # axial joint first while the hand is still partially closed.
        release = retreat[-1].copy()
        release[13] = start[13]
        release_frames = math.ceil(abs(release[13] - retreat[-1, 13]) * scale * command_hz / travel_rate)
        axial_return = np.rint(np.linspace(retreat[-1], release, release_frames + 1)).astype(int)
        retreat = np.concatenate((retreat, axial_return[1:]))
    settle = np.repeat(retreat[-1:], command_hz * 2, axis=0)
    commands = np.concatenate((approach, dwell, center + offsets, retreat, settle))
    rank = int(np.linalg.matrix_rank(offsets - offsets.mean(axis=0)))
    z.require(rank == 16, ("planned excitation rank", rank))
    metadata = dict(center_ticks=center.tolist(), frequencies_hz=frequencies.tolist(),
                    amplitudes_ticks=amplitude.tolist(), input_rank=rank,
                    motion_seconds=len(commands) / command_hz,
                    return_fraction=return_fraction, last_goal_ticks=retreat[-1].tolist(),
                    phase_seed=seed, waveform="policy_replay" if replay else "multisine",
                    hold_start_s=20 + len(approach) / command_hz,
                    hold_seconds=hold_seconds,
                    excitation_start_s=20 + (len(approach) + len(dwell)) / command_hz,
                    excitation_seconds=seconds)
    if initial_thumb is not None:
        # collect indexes the full plan, including the 20-second preparation.
        metadata["thumb_return_frame"] = 20 * command_hz + len(approach) + len(dwell) + len(offsets)
        metadata["id12_return_frame"] = metadata["thumb_return_frame"] + gate
    if replay:
        metadata["replay"] = {k: adaptive[k] for k in ("source_seed", "source_sha256", "windows",
                                                       "commanded_spectrum", "scale_factor")}
        metadata["replay"]["tail_enriched"] = adaptive.get("tail_enriched", False)
    return commands, metadata


def screen_motion(model, start, commands, zero, scale, profile_rate=None, command_hz=COMMAND_HZ):
    clearance = Clearance(model, zero, scale)
    sim = mj.MjData(model)
    sim.qpos[:] = (start - zero) * scale
    sim.ctrl[:] = sim.qpos
    profile = sim.qpos.copy()
    dt = model.opt.timestep = .005 if command_hz == 40 else .01
    substeps = round(1 / (command_hz * dt))
    lo, hi = model.jnt_range.T
    min_goal, min_pos, max_velocity = .2, .2, 0.0
    initial_goal = profile.copy()
    goals = []
    for index, requested in enumerate(commands):
        measured_ticks = np.rint(sim.qpos / scale + zero)
        goal = (np.clip(requested, measured_ticks - 97, measured_ticks + 97) - zero) * scale
        z.require(np.all((goal >= lo) & (goal <= hi)), "screened target outside joint limits")
        min_goal = min(min_goal, clearance.require_clear(goal / scale + zero))
        goals.append(goal)
        for step in range(substeps):
            if profile_rate is None:
                sim.ctrl[:] = goal
            else:
                source = math.floor(index + (step * dt - .04) * command_hz + 1e-9)
                delayed = goals[source] if source >= 0 else initial_goal
                profile += np.clip(delayed - profile, -profile_rate * dt, profile_rate * dt)
                sim.ctrl[:] = profile
            mj.mj_step(model, sim)
            min_pos = min(min_pos, clearance.require_clear(sim.qpos / scale + zero))
            z.require(np.all((sim.qpos >= lo) & (sim.qpos <= hi)), "screened motion outside joint limits")
            max_velocity = max(max_velocity, float(np.max(np.abs(sim.qvel))) / (.229 * math.tau / 60))
            z.require(max_velocity <= VELOCITY_STOP, "screened motion exceeds velocity limit")
    z.require(not any(w.number for w in sim.warning), "screened motion produced MuJoCo warnings")
    return dict(minimum_target_clearance_m=min_goal, minimum_motion_clearance_m=min_pos,
                max_speed_raw_equivalent=max_velocity)


MAX_PASSIVE_DRIFT_TICKS = 50
MAX_RESCREENS = 2


class RescreenPose(RuntimeError):
    """The arm is still off, but the plan was computed for a different posture."""


def screen_from_passive_pose(bus, attempt, events):
    """Rebuild the entire trial on passive drift, never retry a powered run."""
    old = bus.scan()
    origin = np.array([r["q"] for r in old])
    checks = []

    def check_range(q):
        delta = int(np.max(np.abs(q - origin)))
        z.require(delta <= MAX_PASSIVE_DRIFT_TICKS, ("passive drift exceeds limit", delta))

    for retry in range(MAX_RESCREENS + 1):
        start = np.array([r["q"] for r in old])
        check_range(start)

        def check_passive_pose(q):
            measured = np.asarray(q)
            check_range(measured)
            if np.max(np.abs(measured - start)) > 2:
                raise RescreenPose("passive pose changed since simulation")

        try:
            return attempt(old, start, check_passive_pose, checks)
        except RescreenPose:
            if retry == MAX_RESCREENS or any(e["event"] == "enabled" for e in events):
                raise
            # On a preload change collect must finish RAM restoration before re-scanning.
            if any(e["event"] == "preload" for e in events):
                z.require(events[-1].get("restored") is True, "unverified preload cleanup")
            moved = next(e for e in reversed(events) if e["event"] in ("rest", "preload"))
            checks.append(dict(stage=moved["event"], screened=start.tolist(),
                               observed=[r["q"] for r in moved["rows"]]))
            print("Passive pose changed. Re-screening with torque off.", flush=True)
            old = bus.scan()
            # Keep one pre header for the existing capture readers.
            events.clear()


def run_trial(args, model, model_hash):
    plan = json.loads(args.plan.read_text())
    cfg = json.loads((ROOT / "tools/leap_sysid/model_joint_limits.json").read_text())
    z.require(model_hash == cfg["source_sha256"] == plan["model_source_sha256"], "model mismatch")
    z.require((z.PROFILE_ACCEL, z.PROFILE_SPEED) == (2, 2), "requires measured profile 2/2")
    z.require(not (z.CHECKS.disabled() or z.FULL.disabled()), "all hardware checks required")
    z.STOP = replace(z.STOP, velocity_raw=VELOCITY_STOP)
    adaptive = json.loads(args.adaptive_plan.read_text()) if args.adaptive_plan else None
    command_hz = adaptive.get("command_hz", 20) if adaptive else COMMAND_HZ
    z.require(command_hz in (10, 20, 40), "unsupported position command rate")
    profile_speed = 7 if args.extended_excitation else (5 if args.large_excitation else 2)
    profile_acceleration = z.PROFILE_ACCEL
    if adaptive:
        profile_speed = adaptive["profile_speed_raw"]
        profile_acceleration = adaptive["profile_acceleration_raw"]
        accel_limit = 32 if command_hz == 40 else 14
        z.require(type(profile_speed) is type(profile_acceleration) is int
                  and 7 <= profile_speed <= 11 and 4 <= profile_acceleration <= accel_limit,
                  "adaptive profile settings outside the screened range")
    profile_rate = .04621 * profile_speed / 2
    if args.large_excitation or adaptive:
        profile_settings = {"speed": profile_speed, "acc": profile_acceleration}
        z.SETTINGS = tuple((a, n, key, profile_settings.get(key, value))
                           for a, n, key, value in z.SETTINGS)
    bus = ReversedThumbBus(args.port, "all")
    events = []
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, signal.default_int_handler)
    with args.out.open("x") as out:
        def attempt(old, start, check_passive_pose, checks):
            zero = np.asarray([z.zero(i, int(q)) for i, q in enumerate(start)])
            scale = math.tau / cfg["ticks_per_turn"]
            floor = zero + np.ceil((model.jnt_range[:, 0] + .05) / scale)
            goal = np.maximum(start, floor).astype(int)
            recovery_axes = (0, 4, 8, 12, 14) if args.recover_id14 else (0, 4, 8, 12)
            z.require(np.all((goal-start)[[i for i in range(16) if i not in recovery_axes]] == 0),
                      "unexpected axis needs initial clearance preparation")
            z.require(np.all((goal-start)[np.arange(16) != 14] <= 100), "unexpected initial pose for recovery")
            setup = list(preparation(start, goal, command_hz=command_hz))
            if args.recover_id14:
                # Return inward at 20 ticks/s during preparation, before the strict SysID guard.
                for i, target in enumerate(setup):
                    target[14] = min(goal[14], start[14] + 20 * i // command_hz)
                z.require(setup[-1][14] == goal[14], "ID 14 cannot reach the recovery goal during PD preparation")
            clearance = Clearance(model, zero, scale)
            initial_gap, pair = clearance.measure(start)
            if MARGIN <= initial_gap < MARGIN + .0003 and set(pair) == {
                    "th_px_collision_1", "palm_collision_10"}:
                # Enter the safe region more directly when initial settling can
                # consume the clearance margin. Keep every clearance threshold.
                inward_target = min(goal[12], start[12] + 16)
                for target in setup:
                    target[12] = max(target[12], inward_target)
            if args.recover_thumb:
                clearance = ThumbRecoveryClearance(model, zero, scale)
                for i, target in enumerate(setup):
                    # Recover the CMC first, then unwind the axial joint at no
                    # more than fifteen ticks per second.
                    travel = max(0, 15 * (i - 6 * command_hz) // command_hz)
                    target[13] = start[13] + np.clip(zero[13] - start[13], -travel, travel)
            recovery = RecoveryGuard(old, setup[-1].tolist())
            sim_prep = predict_preparation(model, start, zero, scale, setup, clearance=clearance,
                                           command_hz=command_hz)
            sim_prep["initial_thumb_command_ticks"] = int(setup[0][12] - start[12])
            prepared = np.asarray(sim_prep["last_ticks"])
            anchor = np.asarray(plan["anchors"][args.anchor]["q_rad"], dtype=float)
            z.require(anchor.shape == (16,) and np.all(np.isfinite(anchor)), "invalid task anchor")
            anchor[14] = math.radians(args.id14_inward_deg)
            prior = None
            if args.prior_summary:
                previous = json.loads(args.prior_summary.read_text())["first"]
                z.require(previous["completed"] and previous["torque_off_verified"],
                          "prior in-motion trial must have completed")
                prior = previous["excitation"]["measured_ticks"]
            center = zero + np.rint(anchor / scale).astype(int)
            commands, design_info = design(prepared, center, scale, prior, alternate=args.alternate,
                                           return_fraction=args.return_fraction, large=args.large_excitation,
                                           phase_seed=args.phase_seed, extended=args.extended_excitation,
                                           adaptive=adaptive, command_hz=command_hz,
                                           hold_seconds=args.hold_seconds, initial_thumb=start[12:])
            z.require(np.array_equal(commands[-1, 12:], start[12:]),
                      "thumb return must end at the pre-PD readings")
            z.require(np.all((commands[:, 12:] - zero[12:]) * scale >= model.jnt_range[12:, 0])
                      and np.all((commands[:, 12:] - zero[12:]) * scale <= model.jnt_range[12:, 1]),
                      "thumb path outside joint limits")
            nominal = screen_motion(model, prepared, commands, zero, scale, command_hz=command_hz)
            fitted_profile = screen_motion(model, prepared, commands, zero, scale, profile_rate,
                                           command_hz=command_hz)
            info = dict(preparation=sim_prep, design=design_info, nominal_pd=nominal,
                        fitted_profile=fitted_profile, profile_speed_raw=profile_speed,
                        profile_acceleration_raw=profile_acceleration, simulated_profile_rate_rad_s=profile_rate)
            events.append(dict(event="pre", rows=old, model_hash=model_hash, simulation=info,
                               command_hz=command_hz, guard_hz=HZ, task_anchor=args.anchor,
                               reversed_id14=True, reversed_id15=True, passive_rescreens=list(checks)))
            print(json.dumps(info), flush=True)
            if args.arm:
                _, bounds = limits_for(old)
                rows = collect(bus, old, start, [*setup, *commands], clearance, recovery, events,
                               (prepared, StrictGuard(bounds)), command_hz=command_hz,
                               command_source=ordered_return_guard(design_info),
                               check_passive_pose=check_passive_pose)
                # collect has already shut down. Check the last powered sample, not the relaxed hand.
                errors = [rows[i]["q"] - int(start[i]) for i in range(12, 16)]
                events.append(dict(event="thumb_return", error_ticks=errors))
                z.require(all(rows[i]["goal"] == start[i] for i in range(12, 16))
                          and max(map(abs, errors)) <= 12, ("thumb return incomplete", errors))
                events.append(dict(event="complete", rows=rows))
            return 0

        try:
            bus.open()
            return screen_from_passive_pose(bus, attempt, events)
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
    parser.add_argument("--alternate", action="store_true",
                        help="Swap adjacent frequencies and change phases for a held-out input")
    parser.add_argument("--return-fraction", type=float, default=0,
                        help="Partial return for IDs 0-11 only. The thumb returns to its pre-PD readings.")
    parser.add_argument("--hold-seconds", type=int, choices=(2, 10), default=2,
                        help="Hold the screened task pose under PD before starting SysID excitation")
    parser.add_argument("--recover-thumb", action="store_true",
                        help="Use the screened staged recovery for a relaxed CMC and rotated thumb")
    parser.add_argument("--recover-id14", action="store_true",
                        help="Allow a screened inward PD recovery from ID 14 below its model limit")
    parser.add_argument("--id14-inward-deg", type=float, default=12,
                        help="Inward ID 14 angle with the corrected motor direction")
    parser.add_argument("--large-excitation", action="store_true",
                        help="Use the larger motion with speed profile 5")
    parser.add_argument("--extended-excitation", action="store_true",
                        help="Extend the large motion to a wider frequency band with speed profile 7")
    parser.add_argument("--adaptive-plan", type=Path,
                        help="Use a calibrated frequency, amplitude and profile plan at 20 Hz commands")
    parser.add_argument("--phase-seed", type=int, choices=range(100), metavar="0..99")
    parser.add_argument("--arm", action="store_true")
    args = parser.parse_args()
    args.large_excitation |= args.extended_excitation
    if args.plan and not args.port:
        parser.error("--plan requires --port")
    if args.alternate and not args.prior_summary:
        parser.error("--alternate requires --prior-summary")
    if args.large_excitation and not args.prior_summary:
        parser.error("--large-excitation requires the prior amplitudes")
    if not 0 <= args.return_fraction <= 1:
        parser.error("--return-fraction must be between 0 and 1")
    if not 0 < args.id14_inward_deg <= 20:
        parser.error("the corrected ID 14 pilot accepts inward angles between 0 and 20 degrees")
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
