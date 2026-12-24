"""One screened, unloaded LEAP trial. Three local 16-axis probes in model ticks."""

import argparse
import json
import math
import os
import signal
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import mujoco as mj
import numpy as np

from staged_sysid import (
    Clearance,
    HZ,
    RecoveryGuard,
    StrictGuard,
    VELOCITY_STOP,
    collect,
    limits_for,
    load_hand_model,
    predict_preparation,
    preparation,
    z,
)
from task_pose_sysid import MAX_PASSIVE_DRIFT_TICKS, ReversedThumbBus, ordered_return_guard, thumb_return

RATE = 20
MAX_TRACKING_TICKS = 100
SCALE = math.pi / 2048
CENTERS = np.array(
    [
        [2340, 1950, 2515, 2490, 2460, 2150, 2780, 2350, 2520, 2160, 2545, 2570, 2400, 4720, 2200, 2100],
        [2650, 2110, 2640, 2630, 2660, 2190, 2840, 2640, 2800, 2275, 2820, 2700, 2270, 4950, 2450, 2270],
        [2410, 1970, 2530, 2450, 2420, 2140, 2780, 2360, 2570, 2190, 2580, 2560, 2190, 4950, 2460, 2450],
    ]
)
ANCHOR = np.array(
    [2498, 1998, 2513, 2465, 2315, 1954, 2649, 2656, 2387, 2014, 2455, 2546, 2274, 5000, 2185, 2158]
)


class BoundedClearance(Clearance):
    """Exact minimum. Exclude mutually distant bounding spheres only."""

    def __init__(self, *args):
        super().__init__(*args)
        self.a = np.array([a[0] for a, b, _ in self.pairs])
        self.b = np.array([b[0] for a, b, _ in self.pairs])
        rb = self.model.geom_rbound
        z.require(np.all(rb[self.a] > 0) and np.all(rb[self.b] > 0), "invalid bounding radius")
        self.cut2 = (rb[self.a] + rb[self.b] + 0.0181) ** 2

    def measure(self, ticks):
        self.data.qpos[:] = (np.asarray(ticks) - self.zero) * self.scale
        mj.mj_forward(self.model, self.data)
        z.require(self.data.ncon == 0, "MuJoCo contact")
        x = self.data.geom_xpos
        rel = x[self.a] - x[self.b]
        dist2 = np.einsum("ij,ij->i", rel, rel)
        z.require(np.isfinite(dist2).all(), "bad geometry")
        nearest, which = 0.018, None
        for j in np.flatnonzero(dist2 < self.cut2):
            a, b, _ = self.pairs[j]
            v = mj.mj_geomDistance(self.model, self.data, a[0], b[0], 0.2, None)
            z.require(np.isfinite(v), "bad separation")
            if v < nearest:
                nearest, which = v, j
        if which is None:
            return super().measure(ticks)
        a, b, _ = self.pairs[which]
        return nearest, [a[1], b[1]]


def excitation(amplitude=100, *, fast=False):
    z.require(amplitude in (100, 150), "unsupported amplitude")
    z.require(not fast or amplitude == 150, "fast sweep requires 150 ticks")
    centers = CENTERS.copy()
    if amplitude == 150:
        # Shift centers away from the ID 1 plateau and keep ID 13 in its working range.
        centers[:, 1] = [1910, 1960, 1960]
        centers[:, 13] = [4720, 4890, 4890]
        centers[:, 14] = [2200, 2270, 2280]
    rng = np.random.default_rng(123)
    t = np.arange(24 * RATE)[:, None] / RATE
    taper = np.minimum(1, np.minimum(t, t[-1] - t) / 2.5)
    for center in centers:
        phase = rng.uniform(-np.pi, np.pi, 16)
        if amplitude == 150:
            # Rounded triangular waveform increases frequency without increasing maximum slew.
            # A full 600-tick cycle at 7 ticks per 50 ms cannot exceed 0.233 Hz.
            # The higher band is a small perturbation, not a full-amplitude cycle.
            band = (0.195, 0.215) if fast else (0.150, 0.190)
            f = rng.permutation(np.linspace(*band, 16))
            if fast:
                # ID 15 has a tighter following limit. Use the slowest lane.
                slow = int(np.argmin(f))
                f[slow], f[15] = f[15], f[slow]
            high = rng.permutation((np.arange(36, 52) if fast else np.arange(16, 32)) / 24)
            # Keep the central slope closer to constant at higher frequencies.
            # A small overshoot before clipping compensates for discrete peak sampling.
            shape, gain = (0.9999, 153) if fast else (0.99, 150)
            wave = gain * np.arcsin(shape * np.sin(math.tau * t * f + phase)) / np.arcsin(shape)
            wave += 1.5 * np.sin(math.tau * t * high + rng.uniform(-np.pi, np.pi, 16))
        else:
            f = rng.permutation(np.linspace(0.112, 0.166, 16))
            high = rng.permutation(np.arange(12, 28) / 24)
            wave = 100 * np.sin(math.tau * t * f + phase)
            wave += 3 * np.sin(math.tau * t * high + rng.uniform(-np.pi, np.pi, 16))
        offset = np.rint(wave * (0.5 - 0.5 * np.cos(np.pi * taper))).astype(int)
        offset = np.clip(offset, -amplitude, amplitude)
        for i in range(1, len(offset)):
            offset[i] = np.clip(offset[i], offset[i - 1] - 7, offset[i - 1] + 7)
        z.require(not offset[0].any() and not offset[-1].any(), "probe endpoint")
        if fast:
            z.require(np.all(np.ptp(offset, axis=0) == 300), "incomplete fast sweep")
        yield center + offset, f, high


def s14_blocks(replay):
    z.require(replay["method"] == "s14" and replay["hz"] == RATE, "invalid S14 protocol")
    windows = replay["windows"]
    z.require(len(windows) == len({row["seed"] for row in windows}) == 3, "need disjoint S14 runs")
    z.require(len({row["weights_sha"] for row in windows}) == 1, "inconsistent S14 checkpoints")
    seen = set()
    for row, (block, _, _) in zip(windows, excitation(150), strict=True):
        offset = np.asarray(row["offsets"])
        z.require(offset.shape == (24 * RATE, 16) and offset.dtype.kind == "i", "invalid S14 ticks")
        z.require(np.all((offset >= -150) & (offset <= 150)), "S14 replay amplitude")
        z.require(not offset[[0, -1]].any() and abs(np.diff(offset, axis=0)).max() <= 7,
                  "S14 replay endpoint or slew")
        core = offset[20:-20]
        key = np.diff(core, axis=0).tobytes()
        z.require(key not in seen and np.linalg.matrix_rank(core) == 16, "duplicate or deficient S14 replay")
        seen.add(key)
        yield block[0] + offset, np.array([]), np.array([])


def build(start, goal, amplitude=100, *, fast=False, replay=None, feedback=None):
    setup = np.asarray(list(preparation(start, goal, command_hz=RATE)))
    setup = np.minimum(setup, start + 7 * np.arange(1, len(setup) + 1)[:, None])
    cmd = list(setup)
    windows, gates = [], {}

    def wait(seconds, name=None):
        cmd.extend([cmd[-1]] * (RATE * seconds))
        if name:
            gates[len(cmd)] = name

    def move(target, rate=55):
        n = max(10, math.ceil(abs(target - cmd[-1]).max() / rate * RATE))
        cmd.extend(np.rint(np.linspace(cmd[-1], target, n + 1)[1:]).astype(int))

    wait(1)
    aligned = goal.copy()
    aligned[13] = 5000
    move(aligned, 30)
    wait(1, "aligned")
    n = math.ceil(abs(ANCHOR - aligned).max() / 39 * RATE)
    approach = np.linspace(aligned, ANCHOR, n + 1)
    approach[:, [5, 9]] += np.sin(np.linspace(0, np.pi, n + 1))[:, None] * [-16, 16]
    approach = np.rint(approach).astype(int)
    cmd.extend(approach)
    wait(10, "anchor")
    tip = ANCHOR.copy()
    tip[15] += 42
    move(tip, 32)
    wait(1, "tip_checked")
    move(ANCHOR, 32)
    wait(1, "probe_back")
    if replay is not None:
        z.require(amplitude == 150 and not fast, "S14 requires the standard 150-tick envelope")
    if feedback is None:
        blocks = excitation(amplitude, fast=fast) if replay is None else s14_blocks(replay)
    else:
        z.require(replay is None and not fast and feedback["policy_frames"] == 40,
                  "expected a single two-second S14 preview")
        center = np.asarray(feedback["center"])
        block = np.asarray([r["goal"] for r in feedback["records"]])
        z.require(block.shape == (120, 16) and np.all(block[79:] == center), "invalid preview return")
        blocks = []
        move(center)
        wait(2, "feedback_ready")
        windows.append(dict(begin=len(cmd), end=len(cmd) + 40, center=center.tolist()))
        cmd.extend(block)
        wait(1, "feedback_back")
    for k, (block, f, high) in enumerate(blocks):
        move(block[0], 90 if k else 55)
        wait(1, f"pose_{k + 1}")
        windows.append(
            {
                "begin": len(cmd),
                "end": len(cmd) + len(block),
                "center": block[0].tolist(),
                "hz": f.tolist(),
                "probe_hz": high.tolist(),
            }
        )
        if replay is not None:
            source = replay["windows"][k]
            windows[-1]["s14"] = {key: source[key] for key in
                                   ("seed", "world", "weights_sha", "waveform_sha", "ref_ticks")}
        cmd.extend(block)
        wait(1)
    # Avoid a second inward excursion just before opening the index finger.
    release = ANCHOR.copy()
    release[0] = min(release[0], cmd[-1][0])
    move(release)
    wait(1, "retreat")
    begin = len(cmd)
    reverse = approach[::-1].copy()
    reverse[:, 0] = np.rint(np.linspace(release[0], aligned[0], len(reverse))).astype(int)
    route, gate = thumb_return(reverse, release, start[12:], SCALE, 0.06, RATE)
    cmd.extend(route)
    # Keep the thumb home. Return the other 12 axes to their pre-PD ticks, with
    # a small in-range reserve only on roots that started near/below the lower limit.
    bounds = np.array(limits_for([{"q": int(q)} for q in start])[1])
    finish = start.copy()
    for axis in (0, 4, 8):
        finish[axis] = max(finish[axis], bounds[axis, 0] + 33)
    move(finish, 30)
    wait(2)
    plan = np.array(cmd)
    z.require(np.max(abs(np.diff(np.vstack((start, plan)), axis=0))) <= 7, "step size")
    z.require(np.array_equal(plan[-1], finish), "return endpoint")
    # Only traverse the measured upright extension on the way in and back.
    aligned_frame = next(i for i, name in gates.items() if name == "aligned")
    axial = plan[:, 13]
    z.require(4500 <= start[13] <= 5117 + MAX_PASSIVE_DRIFT_TICKS and min(axial) >= 4500, "upright start")
    z.require(max(axial[aligned_frame:begin]) <= 5060, "axial probe range")
    for segment in (axial[:aligned_frame], axial[begin:]):
        z.require(max(segment) <= max(5000, start[13]), "upright extension")
    return plan, {
        "amplitude": amplitude,
        "fast": fast,
        "waveform": "s14_feedback" if feedback is not None else (
            "s14_replay" if replay is not None else "excitation"),
        "return_shift_ticks": (finish - start).tolist(),
        "aligned_frame": aligned_frame,
        "windows": windows,
        "gates": gates,
        "thumb_return_frame": begin,
        "id12_return_frame": begin + gate,
        "last_goal_ticks": plan[-1].tolist(),
    }


def screen(model, model_hash, old, amplitude=100, *, fast=False, replay=None, feedback=None):
    cfg, bounds = limits_for(old)
    z.require(cfg["source_sha256"] == model_hash, "model mismatch")
    s = np.array([r["q"] for r in old])
    zero = np.array([z.zero(i, int(q)) for i, q in enumerate(s)])
    z.require(zero[13] == 4096, "unexpected thumb wrap")
    goal = np.maximum(s, zero + np.ceil((model.jnt_range[:, 0] + 0.05) / SCALE)).astype(int)
    z.require(
        set(np.flatnonzero(goal != s)) <= {0, 4, 8, 12} and max(goal - s) <= 100, "unexpected recovery"
    )
    recovery = RecoveryGuard(old, goal.tolist())
    clearance = BoundedClearance(model, zero, SCALE)
    plan, info = build(s, goal, amplitude, fast=fast, replay=replay, feedback=feedback)
    cut = RATE * 20
    prep = predict_preparation(model, s, zero, SCALE, plan[:cut], clearance, RATE)
    z.require(prep["minimum_clearance_m"] >= 0.005, "preparation margin")
    prepared = np.array(prep["last_ticks"])
    lower, upper = np.array(bounds).T
    z.require(np.all((plan[cut:] >= lower) & (plan[cut:] <= upper)), "model target range")
    # Check the nominal motion, including the ordered return, with a delayed position profile.
    dt = model.opt.timestep = 0.005
    data = mj.MjData(model)
    profile = (prepared - zero) * SCALE
    data.qpos[:] = profile
    min_gap, peak = 1.0, 0.0
    substeps = round(1 / RATE / dt)
    for j in range(cut, len(plan)):
        min_gap = min(min_gap, clearance.require_clear(plan[j]))
        for k in range(substeps):
            source = j - int(k < 8)
            delayed = (plan[source] - zero) * SCALE
            profile += np.clip(delayed - profile, -115 * dt * SCALE, 115 * dt * SCALE)
            data.ctrl[:] = profile
            mj.mj_step(model, data)
            pos = data.qpos / SCALE + zero
            min_gap = min(min_gap, clearance.require_clear(pos))
            peak = max(peak, float(abs(data.qvel).max()) / (0.229 * math.tau / 60))
            z.require(np.all((pos >= lower) & (pos <= upper)), ("simulated range", j))
            z.require(peak <= VELOCITY_STOP and max(abs(plan[j] - pos)) <= 97, ("simulated motion", j))
            if replay is not None or feedback is not None:
                z.require(abs(plan[j, 15] - pos[15]) <= 36, ("simulated S14 distal tracking", j))
            if j >= info["id12_return_frame"]:
                z.require(abs(pos[13] - s[13]) <= 12, "simulated ID 13 return")
    z.require(
        not any(w.number for w in data.warning) and max(abs(pos[12:] - s[12:])) <= 12,
        "simulation warning or thumb endpoint",
    )
    info.update(
        preparation=prep, minimum_mm=min_gap * 1000, peak_speed_raw=peak, duration_s=len(plan) / RATE
    )
    return plan, info, clearance, recovery, (prepared, StrictGuard(bounds))


def check_drift(reference, current):
    drift = int(np.max(abs(np.asarray(current) - reference)))
    z.require(drift <= MAX_PASSIVE_DRIFT_TICKS, ("passive drift", drift))


def live_guard(info):
    ordered = ordered_return_guard(info)
    tip_start = None

    def guard(index, rows, last, goal, events):
        nonlocal tip_start
        if index >= 20 * RATE:
            q = np.array([r["q"] for r in rows])
            # The stage reference may lag, even while collect() limits the applied
            # target to measured +/-97 and the previous transmitted goal +/-7.
            z.require(max(abs(q - last)) <= MAX_TRACKING_TICKS, "applied tracking")
            z.require(max(abs(goal - q)) <= MAX_TRACKING_TICKS, "reference tracking")
            transit = index < info["aligned_frame"] or index >= info["thumb_return_frame"]
            upper = max(5060, info["last_goal_ticks"][13] + 12) if transit else 5060
            z.require(4500 <= q[13] <= upper, "axial range")
            z.require(abs(goal[15] - q[15]) <= 36, ("distal tracking", int(goal[15] - q[15])))
            z.require(max(abs(r["cur"]) for r in rows[12:]) < 220, "thumb current")
            if index in info["gates"]:
                name = info["gates"][index]
                z.require(max(abs(r["traj"] - v) for r, v in zip(rows, last)) <= 3, "profile still moving")
                if name == "aligned":
                    z.require(abs(q[13] - 5000) <= 12, "ID 13 not aligned")
                if name == "anchor":
                    tip_start = rows[15]["motor_q"]
                if name == "tip_checked":
                    z.require(
                        tip_start is not None and tip_start - rows[15]["motor_q"] >= 20,
                        "ID 15 raw encoder did not decrease",
                    )
                events.append(
                    {
                        "event": "gate",
                        "stage": name,
                        "frame": index,
                        "thumb": q[12:].tolist(),
                        "raw15": rows[15]["motor_q"],
                    }
                )
                print(name, index / RATE, q[12:].tolist(), flush=True)
        return ordered(index, rows, last, goal, events)

    return guard


@contextmanager
def loop_priority(requested):
    """Change only the controller thread, after simulation and before bus setup."""
    if not requested:
        yield
        return
    policy = os.sched_getscheduler(0)
    param = os.sched_getparam(0)
    try:
        os.sched_setscheduler(0, os.SCHED_RR, os.sched_param(1))
        yield
    finally:
        os.sched_setscheduler(0, policy, param)


def prepare_feedback(model, weights, old):
    import hashlib
    import torch
    from preview_wide_s14 import simulate
    from run_s14 import Feedback, PathClearance, cfg, home

    torch.set_num_threads(1)
    contract, bounds = limits_for(old)
    z.require(contract["names"] == cfg["names"] and contract["zero_ticks"] == cfg["zero"]
              and cfg["dt"] == 1 / RATE, "policy contract mismatch")
    z.require(torch.load(weights, weights_only=True, map_location="cpu")["method"] == "s14",
              "requires S14")
    zero = np.full(16, 2048)
    zero[13] = 4096
    center = ANCHOR.copy()
    center[13] = 4750
    preview = simulate(model, weights, center, steps=40)
    preview.update(center=center.tolist(), weights_sha256=hashlib.sha256(weights.read_bytes()).hexdigest())
    controller = Feedback(weights, zero, SCALE, bounds, PathClearance(model, zero, SCALE))
    # Check the internal trajectory with the same refreshed geometry as measured poses.
    controller.guard.clearance = BoundedClearance(model, zero, SCALE)
    previous = ((center - zero) * SCALE - home) / cfg["scale"]
    controller.policy.step((center - zero) * SCALE, np.zeros(16), previous, True)
    controller.policy.hist = None
    controller.policy.rng.manual_seed(122213)
    return preview, controller


def feedback_source(info, controller):
    """Replace the preview only for live feedback and its exact reverse."""
    check = live_guard(info)
    window, = info["windows"]
    first, end = window["begin"], window["end"]
    center = np.array(window["center"])
    history = []
    z.require(end - first == 40, "S14 feedback duration")

    def command(index, rows, last, scripted, events):
        prev = np.asarray(last)
        target = scripted
        if index == first or index == end + 40:
            z.require(np.array_equal(prev, center), "S14 center mismatch")
        if first <= index < end + 40:
            q = np.array([r["q"] for r in rows])
            profile = np.array([r["traj"] for r in rows])
            z.require(all(v == r["goal"] for v, r in zip(prev, rows, strict=True)),
                      "applied S14 command mismatch")
            if index < end:
                history.append(prev.copy())
                target, detail = controller.next_goal(rows, prev, index == first)
                events.append(dict(event="policy", frame=index-first, **detail))
            else:
                target = history.pop()
                z.require(controller.path_clear(q, target) and controller.path_clear(profile, target),
                          "blocked S14 retrace")
            controller.guard.observe(rows, target)
            z.require(max(abs(target-prev)) <= 7 and max(abs(target-q)) <= 97
                      and 4500 <= target[13] <= 5060, "S14 live envelope")
        return check(index, rows, last, target, events)

    return command


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arm-once", action="store_true")
    parser.add_argument("--amplitude", type=int, choices=(100, 150), default=100)
    parser.add_argument("--fast", action="store_true", help="150 ticks at 0.195-0.215 Hz")
    parser.add_argument("--s14-replay", type=Path, help="Three bounded windows generated by plan_s14.py")
    parser.add_argument("--s14-feedback", type=Path, help="S14 weights for one supervised 2s unloaded pilot")
    parser.add_argument(
        "--rr-loop", action="store_true", help="Use Linux SCHED_RR priority 1 during acquisition"
    )
    args = parser.parse_args()
    if args.s14_feedback and (args.s14_replay or args.fast or args.amplitude != 100):
        parser.error("feedback cannot be combined with an excitation")
    if args.fast and args.amplitude != 150:
        parser.error("--fast requires --amplitude 150")
    replay = None
    if args.s14_replay is not None:
        if args.fast or args.amplitude != 150:
            parser.error("--s14-replay requires --amplitude 150 without --fast")
        replay = json.loads(args.s14_replay.read_text())
        list(s14_blocks(replay))
    model, h = load_hand_model(args.model)
    z.require(HZ == 80 and not (z.CHECKS.disabled() or z.FULL.disabled()), "missing checks")
    z.require(
        z.STOP.current_raw_exclusive == z.GOAL_CURRENT_RAW == 500
        and z.STOP.max_transaction_ms == 25
        and z.STOP.max_sample_gap_ms == 30,
        "unexpected limits",
    )
    z.STOP = replace(z.STOP, velocity_raw=VELOCITY_STOP)
    z.SETTINGS = tuple((a, n, k, {"speed": 11, "acc": 14}.get(k, v)) for a, n, k, v in z.SETTINGS)
    bus = ReversedThumbBus(args.port, "all")
    events = []
    for sig in (signal.SIGHUP, signal.SIGTERM):
        signal.signal(sig, signal.default_int_handler)
    with args.out.open("x") as out:
        try:
            bus.open()
            old = bus.scan()
            start = np.array([r["q"] for r in old])
            events.append(
                {
                    "event": "pre",
                    "rows": old,
                    "model_hash": h,
                    "reversed_id14": True,
                    "reversed_id15": True,
                    "command_hz": RATE,
                    "guard_hz": HZ,
                }
            )
            print("Torque off. Model ticks", start.tolist(), "ID 15 raw", old[15]["motor_q"], flush=True)
            feedback = None
            if args.s14_feedback:
                feedback, controller = prepare_feedback(model, args.s14_feedback, old)
                events[0]["feedback_preview"] = feedback
            plan, info, clearance, recovery, transition = screen(
                model, h, old, args.amplitude, fast=args.fast, replay=replay, feedback=feedback
            )
            events[0]["simulation"] = info
            print("Screen passed", info["minimum_mm"], "mm,", info["duration_s"], "s", flush=True)
            if not args.arm_once:
                return 0
            events[0]["rr_loop"] = args.rr_loop
            with loop_priority(args.rr_loop):
                rows = collect(
                    bus,
                    old,
                    start,
                    plan,
                    clearance,
                    recovery,
                    events,
                    transition,
                    command_hz=RATE,
                    command_source=feedback_source(info, controller) if feedback else live_guard(info),
                    max_goal_step=7,
                    check_passive_pose=lambda q: check_drift(start, q),
                    single_preflight=True,
                )
            measured = np.array([row["q"] for row in rows])
            errors = measured - plan[-1]
            report = dict(
                error_from_start=(measured - start).tolist(),
                error_from_target=errors.tolist(),
                thumb_error=errors[12:].tolist(),
            )
            z.require(
                max(abs(errors[12:])) <= 12
                and max(abs(errors[:12])) <= MAX_TRACKING_TICKS
                and all(rows[i]["goal"] == plan[-1, i] for i in range(16)),
                ("return", report),
            )
            events.append(dict(event="complete", **report))
            print("complete", report, flush=True)
            return 0
        except (Exception, KeyboardInterrupt) as exc:  # noqa: BLE001 - preserve capture on bus failures
            z.report_failure(events, exc)
            return 1
        finally:
            if bus.p.is_open:
                bus.p.closePort()
            for event in events:
                print(json.dumps(event, allow_nan=False), file=out)


if __name__ == "__main__":
    raise SystemExit(main())
