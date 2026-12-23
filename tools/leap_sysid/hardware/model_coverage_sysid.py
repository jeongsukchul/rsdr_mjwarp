"""20-second zero recovery followed by nominal model middle-50% SysID."""

import argparse
import gc
import json
import math
import signal
import time
from dataclasses import asdict, replace
from pathlib import Path

import model_coverage_plan as planner
from model_limits import RecoveryGuard, StrictGuard
import zero_hold as z

GUARD_HZ = 80
LOG_HZ = 10
RECOVERY_SECONDS = 20
LEAD_LIMIT_RAD = 0.15
LEAD_LIMIT_TICKS = math.floor(LEAD_LIMIT_RAD * 4096 / math.tau)


def limited_targets(requested, reference, bounds):
    """Clip commands to both the nominal model and the latest measured position."""
    z.require(len(requested) == len(reference) == len(bounds) == 16, "incomplete lead frame")
    result = []
    for i, (goal, q, (lo, hi)) in enumerate(zip(requested, reference, bounds, strict=True)):
        lower, upper = max(lo, q - LEAD_LIMIT_TICKS), min(hi, q + LEAD_LIMIT_TICKS)
        z.require(lower <= upper, f"ID {i} no feasible lead-limited target")
        result.append(max(lower, min(upper, goal)))
    return result


def build_offsets(design):
    """At 10Hz slew by at most one tick; reach each independently selected endpoint."""
    reference = design["reference_ticks"]
    current = reference.copy()
    offsets = []
    for target in design["epoch_targets"]:
        for _ in range(design["epoch_seconds"] * LOG_HZ):
            current = [q + max(-1, min(1, goal-q)) for q, goal in zip(current, target)]
            offsets.append([q-c for q, c in zip(current, reference)])
        z.require(current == target, "failed to reach planned target command")
    return offsets


def run(bus, events):
    z.require(not (z.CHECKS.disabled() or z.FULL.disabled()), "all checks required")
    old = bus.scan()
    design = planner.plan(old)
    targets_zero = [z.zero(i, row["q"]) for i, row in enumerate(old)]
    z.require(targets_zero == design["reference_ticks"], "nominal zero mismatch")
    recovery = RecoveryGuard(old, targets_zero)
    strict = StrictGuard(recovery.bounds)
    offsets = build_offsets(design)
    duration = design["duration_seconds"]
    max_enabled = RECOVERY_SECONDS + duration + 0.5
    start = z.clock()
    events.append({"event": "pre", "rows": old, "settings": z.SETTINGS,
                   "limits": asdict(z.STOP) | {"hold_seconds": duration,
                                               "max_enabled_seconds": max_enabled},
                   "seed": design["seed"], "hz": LOG_HZ, "guard_hz": GUARD_HZ,
                   "steps": len(offsets), "amplitude": 0,
                   "amplitudes_ticks": [(hi-lo)//2 for lo, hi in design["central_50_ticks"]],
                   "epoch_steps": design["epoch_seconds"] * LOG_HZ,
                   "coverage": 0.5, "recovery_seconds": RECOVERY_SECONDS,
                   "lead_limit_rad": LEAD_LIMIT_RAD, "lead_limit_ticks": LEAD_LIMIT_TICKS,
                   "bounds_ticks": design["bounds_ticks"],
                   "central_50_ticks": design["central_50_ticks"],
                   "initial_outside": design["initial_outside"],
                   "source_sha256": design["source_sha256"]})
    events.append({"event": "design", "center": targets_zero, "offsets": offsets,
                   "epoch_targets": design["epoch_targets"]})
    print("Model-limited recovery: initial outside IDs", design["initial_outside"], flush=True)
    print("Coverage duration seconds", duration, "log Hz", LOG_HZ,
          "guard Hz", GUARD_HZ, flush=True)
    previous = None

    def sample(stage, targets, guard, record=True, step=None, initial_goals=None,
               requested=None, reference=None):
        nonlocal previous
        before = z.clock()
        rows = bus.sync_rows()
        end = z.clock()
        frame = {"event": stage, "t": end-start, "read_ms": (end-before)*1000,
                 "rows": rows, "target": targets.copy()}
        if initial_goals is not None:
            frame["initial_goals"] = initial_goals
        if requested is not None:
            frame["requested_target"] = requested.copy()
            frame["command_reference_q"] = reference.copy()
        try:
            z.validate_all(frame, old, targets, previous, z.FULL)
            if isinstance(guard, RecoveryGuard):
                guard.observe(rows, stage)
            else:
                guard.observe(rows, targets)
        except BaseException:
            events.append(frame)
            raise
        previous = frame
        if record:
            if step is not None:
                frame["step"] = step
            events.append(frame)
        return rows

    def send(address, size, values):
        if address == 116:
            for i, (value, (low, high)) in enumerate(zip(values, design["bounds_ticks"], strict=True)):
                z.require(low <= value <= high, f"ID {i} goal outside model")
        before = z.clock()
        bus.sync_set(address, size, values)
        z.require((z.clock()-before)*1000 < z.STOP.max_transaction_ms,
                  ("sync write deadline", address))

    for _ in range(z.STOP.rest_samples):
        before = z.clock()
        sample("rest", targets_zero, recovery)
        time.sleep(max(0, 1/GUARD_HZ - (z.clock()-before)))
    was_gc_enabled = gc.isenabled()
    gc.disable()
    try:
        for address, size, key, value in z.SETTINGS:
            send(address, size, [value]*16)
            rows = bus.sync_rows()
            z.require(len(rows) == 16 and all(r["torque"] == r["hw"] == 0
                      and r[key] == value for r in rows), ("setup readback", key))
            recovery.observe(rows, "setup")
        previous = None
        rows = sample("preload", targets_zero, recovery)
        prior_goals = [row["goal"] for row in rows]
        enabled = z.clock()
        send(64, 1, [1]*16)
        rows = sample("enabled", targets_zero, recovery, initial_goals=prior_goals)
        reference = [row["q"] for row in rows]
        last_targets = limited_targets(targets_zero, reference, design["bounds_ticks"])
        send(116, 4, last_targets)
        begin = z.clock()
        last_rows = rows
        for j in range(RECOVERY_SECONDS * GUARD_HZ + 1):
            time.sleep(max(0, begin + j/GUARD_HZ - z.clock()))
            z.require(z.clock()-enabled < RECOVERY_SECONDS + 0.25, "recovery deadline")
            if j and j % (GUARD_HZ // LOG_HZ) == 0:
                reference = [row["q"] for row in last_rows]
                targets = limited_targets(targets_zero, reference, design["bounds_ticks"])
                if targets != last_targets:
                    send(116, 4, targets)
                last_targets = targets
            last_rows = sample("hold", last_targets, recovery,
                               requested=targets_zero, reference=reference)
            events[-1]["event"] = "recovery"
        strict.observe(last_rows, last_targets)
        print("Zero recovery complete; entering model-bounded coverage", flush=True)
        begin = z.clock()
        reference = [row["q"] for row in last_rows]
        for frame_idx in range(duration * GUARD_HZ):
            time.sleep(max(0, begin + frame_idx/GUARD_HZ - z.clock()))
            z.require(z.clock()-enabled < max_enabled, "enable deadline")
            index = frame_idx // (GUARD_HZ//LOG_HZ)
            requested = [c+d for c, d in zip(targets_zero, offsets[index])]
            if frame_idx % (GUARD_HZ // LOG_HZ) == 0:
                reference = [row["q"] for row in last_rows]
                targets = limited_targets(requested, reference, design["bounds_ticks"])
                if targets != last_targets:
                    send(116, 4, targets)
                last_targets = targets
            record = frame_idx % (GUARD_HZ//LOG_HZ) == 0
            last_rows = sample("hold", last_targets, strict, record=record,
                               step=index if record else None,
                               requested=requested, reference=reference)
            if frame_idx % (design["epoch_seconds"]*GUARD_HZ) == 0:
                print("Coverage epoch", frame_idx // (design["epoch_seconds"]*GUARD_HZ)+1,
                      "/", design["epochs"], flush=True)
            if frame_idx % (60*GUARD_HZ) == 0:
                minimum_margin = min(min(row["q"]-low, high-row["q"])
                                     for row, (low, high) in zip(last_rows, design["bounds_ticks"]))
                print("Coverage seconds", frame_idx//GUARD_HZ,
                      "current_frame_max_abs_current", max(abs(row["cur"]) for row in last_rows),
                      "current_frame_max_temp_c", max(row["temp"] for row in last_rows),
                      "current_frame_min_model_margin_ticks", minimum_margin, flush=True)
        z.require(z.clock()-enabled < max_enabled, "enable deadline")
    finally:
        try:
            z.protected_shutdown(z.shutdown_all, bus, old, events)
        finally:
            if was_gc_enabled:
                gc.enable()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port")
    parser.add_argument("--velocity-stop-raw", type=int, default=z.STOP.velocity_raw,
                        help="Absolute present-velocity stop in raw units for this run")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--arm", action="store_true")
    args = parser.parse_args()
    z.require(args.velocity_stop_raw > 0, "velocity stop must be positive")
    z.STOP = replace(z.STOP, velocity_raw=args.velocity_stop_raw)
    if not (args.check or args.arm):
        print("Preview only; use --check with a port for nominal model coverage.")
        return 0
    z.require(args.port, "port required")
    if args.arm:
        raise RuntimeError("Legacy coverage motion overlaps nominal hand geometry; "
                           "use a collision-screened trajectory and validate the real mapping first")
    if args.check:
        bus = z.Bus(args.port, "all")
        try:
            bus.open()
            print(json.dumps(planner.plan(bus.scan()), indent=2))
        finally:
            if bus.p.is_open:
                bus.p.closePort()
        return 0

    def interrupt(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupt)
    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, interrupt)
    bus = z.Bus(args.port, "all")
    out = Path(__file__).resolve().parents[1] / "new_logs"
    out.mkdir(exist_ok=True)
    path = out / f"model_coverage_{time.time_ns()}.jsonl"
    events = []
    result = 0
    with path.open("x") as log:
        try:
            bus.open()
            run(bus, events)
            events.append({"event": "complete"})
        except (Exception, KeyboardInterrupt) as exc:
            z.report_failure(events, exc)
            result = 1
        finally:
            if bus.p.is_open:
                bus.p.closePort()
            for event in events:
                print(json.dumps(event, allow_nan=False), file=log)
            print(path, flush=True)
    return result


if __name__ == "__main__":
    raise SystemExit(main())
