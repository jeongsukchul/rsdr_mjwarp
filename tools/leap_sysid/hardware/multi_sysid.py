"""Simultaneous 16-axis low-amplitude SysID. Preview by default."""

import argparse
import gc
import json
import random
import signal
import time
from dataclasses import asdict
from pathlib import Path

import zero_hold as z

AXES = 16
HZ = 80
STEPS = 800
AMPLITUDE = 2
EPOCH_STEPS = 40
SLEW_STEPS = 8
SEED = 17


def excitation(amplitude=AMPLITUDE, amplitudes=None, steps=STEPS, epoch_steps=EPOCH_STEPS):
    """Independent bounded piecewise-ramped offsets in integer encoder ticks."""
    amplitudes = [amplitude] * AXES if amplitudes is None else list(amplitudes)
    z.require(len(amplitudes) == AXES and all(type(x) is int and 1 <= x <= 50
              for x in amplitudes), "expected 16 amplitudes from 1 to 50 ticks")
    z.require(steps > 0 and epoch_steps > 0 and steps % epoch_steps == 0,
              "duration must contain complete epochs")
    rng = random.Random(SEED)
    offsets = [0] * AXES
    target = [0] * AXES
    plan = []
    for step in range(steps):
        if step % epoch_steps == 0:
            target = [rng.choice((-a, a)) for a in amplitudes]
        if step % SLEW_STEPS == 0:
            offsets = [q + max(-1, min(1, r - q)) for q, r in zip(offsets, target)]
        plan.append(offsets.copy())
    return plan


def run(bus, events, amplitude=AMPLITUDE, amplitudes=None, steps=STEPS,
        epoch_steps=EPOCH_STEPS):
    z.require(not (z.CHECKS.disabled() or z.FULL.disabled()), "all checks required")
    amplitudes = [amplitude] * AXES if amplitudes is None else list(amplitudes)
    plan = excitation(amplitude, amplitudes, steps, epoch_steps)
    max_enabled_seconds = steps / HZ + 0.25
    effective_limits = asdict(z.STOP) | {"hold_seconds": steps / HZ,
                                         "max_enabled_seconds": max_enabled_seconds}
    old = bus.scan()
    origin = z.clock()
    events.append({"event": "pre", "rows": old, "settings": z.SETTINGS,
                   "limits": effective_limits, "seed": SEED, "hz": HZ, "steps": steps,
                   "amplitude": amplitude, "amplitudes_ticks": amplitudes,
                   "epoch_steps": epoch_steps,
                   "slew_steps": SLEW_STEPS})
    previous = None

    def sample(stage, targets, initial_goals=None):
        nonlocal previous
        start = z.clock()
        rows = bus.sync_rows()
        end = z.clock()
        frame = {"event": stage, "t": end - origin, "read_ms": (end-start)*1000,
                 "rows": rows, "target": targets.copy()}
        if initial_goals is not None:
            frame["initial_goals"] = initial_goals
        events.append(frame)
        z.validate_all(frame, old, targets, previous, z.FULL)
        previous = frame
        return rows

    def send(addr, size, values):
        start = z.clock()
        bus.sync_set(addr, size, values)
        z.require((z.clock()-start)*1000 < z.STOP.max_transaction_ms,
                  ("sync write deadline", addr))

    rest_targets = [r["q"] for r in old]
    for _ in range(z.STOP.rest_samples):
        start = z.clock()
        sample("rest", rest_targets)
        time.sleep(max(0, z.STOP.sample_period_ms / 1000 - (z.clock()-start)))

    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        for addr, size, key, value in z.SETTINGS:
            send(addr, size, [value] * AXES)
            rows = bus.sync_rows()
            z.require(len(rows) == AXES and all(r["torque"] == r["hw"] == 0
                      and r[key] == value for r in rows), ("setup readback", key))
        previous = None
        rows = sample("preload", rest_targets)
        center = [r["q"] for r in rows]
        goals = [r["goal"] for r in rows]
        events.append({"event": "design", "center": center, "offsets": plan})
        enabled = z.clock()
        send(64, 1, [1] * AXES)
        sample("enabled", center, goals)
        begin = z.clock()
        last_targets = goals
        for step, offsets in enumerate(plan):
            time.sleep(max(0, begin + step / HZ - z.clock()))
            z.require(z.clock() - enabled < max_enabled_seconds, "enable deadline")
            targets = [c + d for c, d in zip(center, offsets)]
            if targets != last_targets:
                send(116, 4, targets)
            sample("hold", targets)
            events[-1]["step"] = step
            last_targets = targets
            z.require(z.clock() - enabled < max_enabled_seconds, "enable deadline")
    finally:
        try:
            z.protected_shutdown(z.shutdown_all, bus, old, events)
        finally:
            if gc_was_enabled:
                gc.enable()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port")
    parser.add_argument("--arm", action="store_true")
    parser.add_argument("--amplitude", type=int, choices=(2, 4, 20, 50), default=AMPLITUDE)
    parser.add_argument("--axis-amplitudes", help="16 comma-separated values, each 1..50 ticks")
    parser.add_argument("--duration-seconds", type=int, choices=(10, 144, 288), default=10)
    parser.add_argument("--epoch-seconds", type=float, choices=(0.5, 6.0, 12.0), default=0.5)
    args = parser.parse_args()
    try:
        amplitudes = ([int(v) for v in args.axis_amplitudes.split(",")]
                      if args.axis_amplitudes else [args.amplitude] * AXES)
        steps = args.duration_seconds * HZ
        epoch_steps = round(args.epoch_seconds * HZ)
        excitation(args.amplitude, amplitudes, steps, epoch_steps)
        if max(amplitudes) > 20:
            z.require(args.duration_seconds == 288 and args.epoch_seconds == 12,
                      "excitation above 20 ticks requires 288 seconds and 12-second epochs")
        elif max(amplitudes) == 20:
            z.require(args.duration_seconds == 144 and args.epoch_seconds == 6,
                      "20-tick excitation requires 144 seconds and 6-second epochs")
    except (ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    limits = asdict(z.STOP) | {"hold_seconds": args.duration_seconds,
                               "max_enabled_seconds": args.duration_seconds + 0.25}
    print(json.dumps({"axes": AXES, "hz": HZ, "steps": steps, "epoch_seconds": args.epoch_seconds,
                      "amplitudes_ticks": amplitudes, "seed": SEED,
                      "limits": limits, "settings": z.SETTINGS}))
    if not args.arm:
        print("Preview only; no device access.")
        return 0
    z.require(args.port, "port required")
    z.require(input("Clear hand, power cutoff ready. Type SYSID-ALL: ") == "SYSID-ALL", "cancel")

    def interrupt(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, interrupt)
    bus = z.Bus(args.port, "all")
    out = Path(__file__).resolve().parents[1] / "new_logs"
    out.mkdir(exist_ok=True)
    path = out / f"multi_sysid_{time.time_ns()}.jsonl"
    events = []
    result = 0
    with path.open("x") as log:
        try:
            bus.open()
            run(bus, events, args.amplitude, amplitudes, steps, epoch_steps)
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
