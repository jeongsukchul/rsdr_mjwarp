"""Simultaneous 16-axis low-amplitude SysID. Preview by default."""

import argparse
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


def excitation(amplitude=AMPLITUDE):
    """Independent bounded piecewise-ramped offsets in integer encoder ticks."""
    rng = random.Random(SEED)
    offsets = [0] * AXES
    target = [0] * AXES
    plan = []
    for step in range(STEPS):
        if step % EPOCH_STEPS == 0:
            target = [rng.choice((-amplitude, amplitude)) for _ in range(AXES)]
        if step % SLEW_STEPS == 0:
            offsets = [q + max(-1, min(1, r - q)) for q, r in zip(offsets, target)]
        plan.append(offsets.copy())
    return plan


def run(bus, events, amplitude=AMPLITUDE):
    z.require(not (z.CHECKS.disabled() or z.FULL.disabled()), "all checks required")
    old = bus.scan()
    origin = z.clock()
    events.append({"event": "pre", "rows": old, "settings": z.SETTINGS,
                   "limits": asdict(z.STOP), "seed": SEED, "hz": HZ,
                   "amplitude": amplitude, "epoch_steps": EPOCH_STEPS,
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
        events.append({"event": "design", "center": center, "offsets": excitation(amplitude)})
        enabled = z.clock()
        send(64, 1, [1] * AXES)
        sample("enabled", center, goals)
        begin = z.clock()
        last_targets = goals
        for step, offsets in enumerate(excitation(amplitude)):
            time.sleep(max(0, begin + step / HZ - z.clock()))
            z.require(z.clock() - enabled < z.STOP.max_enabled_seconds, "enable deadline")
            targets = [c + d for c, d in zip(center, offsets)]
            if targets != last_targets:
                send(116, 4, targets)
            sample("hold", targets)
            events[-1]["step"] = step
            last_targets = targets
            z.require(z.clock() - enabled < z.STOP.max_enabled_seconds, "enable deadline")
    finally:
        z.protected_shutdown(z.shutdown_all, bus, old, events)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port")
    parser.add_argument("--arm", action="store_true")
    parser.add_argument("--amplitude", type=int, choices=(2, 4), default=AMPLITUDE)
    args = parser.parse_args()
    print(json.dumps({"axes": AXES, "hz": HZ, "steps": STEPS, "amplitude_ticks": args.amplitude,
                      "seed": SEED, "limits": asdict(z.STOP), "settings": z.SETTINGS}))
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
            run(bus, events, args.amplitude)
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
