"""LEAP XC330 mode 5. One or all joints, already at calibrated zero. No homing sweep."""

import argparse
import json
import signal
import sys
import time
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path

# Temporary RAM values, in Dynamixel register units. Not MuJoCo gain units.
P_GAIN, I_GAIN, D_GAIN = 600, 0, 200
GOAL_CURRENT_RAW = 80
PROFILE_ACCEL, PROFILE_SPEED = 2, 2
BAUD = 4_000_000
TURN = 4096
ZERO = tuple(0 if i == 13 else 2048 for i in range(16))


@dataclass(frozen=True)
class Limits:
    # Trial limits, not manufacturer ratings. Full limits always apply when torque can be enabled.
    start_error_ticks: int = 2
    rest_drift_ticks: int = 1
    rest_velocity_raw: int = 2
    rest_current_raw_exclusive: int = 5
    tracking_error_ticks: int = 6
    travel_from_start_ticks: int = 8
    profile_error_ticks: int = 6
    current_raw_exclusive: int = 70
    velocity_raw: int = 8
    temp_c_exclusive: int = 38
    voltage_min_dV: int = 48
    voltage_max_dV: int = 55
    watchdog_20ms: int = 5
    max_transaction_ms: float = 12.0
    max_sample_gap_ms: float = 30.0
    sample_period_ms: float = 12.5
    rest_samples: int = 40
    hold_seconds: float = 3.0
    max_enabled_seconds: float = 3.25
    off_attempts: int = 3


STOP = Limits()


@dataclass(frozen=True)
class Checks:
    """False skips one diagnostic stop in --check and --replay only."""

    start_error: bool = True
    rest_drift: bool = True
    rest_current: bool = True
    rest_velocity: bool = True
    tracking_error: bool = True
    travel: bool = True
    profile_error: bool = True
    profile_travel: bool = True
    current: bool = True
    velocity: bool = True
    temperature: bool = True
    voltage_min: bool = True
    voltage_max: bool = True
    read_deadline: bool = True
    sample_gap: bool = True
    stale_tick: bool = True

    def __post_init__(self):
        for name, value in asdict(self).items():
            if type(value) is not bool:
                raise TypeError(f"{name} requires True or False")

    def disabled(self):
        return [name for name, value in asdict(self).items() if not value]


CHECKS = Checks()
FULL = Checks()


# Address, byte width, decoded field, requested value. Watchdog written last.
SETTINGS = (
    (102, 2, "gc", GOAL_CURRENT_RAW),
    (80, 2, "d", D_GAIN),
    (82, 2, "i", I_GAIN),
    (84, 2, "p", P_GAIN),
    (108, 4, "acc", PROFILE_ACCEL),
    (112, 4, "speed", PROFILE_SPEED),
    (98, 1, "watch", STOP.watchdog_20ms),
)
FIELDS = {
    "torque": (64, 1),
    "hw": (70, 1),
    "d": (80, 2),
    "i": (82, 2),
    "p": (84, 2),
    "watch": (98, 1),
    "gc": (102, 2),
    "acc": (108, 4),
    "speed": (112, 4),
    "goal": (116, 4),
    "tick": (120, 2),
    "cur": (126, 2),
    "v": (128, 4),
    "q": (132, 4),
    "traj": (140, 4),
    "voltage": (144, 2),
    "temp": (146, 1),
}
clock = time.monotonic


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def zero(axis, q):
    # Preserve the current turn at the thumb wrap boundary.
    return ((q + TURN // 2) // TURN) * TURN if axis == 13 else ZERO[axis]


class Bus:
    def __init__(self, port, axis):
        from dynamixel_sdk import PacketHandler, PortHandler

        self.p = PortHandler(port)
        self.h = PacketHandler(2.0)
        self.axis = axis

    def open(self):
        require(self.p.setBaudRate(BAUD), "port open failed")
        if sys.platform.startswith("linux"):
            import fcntl
            import termios

            fcntl.flock(self.p.ser.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.ioctl(self.p.ser.fileno(), termios.TIOCEXCL)

    def read(self, axis, a, n):
        data, rc, err = self.h.readTxRx(self.p, axis, a, n)
        require(rc == err == 0 and len(data) == n, ("read", axis, a, rc, err))
        return bytes(data)

    def sample(self, axis):
        return self.decode(self.read(axis, 64, 83))

    def sync_rows(self):
        order = list(reversed(range(16)))
        rc = self.h.syncReadTx(self.p, 64, 83, order, len(order), False)
        require(rc == 0, ("sync read tx", rc))
        rows = [None] * 16
        for axis in order:
            data, rc, err = self.h.readRx(self.p, axis, 83)
            require(rc == err == 0 and len(data) == 83, ("sync read", axis, rc, err))
            rows[axis] = self.decode(bytes(data))
        return rows

    def sync_set(self, a, n, values):
        require(len(values) == 16, "expected exactly 16 values")
        param = []
        for i, value in enumerate(values):
            param.append(i)
            param.extend(value.to_bytes(n, "little", signed=a == 116))
        rc = self.h.syncWriteTxOnly(self.p, a, n, param, len(param))
        require(rc == 0, ("sync write", a, rc))

    @staticmethod
    def decode(data):
        return {
            k: int.from_bytes(
                data[a - 64 : a - 64 + n],
                "little",
                signed=k in ("watch", "cur", "v", "q", "traj", "goal"),
            )
            for k, (a, n) in FIELDS.items()
        }

    def scan(self):
        rows = []
        for i in range(16):
            b = self.read(i, 0, 64)
            require(
                int.from_bytes(b[:2], "little") == 1240
                and b[7] == i
                and b[10] == 0
                and b[11] == 5
                and b[20:24] == bytes(4),
                ("configuration", i),
            )
            require(
                int.from_bytes(b[38:40], "little") >= GOAL_CURRENT_RAW,
                ("current limit", i),
            )
            r = self.sample(i)
            require(r["torque"] == r["hw"] == r["watch"] == 0, ("bus not idle", i))
            rows.append(r)
        return rows

    def prepare_off(self):
        # This port is exclusively owned by this single-threaded script.
        # A signal during SDK RX can leave its in-process busy flag set.
        self.p.is_using = False

    def set(self, a, n, value):
        data = value.to_bytes(n, "little", signed=a == 116)
        rc, err = self.h.writeTxRx(self.p, self.axis, a, n, list(data))
        require(rc == err == 0, ("write", a, rc, err))
        require(self.read(self.axis, a, n) == data, ("readback", a))


def guard(r, start, target, enabled, goal, checks=FULL):
    require(r["hw"] == 0 and r["torque"] == int(enabled), "hardware or torque")
    require(goal is None or r["goal"] == goal, "goal readback")
    require(
        not checks.voltage_min or r["voltage"] >= STOP.voltage_min_dV, "low voltage"
    )
    require(
        not checks.voltage_max or r["voltage"] <= STOP.voltage_max_dV, "high voltage"
    )
    require(not checks.temperature or r["temp"] < STOP.temp_c_exclusive, "temperature")
    require(not checks.current or abs(r["cur"]) < STOP.current_raw_exclusive, "current")
    require(not checks.velocity or abs(r["v"]) <= STOP.velocity_raw, "velocity")
    require(
        not checks.tracking_error or abs(r["q"] - target) <= STOP.tracking_error_ticks,
        "zero error",
    )
    require(
        not checks.travel or abs(r["q"] - start) <= STOP.travel_from_start_ticks,
        "travel",
    )
    if not enabled:
        return
    require(
        not checks.profile_error or abs(r["q"] - r["traj"]) <= STOP.profile_error_ticks,
        "profile error",
    )
    require(
        not checks.profile_travel
        or abs(r["traj"] - target) <= STOP.profile_error_ticks,
        "profile travel",
    )


def check_rest(r, start, target, checks=FULL):
    guard(r, start, target, False, None, checks)
    require(
        not checks.start_error or abs(r["q"] - target) <= STOP.start_error_ticks,
        "not at calibrated zero",
    )
    require(
        not checks.rest_drift or abs(r["q"] - start) <= STOP.rest_drift_ticks,
        "rest drift",
    )
    require(
        not checks.rest_current or abs(r["cur"]) < STOP.rest_current_raw_exclusive,
        "rest current",
    )
    require(
        not checks.rest_velocity or abs(r["v"]) <= STOP.rest_velocity_raw,
        "rest velocity",
    )


def timing(checks, read_ms, end, tick, last):
    require(
        not checks.read_deadline or read_ms < STOP.max_transaction_ms, "read deadline"
    )
    if last is not None:
        require(
            not checks.sample_gap or (end - last[0]) * 1000 < STOP.max_sample_gap_ms,
            "late frame",
        )
        require(not checks.stale_tick or tick != last[1], "stale frame")


def replay(path, checks):
    """Re-evaluate recorded samples only. Never connects to a controller."""
    with path.open(encoding="utf-8") as src:
        pre = json.loads(src.readline())
        require(pre["event"] == "pre", "expected zero_hold log")
        if pre["axis"] == "all":
            return replay_all(src, pre, checks)
        start = pre["rows"][pre["axis"]]["q"]
        target = pre["target"]
        require(
            not checks.start_error or abs(start - target) <= STOP.start_error_ticks,
            "outside start window",
        )
        last = None
        count = 0
        for line in src:
            r = json.loads(line)
            stage = r["event"]
            if stage not in ("rest", "preload", "enabled", "hold"):
                if stage in ("abort", "complete"):
                    print("Original result:", stage, r.get("reason", ""))
                continue
            if stage == "preload":
                last = None
            timing(checks, r["read_ms"], r["t"], r["tick"], last)
            last = (r["t"], r["tick"])
            if stage in ("rest", "preload"):
                check_rest(r, start, target, checks)
                if stage == "preload" and r.get("initial_goal") is not None:
                    require(r["goal"] == r["initial_goal"], "preload goal readback")
            else:
                guard(
                    r,
                    start,
                    target,
                    True,
                    target if stage == "hold" else r.get("initial_goal", start),
                    checks,
                )
            count += 1
        require(count > 0, "no recorded samples")
        print(f"Diagnostics only: {count} recorded samples evaluated.")


def shutdown(bus, old, events):
    for attempt in range(STOP.off_attempts):
        try:
            if isinstance(bus, Bus):
                bus.prepare_off()
            bus.set(64, 1, 0)
            break
        except Exception as exc:  # noqa: BLE001 - retry OFF for any SDK failure
            try:
                print(
                    "OFF UNVERIFIED - CUT POWER NOW", exc, file=sys.stderr, flush=True
                )
            except OSError:
                pass  # Lost SSH terminal must not prevent the next OFF attempt.
            events.append({"event": "off_error", "error": str(exc)})
    else:
        raise RuntimeError("OFF unverified, cut power immediately")
    events.append({"event": "off", "verified": True})
    # Never restore an old position command. Check torque before each RAM write.
    r = bus.sample(bus.axis)
    require(
        r["torque"] == r["hw"] == 0 and r["watch"] in (0, STOP.watchdog_20ms),
        "OFF confirmed, inspect device before restoring settings",
    )
    for a, n, k, _ in reversed(SETTINGS):
        require(bus.read(bus.axis, 64, 1) == bytes(1), "OFF lost during restore")
        bus.set(a, n, old[k])
    rows = bus.scan()
    require(
        all(rows[bus.axis][k] == old[k] for _, _, k, _ in SETTINGS), "restore mismatch"
    )
    events.append({"event": "post", "rows": rows, "restored": True})
    print("16/16 OFF, RAM settings restored", flush=True)
    require(attempt == 0, "OFF required retry, inspect communication")


def run(bus, arm, events):
    if arm:
        require(
            not CHECKS.disabled() and not FULL.disabled(),
            "all checks required for torque",
        )
    if bus.axis == "all":
        return run_all(bus, arm, events)
    checks = Checks() if arm else CHECKS
    t0 = clock()
    rows = bus.scan()
    axis = bus.axis
    old = rows[axis]
    start = old["q"]
    target = zero(axis, start)
    events.append(
        {
            "event": "pre",
            "checks": asdict(checks),
            "armed_run": arm,
            "rows": rows,
            "axis": axis,
            "target": target,
            "limits": asdict(STOP),
            "settings": SETTINGS,
        }
    )
    print(f"ID {axis}: q={start}, zero={target}, signed error={start - target} ticks")
    require(
        not checks.start_error or abs(start - target) <= STOP.start_error_ticks,
        "outside start window, no motion",
    )
    last = None

    def sample(stage, initial_goal=None):
        nonlocal last
        begin = clock()
        r = bus.sample(axis)
        end = clock()
        events.append(
            dict(
                event=stage,
                t=end - t0,
                read_ms=(end - begin) * 1000,
                initial_goal=initial_goal,
                **r,
            )
        )
        timing(checks, (end - begin) * 1000, end, r["tick"], last)
        last = (end, r["tick"])
        return r

    for _ in range(STOP.rest_samples):
        r = sample("rest")
        check_rest(r, start, target, checks)
        require(r["watch"] == 0, "watchdog not clear")
        time.sleep(STOP.sample_period_ms / 1000)
    if not arm:
        print(
            "Partial diagnostics only. No writes."
            if checks.disabled()
            else "Read-only precheck passed. No writes."
        )
        return
    try:
        for a, n, k, value in SETTINGS:
            require(bus.read(axis, 64, 1) == bytes(1), "unexpected torque")
            bus.set(a, n, value)
        last = None
        r = sample("preload")
        check_rest(r, start, target)
        require(all(r[k] == v for _, _, k, v in SETTINGS), "preload mismatch")
        initial_goal = r["q"]
        sent = clock()
        bus.set(116, 4, initial_goal)
        require(
            (clock() - sent) * 1000 < STOP.max_transaction_ms, "preload write deadline"
        )
        r = sample("preload", initial_goal)
        check_rest(r, start, target)
        require(
            r["goal"] == initial_goal and all(r[k] == v for _, _, k, v in SETTINGS),
            "preload goal readback",
        )
        enabled = clock()
        bus.set(64, 1, 1)
        require(
            (clock() - enabled) * 1000 < STOP.max_transaction_ms,
            "enable write deadline",
        )
        r = sample("enabled", initial_goal)
        guard(r, start, target, True, initial_goal)
        require(
            abs(r["q"] - target) <= STOP.start_error_ticks
            and all(r[k] == v for _, _, k, v in SETTINGS),
            "enable mismatch",
        )
        sent = clock()
        bus.set(116, 4, target)
        require(
            (clock() - sent) * 1000 < STOP.max_transaction_ms, "goal write deadline"
        )
        begin = clock()
        j = 0
        while True:
            time.sleep(max(0, begin + j * STOP.sample_period_ms / 1000 - clock()))
            require(clock() - enabled < STOP.max_enabled_seconds, "enable deadline")
            r = sample("hold")
            guard(r, start, target, True, target)
            require(all(r[k] == v for _, _, k, v in SETTINGS), "settings changed")
            require(clock() - enabled < STOP.max_enabled_seconds, "enable deadline")
            if clock() - begin >= STOP.hold_seconds:
                return
            j += 1
    finally:
        protected_shutdown(shutdown, bus, old, events)


def protected_shutdown(cleanup, bus, old, events):
    signals = [signal.SIGINT, signal.SIGTERM]
    if hasattr(signal, "SIGHUP"):
        signals.append(signal.SIGHUP)
    handlers = {sig: signal.getsignal(sig) for sig in signals}
    try:
        for sig in handlers:
            signal.signal(sig, signal.SIG_IGN)
        cleanup(bus, old, events)
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)


def start_all(rows, targets, checks):
    require(len(rows) == len(targets) == 16, "incomplete start frame")
    errors = [r["q"] - target for r, target in zip(rows, targets, strict=True)]
    print("ID 0..15 signed zero errors (ticks):", errors)
    bad = {i: e for i, e in enumerate(errors) if abs(e) > STOP.start_error_ticks}
    require(not checks.start_error or not bad, ("outside start window, no motion", bad))


def validate_all(frame, old, targets, previous, checks):
    rows = frame["rows"]
    stage = frame["event"]
    require(len(rows) == 16, "incomplete sync frame")
    for i, r in enumerate(rows):
        try:
            last = (
                None
                if previous is None
                else (previous["t"], previous["rows"][i]["tick"])
            )
            timing(checks, frame["read_ms"], frame["t"], r["tick"], last)
            q = old[i]["q"]
            if stage in ("rest", "preload"):
                check_rest(r, q, targets[i], checks)
                if stage == "preload" and "initial_goals" in frame:
                    require(
                        r["goal"] == frame["initial_goals"][i], "preload goal readback"
                    )
            else:
                goal = targets[i]
                if stage == "enabled":
                    goal = frame["initial_goals"][i] if "initial_goals" in frame else q
                guard(r, q, targets[i], True, goal, checks)
            if stage == "rest":
                require(r["watch"] == 0, "watchdog not clear")
            else:
                require(all(r[k] == v for _, _, k, v in SETTINGS), "settings mismatch")
            if stage == "enabled":
                require(
                    abs(r["q"] - targets[i]) <= STOP.start_error_ticks,
                    "enable mismatch",
                )
        except RuntimeError as exc:
            raise RuntimeError(f"ID {i} {stage}: {exc}") from exc


def replay_all(src, pre, checks):
    old = pre["rows"]
    targets = pre["target"]
    start_all(old, targets, checks)
    last = None
    count = 0
    for line in src:
        frame = json.loads(line)
        stage = frame["event"]
        if stage in ("abort", "complete"):
            print("Original result:", stage, frame.get("reason", ""))
        if stage not in ("rest", "preload", "enabled", "hold"):
            continue
        validate_all(frame, old, targets, None if stage == "preload" else last, checks)
        last = frame
        count += 1
    require(count > 0, "no recorded samples")
    print(f"Diagnostics only: {count} recorded 16-axis frames evaluated.")


def shutdown_all(bus, old, events):
    # Sync Write has no per-axis acknowledgement. Require fresh readback.
    for attempt in range(STOP.off_attempts):
        try:
            if isinstance(bus, Bus):
                bus.prepare_off()
            bus.sync_set(64, 1, [0] * 16)
            rows = bus.sync_rows()
            require(
                len(rows) == 16 and all(r["torque"] == 0 for r in rows), "partial OFF"
            )
            break
        except Exception as exc:  # noqa: BLE001 - retry OFF on every SDK error
            try:
                print(
                    "OFF UNVERIFIED - CUT POWER NOW", exc, file=sys.stderr, flush=True
                )
            except OSError:
                pass  # Lost SSH terminal must not prevent the next OFF attempt.
            events.append({"event": "off_error", "error": str(exc)})
    else:
        raise RuntimeError("OFF unverified, cut power immediately")
    events.append({"event": "off", "verified": True, "rows": rows})
    require(
        all(r["hw"] == 0 and r["watch"] in (0, STOP.watchdog_20ms) for r in rows),
        "OFF confirmed, inspect hardware before restoration",
    )
    for a, n, k, _ in reversed(SETTINGS):
        bus.sync_set(a, n, [r[k] for r in old])
        rows = bus.sync_rows()
        require(
            len(rows) == 16
            and all(
                r["torque"] == r["hw"] == 0 and r[k] == old[i][k]
                for i, r in enumerate(rows)
            ),
            ("restore mismatch", k),
        )
    post = bus.scan()
    require(
        len(post) == 16
        and all(
            r[k] == old[i][k] for i, r in enumerate(post) for _, _, k, _ in SETTINGS
        ),
        "post mismatch",
    )
    events.append({"event": "post", "rows": post, "restored": True})
    print("16/16 OFF, RAM settings restored", flush=True)
    require(attempt == 0, "OFF required retry, inspect communication")


def run_all(bus, arm, events):
    require(
        not arm or not (CHECKS.disabled() or FULL.disabled()),
        "all checks required for torque",
    )
    checks = FULL if arm else CHECKS
    origin = clock()
    old = bus.scan()
    targets = [zero(i, r["q"]) for i, r in enumerate(old)]
    events.append(
        {
            "event": "pre",
            "axis": "all",
            "rows": old,
            "target": targets,
            "armed_run": arm,
            "checks": asdict(checks),
            "settings": SETTINGS,
            "limits": asdict(STOP),
        }
    )
    start_all(old, targets, checks)
    previous = None

    def sample(stage, initial_goals=None):
        nonlocal previous
        begin = clock()
        rows = bus.sync_rows()
        end = clock()
        frame = {
            "event": stage,
            "t": end - origin,
            "read_ms": (end - begin) * 1000,
            "rows": rows,
        }
        if initial_goals is not None:
            frame["initial_goals"] = initial_goals
        events.append(frame)
        validate_all(frame, old, targets, previous, checks)
        previous = frame
        return rows

    def send(a, n, values):
        begin = clock()
        bus.sync_set(a, n, values)
        require(
            (clock() - begin) * 1000 < STOP.max_transaction_ms,
            ("sync write deadline", a),
        )

    period = STOP.sample_period_ms / 1000
    for _ in range(STOP.rest_samples):
        before = clock()
        sample("rest")
        time.sleep(max(0, period - (clock() - before)))
    if not arm:
        print("Read only. No writes.", checks.disabled())
        return
    try:
        for a, n, k, v in SETTINGS:
            send(a, n, [v] * 16)
            rows = bus.sync_rows()
            require(
                len(rows) == 16
                and all(r["torque"] == r["hw"] == 0 and r[k] == v for r in rows),
                ("setup readback", k),
            )
        previous = None
        rows = sample("preload")
        initial_goals = [r["q"] for r in rows]
        send(116, 4, initial_goals)
        sample("preload", initial_goals)
        enabled = clock()
        send(64, 1, [1] * 16)
        sample("enabled", initial_goals)
        send(116, 4, targets)
        begin = clock()
        while True:
            before = clock()
            require(before - enabled < STOP.max_enabled_seconds, "enable deadline")
            sample("hold")
            now = clock()
            require(now - enabled < STOP.max_enabled_seconds, "enable deadline")
            if now - begin >= STOP.hold_seconds:
                return
            time.sleep(max(0, period - (now - before)))
    finally:
        protected_shutdown(shutdown_all, bus, old, events)


def report_failure(events, exc):
    """Report after shutdown. Point to the failing check, not its require() helper."""
    cause = exc
    seen = set()
    while cause.__cause__ is not None and id(cause) not in seen:
        seen.add(id(cause))
        cause = cause.__cause__
    frames = traceback.extract_tb(cause.__traceback__)
    details = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    failure = {"event": "abort", "reason": repr(exc), "traceback": details}
    location = ""
    if frames:
        frame = frames[-1]
        if len(frames) > 1 and frame.name == "require" and frame.filename == __file__:
            frame = frames[-2]
        failure.update(file=frame.filename, line=frame.lineno, function=frame.name)
        location = f"{frame.filename}:{frame.lineno} ({frame.name})"
    events.append(failure)
    print(details, end="", file=sys.stderr)
    print("ABORT", location, repr(exc), file=sys.stderr, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port")
    p.add_argument(
        "--id",
        type=lambda x: "all" if x == "all" else int(x),
        choices=[*range(16), "all"],
        default=3,
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="read only")
    mode.add_argument("--arm", action="store_true", help="one supervised hold")
    mode.add_argument(
        "--replay", type=Path, help="evaluate zero_hold JSONL without a device"
    )
    args = p.parse_args()
    effective = Checks() if args.arm else CHECKS
    print(
        json.dumps(
            {
                "axis": args.id,
                "checks": asdict(effective),
                "disabled": effective.disabled(),
                "zero_mod_4096": ZERO if args.id == "all" else ZERO[args.id],
                "settings": SETTINGS,
                "limits": asdict(STOP),
            },
            indent=2,
        )
    )
    if args.replay:
        replay(args.replay, effective)
        return 0
    if args.arm and (CHECKS.disabled() or FULL.disabled()):
        p.error(
            "Restore all diagnostic switches to True before --arm: "
            + ", ".join(CHECKS.disabled())
        )
    if not (args.arm or args.check):
        print("Preview only, no device access")
        return 0
    if not args.port:
        p.error("--port required")
    if args.arm:
        phrase = f"HOLD-{args.id}"
        if (
            input(f"Exclusive bus, hand clear, power cutoff ready. Type {phrase}: ")
            != phrase
        ):
            return 1

    def interrupt(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, interrupt)
    bus = Bus(args.port, args.id)
    out = Path(__file__).resolve().parents[1] / "new_logs"
    out.mkdir(exist_ok=True)
    path = out / f"zero_hold_{args.id}_{time.time_ns()}.jsonl"
    events = []
    with path.open("x") as log:
        try:
            bus.open()
            run(bus, args.arm, events)
            events.append({"event": "complete", "armed": args.arm})
        except (Exception, KeyboardInterrupt) as exc:  # noqa: BLE001 - log abort before exit
            report_failure(events, exc)
            return 1
        finally:
            if bus.p.is_open:
                try:
                    bus.p.closePort()
                except Exception as exc:  # noqa: BLE001 - preserve any prior abort log
                    report_failure(events, exc)
            for event in events:
                print(json.dumps(event), file=log)
            print(path)
    return int(events[-1]["event"] == "abort")


if __name__ == "__main__":
    sys.exit(main())
