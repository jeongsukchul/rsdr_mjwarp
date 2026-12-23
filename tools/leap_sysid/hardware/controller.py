from dynamixel_sdk import PortHandler, PacketHandler
import time, json
import signal
import zero_hold as z

p = None
h = PacketHandler(2.0)


def require(b, msg):
    if not b:
        raise RuntimeError(msg)


def read(i, a, n):
    d, r, e = h.readTxRx(p, i, a, n)
    require(r == e == 0 and len(d) == n, ("read", i, a, r, e))
    return bytes(d)


def status(i):
    b = read(i, 0, 64) + read(i, 64, 83)
    return {
        k: int.from_bytes(
            b[a : a + n],
            "little",
            signed=k in ("q", "goal", "offset", "v", "cur", "traj", "gv", "watch"),
        )
        for k, a, n in fields
    }


fields = [
    ("model", 0, 2),
    ("fw", 6, 1),
    ("drive", 10, 1),
    ("mode", 11, 1),
    ("offset", 20, 4),
    ("limit", 38, 2),
    ("torque", 64, 1),
    ("hw", 70, 1),
    ("d", 80, 2),
    ("i", 82, 2),
    ("p", 84, 2),
    ("watch", 98, 1),
    ("gc", 102, 2),
    ("acc", 108, 4),
    ("speed", 112, 4),
    ("goal", 116, 4),
    ("tick", 120, 2),
    ("cur", 126, 2),
    ("v", 128, 4),
    ("q", 132, 4),
    ("gv", 136, 4),
    ("traj", 140, 4),
    ("voltage", 144, 2),
    ("temp", 146, 1),
]

import math, sys

ID = 3
CENTER = 2046
SCHEDULE = [(a, f) for f in (0.4, 0.6, 0.8) for a in (10, 11, 12)] + [(10, 0.4)]
FREQ = 0.4
AMP = 10
HZ = 80
END = 3 / FREQ
settings = list(z.SETTINGS)


def wave(t):
    return round(AMP * math.sin(math.tau * FREQ * t)) if 0 < t < END else 0


def check(d, base, target, on):
    z.guard(d, base, on, target if on else None)
    require(all(d[k] == x for a, n, k, x in settings), "parameters")


def sample():
    b = read(ID, 64, 83)
    return {
        k: int.from_bytes(
            b[a - 64 : a - 64 + n],
            "little",
            signed=k in ("q", "goal", "v", "cur", "traj", "gv", "watch"),
        )
        for k, a, n in fields
        if a >= 64
    }


def wr(a, n, value):
    rc, e = h.writeTxRx(p, ID, a, n, list(value.to_bytes(n, "little")))
    require(rc == e == 0, ("write", a, rc, e))


def setparam(a, n, x):
    wr(a, n, x)
    require(read(ID, a, n) == x.to_bytes(n, "little"), ("verify", a))


def disarm():
    errors = []
    for attempt in range(3):
        try:
            if attempt:
                p.closePort()
                time.sleep(0.12)
                require(p.openPort() and p.setBaudRate(4000000), "reopen")
            setparam(64, 1, 0)
            return True, errors
        except Exception as exc:
            errors.append(repr(exc))
            print("OFF NOT CONFIRMED, CUT POWER", repr(exc), flush=True)
    return False, errors


clock = time.perf_counter


def run(log, block):
    require(0 <= block < len(SCHEDULE), "invalid block")
    global FREQ, AMP, END
    AMP, FREQ = SCHEDULE[block]
    END = 3 / FREQ
    t0 = clock()

    def emit(event, **d):
        log.write(
            json.dumps(dict(event=event, t=clock() - t0, **d), allow_nan=False) + "\n"
        )

    changed = False
    reason = "precheck"
    errors = []
    pre = None
    try:
        require(p.openPort() and p.setBaudRate(4000000), "port")
        if sys.platform.startswith("linux"):
            import fcntl, termios
            fcntl.flock(p.ser.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.ioctl(p.ser.fileno(), termios.TIOCEXCL)
        pre = [status(i) for i in range(16)]
        emit(
            "pre",
            unix=time.time(),
            rows=pre,
            block=block,
            axis=ID,
            hz=HZ,
            amp=AMP,
            freq=FREQ,
        )
        require(
            all(
                r["torque"] == r["hw"] == r["watch"] == r["drive"] == r["offset"] == 0
                and r["model"] == 1240
                and r["mode"] == 5
                for r in pre
            ),
            "bus",
        )
        old = pre[ID]
        require(old["limit"] >= z.GOAL_CURRENT_RAW, "current limit")
        base = old["q"]
        require(
            abs(base - CENTER) <= 7
            and old["goal"] == base == old["traj"],
            "initial",
        )
        last_rest = None
        for _ in range(120):
            read_begin = clock()
            d = sample()
            read_end = clock()
            z.timing(z.FULL, (read_end - read_begin) * 1000, read_end, last_rest)
            last_rest = read_end
            z.check_rest(d, CENTER)
            require(d["watch"] == 0, "watchdog not clear")
            time.sleep(0.006)
        changed = True
        for a, n, k, x in settings:
            setparam(a, n, x)
        d = sample()
        check(d, base, base, False)
        require(d["goal"] == d["q"], "initial goal not at measured position")
        previous_goal = d["goal"]
        enabled = clock()
        setparam(64, 1, 1)
        for _ in range(10):
            d = sample()
            z.check_enabled_goal(d, previous_goal)
            z.guard(d, base, True, None)
            require(all(d[k] == x for a, n, k, x in settings), "parameters")
            time.sleep(0.006)
        # In mode 5, a different Goal Position written with torque OFF may be
        # ignored. Keep the verified current-position goal while enabling, then
        # send the final center directly once torque is on.
        setparam(116, 4, CENTER)
        d = sample()
        check(d, base, CENTER, True)
        require(clock() - enabled < 1.0, "enable deadline")
        base = CENTER
        emit("begin", base=base, settings=settings)
        begin = clock()
        last_read = None
        target = base
        for j in range(round((END + 0.5) * HZ) + 1):
            deadline = begin + j / HZ
            time.sleep(max(0, deadline - clock()))
            t = clock()
            require(t - enabled < z.STOP.max_enabled_seconds, "enable deadline")
            planned = base + wave(j / HZ)
            require(
                abs(planned - base) <= AMP and abs(planned - target) <= 1, "command"
            )
            sent = planned != target
            if sent:
                wr(116, 4, planned)
            tx = clock()
            require((tx - t) * 1000 < z.STOP.max_transaction_ms, "write deadline")
            target = planned
            d = sample()
            rx = clock()
            emit(
                "sample",
                index=j,
                scheduled=j / HZ,
                sec=t - begin,
                tx=tx - begin,
                rx=rx - begin,
                sent=sent,
                cmd=planned,
                **d,
            )
            z.timing(z.FULL, (rx - tx) * 1000, rx, last_read)
            check(d, base, target, True)
            require(rx - enabled < z.STOP.max_enabled_seconds, "enable deadline")
            last_read = rx
        reason = "complete"
    except Exception as exc:
        reason = repr(exc)
    finally:
        signals = [signal.SIGINT, signal.SIGTERM]
        if hasattr(signal, "SIGHUP"):
            signals.append(signal.SIGHUP)
        handlers = {sig: signal.getsignal(sig) for sig in signals}
        for sig in signals:
            signal.signal(sig, signal.SIG_IGN)
        try:
            if changed:
                off, errors = disarm()
                print("OFF verified", off, reason, flush=True)
                emit("off", verified=off, errors=errors, reason=reason)
                require(off, "CUT POWER")
                time.sleep(0.3)
                r = status(ID)
                require(
                    r["torque"] == 0
                    and r["hw"] == 0
                    and r["watch"] in (0, z.STOP.watchdog_20ms),
                    "recovery inspection needed",
                )
                for a, n, k, x in reversed(settings):
                    require(read(ID, 64, 1) == bytes([0]), "off check")
                    setparam(a, n, old[k])
            if pre is not None:
                post = [status(i) for i in range(16)]
                emit("post", rows=post, reason=reason)
                require(
                    all(
                        r["torque"] == r["hw"] == 0
                        and all(
                            r[k] == pre[i][k]
                            for k in (
                                "p", "i", "d", "watch", "speed", "acc", "gc",
                                "drive", "offset", "mode",
                            )
                        )
                        for i, r in enumerate(post)
                    ),
                    "restore",
                )
                print(
                    "ALL OFF, RESTORED", reason, "q", post[ID]["q"], "temp",
                    post[ID]["temp"], flush=True,
                )
        finally:
            p.closePort()
            for sig, handler in handlers.items():
                signal.signal(sig, handler)

    return reason == "complete" and not errors


if __name__ == "__main__":
    def interrupt(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, interrupt)
    for amp, freq in SCHEDULE:
        AMP, FREQ = amp, freq
        END = 3 / freq
        x = [wave(i / HZ) for i in range(round((END + 0.5) * HZ) + 1)]
        require(
            min(x) == -amp
            and max(x) == amp
            and x[0] == x[-1] == 0
            and max(abs(u - v) for u, v in zip(x, x[1:])) <= 1,
            "wave",
        )
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description="ID3 SysID, preview by default")
    parser.add_argument("--port")
    parser.add_argument("--arm-id3", action="store_true")
    parser.add_argument("--block", type=int, choices=range(len(SCHEDULE)), default=0)
    args = parser.parse_args()
    amp, freq = SCHEDULE[args.block]
    print(f"ID3 center 2046, +/-{amp} ticks at {freq} Hz, three cycles")
    if not args.arm_id3:
        sys.exit(0)
    require(bool(args.port), "port")
    require(
        input(
            "Clear hand, power cut ready, inspected ID3, exclusive bus. Type ID3-ONCE: "
        )
        == "ID3-ONCE",
        "cancel",
    )
    p = PortHandler(args.port)
    log_dir = Path(__file__).resolve().parents[1] / "new_logs"
    log_dir.mkdir(exist_ok=True)
    name = log_dir / (time.strftime("axis3_%Y%m%d_%H%M%S_") + f"{args.block:02d}.jsonl")
    with open(name, "x", buffering=1) as log:
        if not run(log, args.block):
            sys.exit(1)
