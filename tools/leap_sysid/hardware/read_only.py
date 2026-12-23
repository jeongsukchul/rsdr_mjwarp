"""Torque-off acquisition. Only read and sync-read packets."""

import argparse, time, json
from pathlib import Path


def capture(port, frames, out):
    from dynamixel_sdk import PortHandler, PacketHandler

    p, h = PortHandler(port), PacketHandler(2.0)

    def ensure(ok, detail):
        if not ok:
            raise RuntimeError(detail)

    def read(i, a, n):
        raw, rc, e = h.readTxRx(p, i, a, n)
        ensure(not rc and not e and len(raw) == n, (i, rc, e))
        return bytes(raw)

    def state(data):
        def get(a, n, signed=False):
            return int.from_bytes(data[a - 64 : a - 64 + n], "little", signed=signed)

        row = dict(
            torque=get(64, 1),
            hw=get(70, 1),
            watch=get(98, 1),
            tick=get(120, 2),
            cur=get(126, 2, True),
            v=get(128, 4, True),
            q=get(132, 4, True),
            goal=get(116, 4, True),
            traj=get(140, 4, True),
            voltage=get(144, 2),
            temp=get(146, 1),
        )
        ensure(not (row["hw"] or row["torque"] or row["watch"]), row)
        return row

    with out.open("x", buffering=1) as fp:

        def emit(**d):
            print(json.dumps(d), file=fp)

        try:
            ensure(p.openPort() and p.setBaudRate(4000000), "port")
            for i in range(16):
                b = read(i, 0, 64)
                ensure(
                    int.from_bytes(b[:2], "little") == 1240
                    and b[10] == 0
                    and b[11] == 5
                    and b[20:24] == bytes(4),
                    ("configuration", i),
                )
                emit(event="device", id=i, fw=b[6], state=state(read(i, 64, 83)))
            order = list(reversed(range(16)))
            start = time.perf_counter()
            for j in range(frames):
                time.sleep(max(0, start + j * 0.05 - time.perf_counter()))
                tx = time.perf_counter() - start
                ensure(h.syncReadTx(p, 64, 83, order, 16, False) == 0, "sync tx")
                rows = [None] * 16
                for i in order:
                    data, rc, e = h.readRx(p, i, 83)
                    ensure(not rc and not e and len(data) == 83, (i, rc, e))
                    rows[i] = state(bytes(data))
                t = time.perf_counter() - start
                emit(event="sample", start=tx, t=t, rows=rows)
                ensure(t - j * 0.05 < 0.05, "missed 20 Hz deadline")
            emit(event="end", frames=frames)
        except BaseException as exc:
            emit(event="abort", reason=repr(exc))
            raise
        finally:
            p.closePort()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", required=True)
    parser.add_argument(
        "--frames", type=int, default=100, choices=range(1, 501), metavar="1..500"
    )
    parser.add_argument("--out", type=Path, required=True)
    capture(**vars(parser.parse_args()))
