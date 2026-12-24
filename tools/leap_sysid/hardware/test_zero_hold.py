"""Synthetic bus only. No serial dependencies."""

import unittest
from unittest.mock import patch

import zero_hold as z


def status(axis, data):
    # Mock the SDK output after CRC validation.
    return [255, 255, 253, 0, axis, len(data) + 4, 0, 85, 0, *data, 0, 0], 0


class Fake:
    axis = 3

    def __init__(self, q=2048):
        self.r = {
            "q": q,
            "goal": q,
            "traj": q,
            "tick": 0,
            "pwm": 0,
            "gv": 0,
            "cur": 0,
            "v": 0,
            "temp": 21,
            "voltage": 51,
            "hw": 0,
            "torque": 0,
            "watch": 0,
            "p": 2100,
            "i": 0,
            "d": 1900,
            "gc": 2352,
            "acc": 0,
            "speed": 0,
        }
        self.writes = []
        self.fail_off = False
        self.fault = None
        self.t = 0

    def scan(self):
        return [dict(self.r) for _ in range(16)]

    def sample(self, i):
        self.r["tick"] += 1
        if self.fault and self.r["torque"]:
            self.fault(self)
        return dict(self.r)

    def set(self, a, n, value):
        self.writes.append((a, value))
        if self.fail_off and a == 64 and not value:
            raise TimeoutError
        key = next(k for k, pair in z.FIELDS.items() if pair == (a, n))
        if a == 116 and not self.r["torque"]:
            return
        self.r[key] = value

    def read(self, i, a, n):
        assert a == 64 and n == 1
        return bytes([self.r["torque"]])

    def sleep(self, t):
        self.t += t


def trial(b, arm=True):
    with patch.object(z, "clock", lambda: b.t), patch.object(z.time, "sleep", b.sleep):
        z.run(b, arm, [])


class Test(unittest.TestCase):
    def test_switches(self):
        cases = {
            "current": {"cur": 500},
            "velocity": {"v": 9},
            "temperature": {"temp": 38},
            "voltage_min": {"voltage": 46},
            "voltage_max": {"voltage": 56},
        }
        for name, changes in cases.items():
            with self.subTest(name=name):
                r = Fake().r | changes
                opts = z.Checks(**{name: False})
                self.assertEqual(opts.disabled(), [name])
                row = r | {"torque": 1}
                with self.assertRaises(RuntimeError):
                    z.guard(row, 2048, True, row["goal"])
                z.guard(row, 2048, True, row["goal"], opts)
        for name, values in [
            ("read_deadline", (25, 0.01)),
            ("sample_gap", (1, 0.04)),
        ]:
            with self.assertRaises(RuntimeError):
                z.timing(z.FULL, *values, 0)
            z.timing(z.Checks(**{name: False}), *values, 0)
        with self.assertRaises(TypeError):
            z.Checks(current="False")

    def test_read_deadline_and_sample_gap_are_independent(self):
        z.timing(z.FULL, 24.9, 0.025, 0.0)
        with self.assertRaisesRegex(RuntimeError, "read deadline"):
            z.timing(z.FULL, 25.0, 0.025, 0.0)
        with self.assertRaisesRegex(RuntimeError, "late frame"):
            z.timing(z.FULL, 10.0, 0.031, 0.0)

    def test_diagnostics_never_arm(self):
        b = Fake(2051)
        with patch.object(z, "CHECKS", z.Checks(current=False)):
            trial(b, False)
            with self.assertRaisesRegex(RuntimeError, "all checks"):
                trial(b, True)
        self.assertFalse(b.writes)

    def test_replay(self):
        from io import StringIO
        from unittest.mock import Mock

        b = Fake()
        pre = {"event": "pre", "rows": b.scan(), "axis": 3, "target": 2048}
        sample = b.r | {"torque": 1, "event": "hold", "t": 1, "read_ms": 1, "cur": 500}
        data = "".join(z.json.dumps(r) + "\n" for r in [pre, sample])
        log = Mock()
        log.open.side_effect = [StringIO(data), StringIO(data)]
        with self.assertRaisesRegex(RuntimeError, "current"):
            z.replay(log, z.FULL)
        z.replay(log, z.Checks(current=False))

    def test_no_write(self):
        b = Fake()
        trial(b, False)
        self.assertEqual(b.writes, [])
        for q in (2105, 2045, 2051):
            b = Fake(q)
            trial(b, False)
            self.assertEqual(b.writes, [])
            trial(b)
            self.assertEqual(
                [value for address, value in b.writes if address == 116], [2048]
            )
            self.assertEqual(b.r["torque"], 0)

    def test_hold(self):
        for axis, q, target in [(3, 2046, 2048), (13, 4095, 4096), (13, -1, 0)]:
            b = Fake(q)
            b.axis = axis
            trial(b)
            self.assertEqual([v for a, v in b.writes if a == 116], [target])
            goal_index = next(i for i, item in enumerate(b.writes) if item[0] == 116)
            enable_index = next(
                i for i, item in enumerate(b.writes) if item == (64, 1)
            )
            self.assertLess(enable_index, goal_index)
            self.assertEqual(b.r["torque"], 0)
            self.assertEqual(b.r["p"], 2100)
            self.assertEqual(b.r["gc"], 2352)
            self.assertEqual(b.r["watch"], 0)

    def test_trip(self):
        for key, value in {
            "cur": -500,
            "v": 9,
            "temp": 38,
            "voltage": 46,
            "hw": 1,
            "watch": -1,
            "goal": 2070,
        }.items():
            b = Fake()
            b.fault = lambda bus, k=key, v=value: bus.r.update({k: v})
            with self.assertRaises(RuntimeError):
                trial(b)
            self.assertEqual(b.r["torque"], 0)

    def test_interrupt(self):
        for err in (KeyboardInterrupt, TimeoutError):

            def fail(bus, err=err):
                raise err

            b = Fake()
            b.fault = fail
            with self.assertRaises(err):
                trial(b)
            self.assertEqual(b.r["torque"], 0)

    def test_timeout(self):
        b = Fake()
        b.fault = lambda bus: bus.sleep(0.03)
        with self.assertRaisesRegex(RuntimeError, "deadline"):
            trial(b)
        self.assertEqual(b.r["torque"], 0)

    def test_no_restore_without_off(self):
        b = Fake()
        b.fail_off = True
        with self.assertRaisesRegex(RuntimeError, "cut power"):
            trial(b)
        self.assertEqual(b.writes[-3:], [(64, 0)] * 3)
        self.assertEqual(b.r["gc"], z.GOAL_CURRENT_RAW)


class Group(Fake):
    axis = "all"

    def __init__(self):
        super().__init__()
        self.rows = [self.r | {"p": 2000 + i} for i in range(16)]
        self.rows[13].update(q=4095, goal=4095, traj=4095)
        self.rows[3].update(q=2046, goal=2046, traj=2046)
        self.inject = None

    def scan(self):
        return [r.copy() for r in self.rows]

    def sync_rows(self):
        self.t += 0.007
        for r in self.rows:
            r["tick"] += 1
        return self.scan()

    def set_one(self, axis, a, n, value):
        self.writes.append((a, axis, value))
        key = next(k for k, pair in z.FIELDS.items() if pair == (a, n))
        self.rows[axis][key] = value
        if self.inject:
            self.inject(a, [self.rows[i][key] for i in range(16)])

    def sync_set(self, a, n, values):
        self.writes.append((a, values))
        key = next(k for k, pair in z.FIELDS.items() if pair == (a, n))
        for r, v in zip(self.rows, values, strict=True):
            if a == 116 and not r["torque"]:
                continue
            r[key] = v
        if self.inject:
            self.inject(a, values)


class TestGroup(unittest.TestCase):
    def test_all_hold_and_replay(self):
        from io import StringIO

        b = Group()
        events = []
        with (
            patch.object(z, "clock", lambda: b.t),
            patch.object(z.time, "sleep", b.sleep),
        ):
            z.run(b, True, events)
        self.assertEqual(
            [item[1] for item in b.writes if item[0] == 64], [[1] * 16, [0] * 16]
        )
        goals = [item[1] for item in b.writes if item[0] == 116]
        self.assertEqual(goals, [[2048] * 13 + [4096, 2048, 2048]])
        self.assertLess(
            next(
                i
                for i, item in enumerate(b.writes)
                if item[0] == 64 and item[1] == [1] * 16
            ),
            next(i for i, item in enumerate(b.writes) if item[0] == 116),
        )
        self.assertEqual([r["p"] for r in b.rows], list(range(2000, 2016)))
        self.assertTrue(events[-1]["restored"])
        z.replay_all(
            StringIO("".join(z.json.dumps(r) + "\n" for r in events[1:])),
            events[0],
            z.FULL,
        )

    def test_read_only_and_out_of_range(self):
        b = Group()
        trial(b, False)
        for i in range(16):
            old = b.rows[i]["q"]
            b.rows[i]["q"] += 10
            trial(b, False)
            b.rows[i]["q"] = old
        self.assertEqual(b.writes, [])

    def test_rest_ignores_old_goal_and_profile(self):
        single = Fake()
        single.r.update(goal=2100, traj=2090)
        trial(single, False)
        self.assertEqual(single.writes, [])

        group = Group()
        group.rows[6].update(goal=2100, traj=2090)
        trial(group, False)
        self.assertEqual(group.writes, [])

    def test_preload_requires_existing_goal_at_position(self):
        bus = Group()
        bus.rows[6]["goal"] += 1
        with self.assertRaisesRegex(
            RuntimeError, "ID 6 preload: initial goal not at measured position"
        ):
            trial(bus)
        self.assertNotIn((64, [1] * 16), bus.writes)

    def test_direct_zero_is_sent_after_enable_for_far_axes(self):
        b = Group()
        positions = [
            1839,
            1954,
            1806,
            2105,
            1822,
            2140,
            1778,
            1962,
            1848,
            2179,
            1944,
            2053,
            1816,
            3900,
            1667,
            2162,
        ]
        for row, q in zip(b.rows, positions, strict=True):
            row.update(q=q, goal=q, traj=q)
        with (
            patch.object(z, "clock", lambda: b.t),
            patch.object(z.time, "sleep", b.sleep),
        ):
            z.run(b, True, [])
        goal_index = next(i for i, item in enumerate(b.writes) if item[0] == 116)
        enable_index = next(
            i
            for i, item in enumerate(b.writes)
            if item[0] == 64 and item[1] == [1] * 16
        )
        self.assertLess(enable_index, goal_index)
        self.assertEqual(
            [item[1] for item in b.writes if item[0] == 116],
            [[2048] * 13 + [4096, 2048, 2048]],
        )
        self.assertEqual(b.r["torque"], 0)

    def test_partial_enable(self):
        b = Group()

        def fail(a, v):
            if a == 64 and v[0]:
                b.rows[7]["torque"] = 0

        b.inject = fail
        with self.assertRaisesRegex(RuntimeError, "ID 7"):
            trial(b)
        self.assertEqual(sum(item[0] == 116 for item in b.writes), 0)
        self.assertTrue(all(not r["torque"] for r in b.rows))

    def test_enable_goal_change_requires_nearby_position(self):
        for shift, position_shift, succeeds in [(2, 2, True), (3, 3, False), (2, -1, False)]:
            with self.subTest(shift=shift, position_shift=position_shift):
                b = Group()

                def change_on_enable(a, values):
                    if a == 64 and values[0]:
                        b.rows[15]["goal"] += shift
                        b.rows[15]["q"] += position_shift

                b.inject = change_on_enable
                if succeeds:
                    trial(b)
                    self.assertTrue(any(item[0] == 116 for item in b.writes))
                else:
                    with self.assertRaisesRegex(RuntimeError, "enable goal"):
                        trial(b)
                    self.assertFalse(any(item[0] == 116 for item in b.writes))
                self.assertTrue(all(not r["torque"] for r in b.rows))

    def test_fault_after_goal(self):
        for fault in ["current", "lost", "interrupt", "goal"]:
            b = Group()

            def fail(a, v, kind=fault, bus=b):
                if a == 64 and v[0]:
                    if kind == "lost":
                        raise TimeoutError
                    if kind == "interrupt":
                        raise KeyboardInterrupt
                    if kind == "current":
                        bus.rows[8]["cur"] = 500
                if a == 116 and kind == "goal":
                    bus.rows[4]["goal"] += 1

            b.inject = fail
            with self.assertRaises((RuntimeError, TimeoutError, KeyboardInterrupt)):
                trial(b)
            self.assertTrue(all(not r["torque"] for r in b.rows))
            self.assertIn((64, [0] * 16), b.writes)

    def test_partial_off_no_restore(self):
        b = Group()

        def fail(a, v):
            if a == 64 and not v[0]:
                b.rows[15]["torque"] = 1

        b.inject = fail
        with self.assertRaisesRegex(RuntimeError, "OFF unverified"):
            trial(b)
        self.assertEqual(b.writes[-3:], [(64, [0] * 16)] * 3)
        self.assertTrue(all(r["gc"] == z.GOAL_CURRENT_RAW for r in b.rows))

    def test_packet_layout_and_missing_reply(self):
        from unittest.mock import Mock

        bus = z.Bus.__new__(z.Bus)
        bus.p = Mock()
        bus.h = Mock()
        bus.h.syncWriteTxOnly.return_value = 0
        positions = list(range(2048, 2064))
        positions[13] = -4096
        bus.sync_set(116, 4, positions)
        args = bus.h.syncWriteTxOnly.call_args.args
        self.assertEqual(args[-1], 80)
        payload = bytes(args[-2])
        for i in range(16):
            self.assertEqual(payload[5 * i], i)
            self.assertEqual(
                int.from_bytes(payload[5 * i + 1 : 5 * i + 5], "little", signed=True),
                positions[i],
            )
        bus.h.syncReadTx.return_value = 0
        bus.h.rxPacket.side_effect = [
            status(i, bytes(68) + positions[i].to_bytes(4, "little", signed=True) + bytes(11))
            for i in reversed(range(16))
        ]
        self.assertEqual([r["q"] for r in bus.sync_rows()], positions)
        pkt, _ = status(15, bytes(83))
        for kind, response, timeout in (
            ("empty_timeout", ([], -3001), 0),
            ("partial_timeout", (pkt[:42], -3002), 0),
            ("crc_mismatch", (pkt, -3002), 37.76),
            ("unexpected_id", status(14, bytes(83)), 37.76),
            ("invalid_status", status(15, bytes(82)), 37.76),
        ):
            bus.p.packet_timeout = timeout
            bus.h.rxPacket.side_effect = [response]
            with self.assertRaisesRegex(RuntimeError, kind):
                bus.sync_rows()
            self.assertTrue(bus._incomplete_group)

    def test_interrupted_read_requires_fresh_off_and_no_restore_if_stale(self):
        from unittest.mock import Mock

        bus = z.Bus.__new__(z.Bus)
        bus.p = Mock()
        bus.h = Mock()
        bus.h.syncReadTx.return_value = 0
        bus.h.rxPacket.return_value = status(15, bytes(83))
        bus._incomplete_group = True
        trace = []
        bus.sync_set = lambda a, n, v: trace.append((a, n, v))
        with patch.object(z.time, "sleep", side_effect=trace.append):
            with self.assertRaisesRegex(RuntimeError, "OFF unverified"):
                z.shutdown_all(bus, [], [])
        off = (64, 1, [0] * 16)
        self.assertEqual(trace, [off, z.OFF_RESYNC_S, off] * z.STOP.off_attempts)

    def test_off_resync_only_after_interrupted_group(self):
        from unittest.mock import Mock

        bus = z.Bus.__new__(z.Bus)
        bus.p = Mock()
        bus.h = Mock()
        bus.h.syncReadTx.return_value = 0
        bus.sync_set = Mock()
        with patch.object(z.time, "sleep") as delay:
            bus.resync_off([])
            delay.assert_not_called()
            bus._incomplete_group = True
            bus.h.rxPacket.side_effect = [status(i, [0]) for i in reversed(range(16))]
            bus.resync_off([])
            delay.assert_called_once_with(z.OFF_RESYNC_S)
            bus.sync_set.assert_called_once_with(64, 1, [0] * 16)
            self.assertFalse(bus._incomplete_group)
            bus._incomplete_group = True
            bus.h.rxPacket.side_effect = [status(i, [int(i == 8)]) for i in reversed(range(16))]
            with self.assertRaisesRegex(RuntimeError, "partial OFF"):
                bus.resync_off([])

    def test_signed_pwm_and_velocity_trajectory_decode(self):
        raw = bytearray(83)
        raw[124-64:126-64] = (-123).to_bytes(2, "little", signed=True)
        raw[136-64:140-64] = (-456).to_bytes(4, "little", signed=True)
        row = z.Bus.decode(raw)
        self.assertEqual(row["pwm"], -123)
        self.assertEqual(row["gv"], -456)


class TestFailureLocation(unittest.TestCase):
    def test_abort_location(self):
        import io
        from pathlib import Path

        bad = Fake()
        bad.fault = lambda bus: bus.r.update(cur=500)
        for b, expected in [(bad, "guard")]:
            events = []
            with patch.object(z.sys, "stderr", new_callable=io.StringIO) as err:
                try:
                    trial(b)
                except RuntimeError as exc:
                    z.report_failure(events, exc)
                else:
                    self.fail("expected a simulated stop")
            event = z.json.loads(z.json.dumps(events[-1]))
            self.assertEqual(event["function"], expected)
            self.assertEqual(Path(event["file"]).name, "zero_hold.py")
            self.assertIn(
                "require(",
                Path(event["file"]).read_text().splitlines()[event["line"] - 1],
            )
            self.assertIn(f"zero_hold.py:{event['line']}", err.getvalue())
            self.assertIn("Traceback", event["traceback"])
            if expected == "guard":
                self.assertIn("current", event["traceback"])


if __name__ == "__main__":
    unittest.main()
