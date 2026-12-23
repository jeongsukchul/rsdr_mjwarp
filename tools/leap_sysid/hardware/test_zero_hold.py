"""Synthetic bus only. No serial dependencies."""

import unittest
from unittest.mock import patch

import zero_hold as z


class Fake:
    axis = 3

    def __init__(self, q=2048):
        self.r = {
            "q": q,
            "goal": q,
            "traj": q,
            "tick": 0,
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
        if self.fault and any(a == 116 for a, _ in self.writes) and self.r["torque"]:
            self.fault(self)
        return dict(self.r)

    def set(self, a, n, value):
        self.writes.append((a, value))
        if self.fail_off and a == 64 and not value:
            raise TimeoutError
        key = next(k for k, pair in z.FIELDS.items() if pair == (a, n))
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
    def test_no_write(self):
        b = Fake()
        trial(b, False)
        self.assertEqual(b.writes, [])
        for q in (2105, 2045, 2051):
            b = Fake(q)
            with self.assertRaisesRegex(RuntimeError, "outside start"):
                trial(b)
            self.assertEqual(b.writes, [])

    def test_hold(self):
        for axis, q, target in [(3, 2046, 2048), (13, 4095, 4096), (13, -1, 0)]:
            b = Fake(q)
            b.axis = axis
            trial(b)
            self.assertEqual([v for a, v in b.writes if a == 116], [target])
            self.assertEqual(b.r["torque"], 0)
            self.assertEqual(b.r["p"], 2100)
            self.assertEqual(b.r["gc"], 2352)
            self.assertEqual(b.r["watch"], 0)

    def test_trip(self):
        for key, value in {
            "cur": -70,
            "v": 9,
            "temp": 38,
            "voltage": 47,
            "q": 2055,
            "traj": 2055,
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
        b.fault = lambda bus: bus.sleep(0.02)
        with self.assertRaisesRegex(RuntimeError, "deadline"):
            trial(b)
        self.assertEqual(b.r["torque"], 0)

    def test_no_restore_without_off(self):
        b = Fake()
        b.fail_off = True
        with self.assertRaisesRegex(RuntimeError, "cut power"):
            trial(b)
        self.assertEqual(b.writes[-3:], [(64, 0)] * 3)
        self.assertEqual(b.r["gc"], 80)


if __name__ == "__main__":
    unittest.main()
