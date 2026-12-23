"""Nominal joint-bound and guarded recovery tests; synthetic bus only."""

import unittest
import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import model_limits as m
import zero_hold as z
from test_zero_hold import Group


def outside_group():
    b = Group()
    for axis, q in ((0, 1838), (4, 1822), (12, 1796)):
        b.rows[axis].update(q=q, goal=q, traj=q)
    return b


class ModelRecoveryTest(unittest.TestCase):
    def test_bounds_and_thumb_wrap(self):
        b = outside_group()
        b.rows[13].update(q=4003, goal=4003, traj=4003)
        cfg, bounds = m.limits_for(b.rows)
        self.assertEqual(cfg["names"][0], "if_mcp")
        self.assertEqual(bounds[0][0], 1844)
        self.assertEqual(bounds[4][0], 1844)
        self.assertEqual(bounds[12][0], 1821)
        self.assertEqual(bounds[13], (3869, 5461))
        targets = [z.zero(i, row["q"]) for i, row in enumerate(b.rows)]
        g = m.RecoveryGuard(b.rows, targets)
        self.assertEqual(g.outside, [0, 4, 12])

    def test_outside_start_can_enter_but_not_move_further_or_reexit(self):
        b = outside_group()
        targets = [z.zero(i, row["q"]) for i, row in enumerate(b.rows)]
        guard = m.RecoveryGuard(b.rows, targets)
        rows = b.scan()
        rows[0]["q"] = 1835
        with self.assertRaisesRegex(RuntimeError, "ID 0.*q outside"):
            guard.observe(rows, "hold")
        rows = b.scan()
        for row, target in zip(rows, targets, strict=True):
            row["goal"] = target
        rows[0]["q"] = rows[0]["traj"] = guard.bounds[0][0]
        guard.observe(rows, "hold")
        rows[0]["q"] -= 1
        with self.assertRaisesRegex(RuntimeError, "ID 0.*q outside"):
            guard.observe(rows, "hold")

    def test_outside_target_rejected(self):
        b = outside_group()
        targets = [z.zero(i, row["q"]) for i, row in enumerate(b.rows)]
        targets[0] = 1838
        with self.assertRaisesRegex(RuntimeError, "target outside model range"):
            m.RecoveryGuard(b.rows, targets)

    def test_20_second_recovery_and_worsening_disarms(self):
        b, events = outside_group(), []
        with patch.object(z, "clock", lambda: b.t), patch.object(z.time, "sleep", b.sleep):
            z.run(b, True, events, 20.0, True)
        self.assertEqual(events[0]["limits"]["hold_seconds"], 20.0)
        self.assertEqual(events[0]["model_recovery"]["outside"], [0, 4, 12])
        self.assertTrue(events[-1]["restored"])
        self.assertTrue(all(not r["torque"] for r in b.rows))

        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from analyze_model_recovery import analyze
        with tempfile.TemporaryDirectory() as tmp:
            recovery = Path(tmp) / "recovery.jsonl"
            readback = Path(tmp) / "readback.jsonl"
            recovery.write_text("".join(json.dumps(x) + "\n" for x in events + [{"event": "complete"}]))
            readback.write_text(json.dumps({"event": "sample", "rows": b.scan()}) + "\n"
                                + json.dumps({"event": "end"}) + "\n")
            report = analyze(recovery, readback)
            self.assertEqual([x["id"] for x in report["live_outside"]], [0, 4, 12])

        b, events = outside_group(), []
        def fail(addr, values):
            if addr == 116:
                b.rows[0]["q"] = 1835
        b.inject = fail
        with patch.object(z, "clock", lambda: b.t), patch.object(z.time, "sleep", b.sleep):
            with self.assertRaisesRegex(RuntimeError, "ID 0.*q outside"):
                z.run(b, True, events, 20.0, True)
        self.assertTrue(events[-1]["restored"])
        self.assertTrue(all(not r["torque"] for r in b.rows))


if __name__ == "__main__":
    unittest.main()
