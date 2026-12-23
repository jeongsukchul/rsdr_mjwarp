"""Synthetic bus coverage for simultaneous SysID; no hardware access."""

import unittest
import json
import gc
import random
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import multi_sysid as m
import zero_hold as z
from test_zero_hold import Group


class MultiSysIDTest(unittest.TestCase):
    def test_plan_is_bounded_and_distinct(self):
        for amplitude in (2, 4):
            plan = m.excitation(amplitude)
            self.assertEqual(len(plan), 800)
            self.assertTrue(all(len(row) == 16 for row in plan))
            self.assertTrue(all(abs(x) <= amplitude for row in plan for x in row))
            self.assertTrue(all(abs(a-b) <= 1 for x, y in zip(plan, plan[1:])
                                for a, b in zip(x, y)))
            self.assertEqual(len({tuple(row[i] for row in plan) for i in range(16)}), 16)
        amplitudes = [8 if i in (0, 8) else 4 for i in range(16)]
        plan = m.excitation(4, amplitudes)
        self.assertTrue(all(abs(value) <= amplitudes[i]
                            for row in plan for i, value in enumerate(row)))
        with self.assertRaisesRegex(RuntimeError, "16 amplitudes"):
            m.excitation(4, [4] * 15)

    def test_long_plan_reaches_and_holds_each_target(self):
        plan = m.excitation(20, [20] * 16, 144 * 80, 6 * 80)
        self.assertEqual(len(plan), 144 * 80)
        for start in range(0, len(plan), 6 * 80):
            dwell = plan[start + 4 * 80:start + 6 * 80]
            self.assertTrue(all(row == dwell[0] for row in dwell))
        for axis in range(16):
            self.assertEqual(min(row[axis] for row in plan), -20)
            self.assertEqual(max(row[axis] for row in plan), 20)

    def test_50_tick_plan_reaches_and_holds_each_target(self):
        plan = m.excitation(50, [50] * 16, 288 * 80, 12 * 80)
        self.assertEqual(len(plan), 288 * 80)
        for start in range(0, len(plan), 12 * 80):
            dwell = plan[start + 10 * 80:start + 12 * 80]
            self.assertTrue(all(row == dwell[0] for row in dwell))
        for axis in range(16):
            self.assertEqual(min(row[axis] for row in plan), -50)
            self.assertEqual(max(row[axis] for row in plan), 50)

    def test_50_tick_run_completes_and_restores(self):
        bus, events = Group(), []
        with patch.object(z, "clock", lambda: bus.t), patch.object(z.time, "sleep", bus.sleep):
            m.run(bus, events, 50, [50] * 16, 288 * 80, 12 * 80)
        self.assertEqual(len([e for e in events if e["event"] == "hold"]), 288 * 80)
        self.assertEqual(events[0]["limits"]["max_enabled_seconds"], 288.25)
        self.assertTrue(events[-1]["restored"])
        self.assertTrue(all(not row["torque"] for row in bus.rows))

    def test_long_run_completes_and_restores(self):
        bus, events = Group(), []
        with patch.object(z, "clock", lambda: bus.t), patch.object(z.time, "sleep", bus.sleep):
            m.run(bus, events, 20, [20] * 16, 144 * 80, 6 * 80)
        self.assertEqual(len([e for e in events if e["event"] == "hold"]), 144 * 80)
        self.assertTrue(events[-1]["restored"])
        self.assertTrue(all(not row["torque"] for row in bus.rows))
        self.assertEqual(events[0]["limits"]["max_enabled_seconds"], 144.25)
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from analyze_multi_sysid import analyze
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "long.jsonl"
            events.append({"event": "complete"})
            path.write_text("".join(json.dumps(e) + "\n" for e in events))
            report = analyze(path)
            self.assertEqual(report["samples"], 144 * 80)
            self.assertEqual(report["last_second_per_epoch_samples"], 24 * 80)

    def trial(self, bus, events, amplitude=2):
        with patch.object(z, "clock", lambda: bus.t), patch.object(z.time, "sleep", bus.sleep):
            m.run(bus, events, amplitude)

    def test_run_restores_and_records_all_frames(self):
        bus, events = Group(), []
        self.trial(bus, events)
        self.assertEqual(len([e for e in events if e["event"] == "hold"]), 800)
        self.assertTrue(events[-1]["restored"])
        self.assertTrue(all(not r["torque"] for r in bus.rows))
        self.assertTrue(any(a == 116 for a, _ in bus.writes))

    def test_failed_goal_stops_and_disarms_all(self):
        bus, events = Group(), []
        gc_was_enabled = gc.isenabled()

        def fail(addr, values):
            if addr == 116:
                bus.rows[5]["goal"] += 1

        bus.inject = fail
        with self.assertRaisesRegex(RuntimeError, "ID 5 hold: goal readback"):
            self.trial(bus, events)
        self.assertTrue(all(not r["torque"] for r in bus.rows))
        self.assertTrue(events[-1]["restored"])
        self.assertEqual(gc.isenabled(), gc_was_enabled)

    def test_analysis_rejects_incomplete_and_reports_rank(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from analyze_multi_sysid import analyze

        bus, events = Group(), []
        self.trial(bus, events, 4)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.jsonl"
            path.write_text("".join(json.dumps(e) + "\n" for e in events))
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                analyze(path)
            events.append({"event": "complete"})
            path.write_text("".join(json.dumps(e) + "\n" for e in events))
            result = analyze(path)
            self.assertEqual(result["input_rank"], 16)
            self.assertIsNone(result["model"])
            self.assertEqual(result["heldout_persistence_rmse_ticks"], [0.0] * 16)
            frames = [e for e in events if e["event"] == "hold"]
            failed = dict(frames[200])
            failed.pop("step")
            partial = ([e for e in events if e["event"] in ("pre", "rest", "preload", "design", "enabled")]
                       + frames[:200] + [failed]
                       + [e for e in events if e["event"] in ("off", "post")]
                       + [{"event": "abort", "reason": "test"}])
            path.write_text("".join(json.dumps(e) + "\n" for e in partial))
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                analyze(path)
            report = analyze(path, allow_partial=True)
            self.assertEqual((report["status"], report["samples"], report["excluded_failed_frames"]),
                             ("partial", 200, 1))
            self.assertTrue(report["off_verified"] and report["settings_restored"])
            self.assertEqual(len(report["failed_frame"]["voltage_dV"]), 16)
            rng = random.Random(42)
            center = next(e["center"] for e in events if e["event"] == "design")
            for event in events:
                if event["event"] == "hold":
                    for i, row in enumerate(event["rows"]):
                        row["q"] = center[i] + rng.randint(-3, 3)
            path.write_text("".join(json.dumps(e) + "\n" for e in events))
            result = analyze(path)
            self.assertEqual(result["regression_rank"], 33)
            self.assertEqual(len(result["regularized_diagnostic"]["heldout_rmse_ticks"]), 16)
            self.assertEqual(len(result["multi_step_diagnostic"]["40"]["persistence"]["axis_rmse_ticks"]), 16)


if __name__ == "__main__":
    unittest.main()
