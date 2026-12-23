"""Synthetic lifecycle tests for model-bounded coverage; no device access."""

import unittest
import copy
import json
import sys
import tempfile
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import model_coverage_plan as p
import model_coverage_sysid as c
from model_limits import StrictGuard
import zero_hold as z
from test_zero_hold import Group
from test_model_limits import outside_group


class CoverageSysIDTest(unittest.TestCase):
    def test_legacy_hardware_arm_is_blocked_before_opening_port(self):
        with (patch.object(sys, "argv", ["model_coverage_sysid.py", "--arm", "--port", "/fake"]),
              patch.object(z, "Bus") as bus):
            with self.assertRaisesRegex(RuntimeError, "Legacy coverage motion overlaps"):
                c.main()
        bus.assert_not_called()

    def test_velocity_override_still_stops_above_threshold(self):
        row = Group().rows[0] | {"torque": 1, "v": -14}
        with patch.object(z, "STOP", replace(z.STOP, velocity_raw=20)):
            z.guard(row, 2048, True, row["goal"])
            with self.assertRaisesRegex(RuntimeError, "velocity"):
                z.guard(row | {"v": -21}, 2048, True, row["goal"])

    def test_lead_clip_is_relative_to_measured_position_and_model_bounds(self):
        self.assertEqual(c.LEAD_LIMIT_TICKS, 97)
        q = [2048] * 16
        bounds = [(1844, 3501)] * 16
        requested = [3000, 1500] + [2048] * 14
        result = c.limited_targets(requested, q, bounds)
        self.assertEqual(result[:2], [2145, 1951])
        q[0] = 1840
        self.assertEqual(c.limited_targets(requested, q, bounds)[0], 1937)
        q[0] = 1700
        with self.assertRaisesRegex(RuntimeError, "ID 0 no feasible"):
            c.limited_targets(requested, q, bounds)

    def test_plan_command_bounds_and_dwell(self):
        d = p.plan(Group().rows)
        offsets = c.build_offsets(d)
        self.assertEqual(len(offsets), 2880 * 10)
        for step, row in enumerate(offsets):
            for i, offset in enumerate(row):
                target = d["reference_ticks"][i] + offset
                low, high = d["bounds_ticks"][i]
                self.assertTrue(low <= target <= high)
                if step:
                    self.assertLessEqual(abs(offset-offsets[step-1][i]), 1)
        for epoch, target in enumerate(d["epoch_targets"]):
            last = offsets[(epoch+1)*1200-1]
            self.assertEqual([c+v for c, v in zip(d["reference_ticks"], last)], target)
            self.assertTrue(all(row == last for row in offsets[(epoch+1)*1200-20:(epoch+1)*1200]))

    def test_strict_guard_rejects_position_trajectory_and_target(self):
        rows = Group().scan()
        d = p.plan(rows)
        guard = StrictGuard(d["bounds_ticks"])
        targets = d["reference_ticks"].copy()
        guard.observe(rows, targets)
        for key in ("q", "traj", "target"):
            candidate = [r.copy() for r in rows]
            goal = targets.copy()
            if key == "target":
                goal[0] = d["bounds_ticks"][0][0] - 1
            else:
                candidate[0][key] = d["bounds_ticks"][0][0] - 1
            with self.assertRaisesRegex(RuntimeError, f"ID 0 {key} outside"):
                guard.observe(candidate, goal)

    def test_full_mock_run_and_limit_failure_both_disarm(self):
        bus, events = Group(), []
        with patch.object(z, "clock", lambda: bus.t), patch.object(z.time, "sleep", bus.sleep):
            c.run(bus, events)
        self.assertEqual(len([x for x in events if x["event"] == "hold"]), 28800)
        self.assertEqual(len([x for x in events if x["event"] == "recovery"]), 1601)
        self.assertTrue(events[-1]["restored"])
        self.assertTrue(all(not row["torque"] for row in bus.rows))
        self.assertEqual([values for address, values in bus.writes if address == 64],
                         [[1] * 16, [0] * 16])

        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from analyze_multi_sysid import analyze
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "coverage.jsonl"
            events.append({"event": "complete"})
            path.write_text("".join(json.dumps(event) + "\n" for event in events))
            report = analyze(path)
            self.assertEqual(report["samples"], 28800)
            self.assertEqual(report["recording_hz"], 10)
            self.assertEqual(report["guard_hz"], 80)
            self.assertGreater(report["requested_applied_differing_frames"], 0)
            self.assertEqual(len(report["observed_middle_span_fraction_of_model"]), 16)
            holds = [event for event in events if event["event"] == "hold"]
            failed = copy.deepcopy(holds[200])
            failed.pop("step")
            failed["rows"][3]["voltage"] = 46
            prefix = [event for event in events if event["event"] in ("pre", "design", "rest", "preload", "enabled", "recovery")]
            partial = prefix + holds[:200] + [failed] + [event for event in events
                      if event["event"] in ("off", "post")] + [{"event": "abort", "reason": "low voltage"}]
            path.write_text("".join(json.dumps(event) + "\n" for event in partial))
            report = analyze(path, allow_partial=True)
            self.assertEqual(report["status"], "partial")
            self.assertEqual(report["failed_frame"]["voltage_dV"][3], 46)
            self.assertEqual(report["failed_frame_model_violations"], [])
            self.assertIsNone(report["input_condition"])

        bus, events, writes = Group(), [], []
        def fail(addr, values):
            if addr == 116:
                writes.append(values)
                if len(writes) == 2:
                    bus.rows[0]["q"] = 1843
        bus.inject = fail
        with patch.object(z, "clock", lambda: bus.t), patch.object(z.time, "sleep", bus.sleep):
            with self.assertRaisesRegex(RuntimeError, "ID 0 q outside"):
                c.run(bus, events)
        self.assertTrue(events[-1]["restored"])
        self.assertTrue(all(not row["torque"] for row in bus.rows))

    def test_no_coverage_if_recovery_does_not_enter_model(self):
        bus, events = outside_group(), []
        with patch.object(z, "clock", lambda: bus.t), patch.object(z.time, "sleep", bus.sleep):
            with self.assertRaisesRegex(RuntimeError, "ID 0 q outside"):
                c.run(bus, events)
        self.assertEqual(len([x for x in events if x["event"] == "hold"]), 0)
        self.assertEqual(sum(item[0] == 116 for item in bus.writes), 1)
        self.assertTrue(events[-1]["restored"])
        self.assertTrue(all(not row["torque"] for row in bus.rows))


if __name__ == "__main__":
    unittest.main()
