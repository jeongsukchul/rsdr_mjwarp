"""Offline checks for the task-pose SysID return sequence."""

import math
import unittest
from unittest.mock import patch

import numpy as np

import staged_sysid
from task_pose_sysid import RecoveryGuard, collect, design, ordered_return_guard
from test_zero_hold import Group


class ThumbReturnTest(unittest.TestCase):
    def test_only_return_changes_and_full_thumb_ignores_partial_retreat(self):
        start = np.array([1900] * 12 + [3093, 5067, 1995, 1954])
        home = np.array([3093, 5067, 1996, 1954])
        center = np.array([2300] * 12 + [2274, 4372, 2185, 2158])
        for hz, fraction in [(10, 0), (20, .25), (40, 1)]:
            opts = dict(command_hz=hz, return_fraction=fraction, hold_seconds=10)
            args = start, center, math.tau / 4096
            old, _ = design(*args, **opts)
            cmd, info = design(*args, **opts, initial_thumb=home)
            begin = info["thumb_return_frame"] - 20 * hz
            gate = info["id12_return_frame"] - 20 * hz
            np.testing.assert_array_equal(cmd[:begin], old[:begin])
            np.testing.assert_array_equal(cmd[-1, :12], old[-1, :12])
            np.testing.assert_array_equal(cmd[-1, 12:], home)
            self.assertTrue(np.all(cmd[begin:gate, 12] == cmd[begin-1, 12]))
            self.assertTrue(np.all(cmd[gate-hz:, 13] == home[1]))
            self.assertTrue(np.any(cmd[gate:, 12] != cmd[begin-1, 12]))

    def test_feedback_blocks_base_on_stuck_axis_and_shuts_down(self):
        class Clear:
            def preparation_margin(self, start):
                return .005

            def require_clear(self, q, floor):
                return .010

        for stuck in (False, True):
            bus = Group()
            old = bus.scan()
            start = np.array([r["q"] for r in old])
            axial = start.copy()
            axial[13] += 30
            end = axial.copy()
            end[12] += 10
            check = ordered_return_guard(dict(thumb_return_frame=0, id12_return_frame=1,
                                               last_goal_ticks=end.tolist()))

            def follow(address, values):
                if address == 116:
                    bus.rows[13]["traj"] = values[13]
                    if not stuck:
                        bus.rows[13]["q"] = values[13]

            bus.inject = follow
            events = []
            with (patch.object(staged_sysid.z, "clock", lambda: bus.t),
                  patch.object(staged_sysid.time, "sleep", bus.sleep)):
                args = bus, old, start, [axial, end], Clear(), RecoveryGuard(old, end.tolist()), events
                if stuck:
                    with self.assertRaisesRegex(RuntimeError, "blocking ID 12"):
                        collect(*args, command_source=check)
                else:
                    collect(*args, command_source=check)
            requests = [values[12] for address, values in bus.writes if address == 116]
            self.assertEqual(requests, [2048] if stuck else [2048, 2058])
            self.assertTrue(events[-1]["restored"])
            self.assertTrue(all(not r["torque"] for r in bus.rows))
