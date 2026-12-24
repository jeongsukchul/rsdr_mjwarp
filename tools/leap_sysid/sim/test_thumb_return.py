"""Offline checks for the task-pose SysID return sequence."""

import math
import unittest
from unittest.mock import patch

import numpy as np

import staged_sysid
from task_pose_sysid import (
    RecoveryGuard, RescreenPose, collect, design, ordered_return_guard, screen_from_passive_pose,
)
from test_zero_hold import Group


class Clear:
    def preparation_margin(self, start):
        return .005

    def require_clear(self, q, floor):
        return .010


class PassivePoseTest(unittest.TestCase):
    def trial(self, shifts, preload=False):
        bus = self.bus = Group()
        self.starts, self.events = [], []

        def attempt(old, start, check, checks):
            self.starts.append(int(start[12]))
            self.events.append(dict(event="pre", passive_rescreens=list(checks)))
            step = shifts[len(self.starts)-1]

            def move():
                for key in ("q", "goal", "traj"):
                    bus.rows[12][key] += step

            if preload:
                def inject(address, values):
                    if address == 98 and values[0] != 0:
                        move()
                bus.inject = inject
            else:
                move()
            return collect(bus, old, start, [start], Clear(), RecoveryGuard(old, start.tolist()),
                           self.events, check_passive_pose=check)

        with (patch.object(staged_sysid.z, "clock", lambda: bus.t),
              patch.object(staged_sysid.time, "sleep", bus.sleep)):
            return screen_from_passive_pose(bus, attempt, self.events)

    def test_rescreen_updates_target_before_only_enable(self):
        for delta, preload in [(3, False), (50, False), (-50, True)]:
            with self.subTest(delta=delta):
                result = self.trial([delta, 0], preload)
                self.assertEqual(self.starts, [2048, 2048+delta])
                self.assertEqual(result[12]["goal"], 2048+delta)
                self.assertEqual(len(self.events[0]["passive_rescreens"]), 1)
                self.assertEqual(self.bus.writes.count((64, [1]*16)), 1)
                self.assertTrue(self.events[-1]["restored"])

    def test_drift_cap_is_cumulative_and_retries_are_bounded(self):
        for shifts in ([51], [-51], [30, 21], [3, 3, 3]):
            with self.subTest(shifts=shifts):
                with self.assertRaisesRegex(RuntimeError, "passive drift|passive pose"):
                    self.trial(shifts)
                self.assertFalse(self.bus.writes)

    def test_no_retry_after_enable(self):
        events = []

        def attempt(*args):
            events.append(dict(event="enabled"))
            raise RescreenPose()

        with self.assertRaises(RescreenPose):
            screen_from_passive_pose(Group(), attempt, events)
        self.assertEqual(len(events), 1)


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
