"""Offline tests. No serial device is opened."""

import unittest
from unittest.mock import patch

import numpy as np
import staged_sysid as staged
import wide_pose_sysid as wide
from test_thumb_return import Clear
from test_zero_hold import Group


class TestWide(unittest.TestCase):
    def test_feedback_uses_applied_commands_and_retraces_them(self):
        from unittest.mock import Mock

        center = wide.ANCHOR.copy()
        center[13] = 4750
        preview = dict(center=center, policy_frames=40, records=[dict(goal=center)] * 120)
        plan, info = wide.build(wide.ANCHOR, wide.ANCHOR, feedback=preview)
        first = info["windows"][0]["begin"]
        mock = Mock()
        mock.next_goal.side_effect = lambda rows, prev, reset: (prev + np.eye(16, dtype=int)[0], {})
        mock.path_clear.return_value = True
        source = wide.feedback_source(info, mock)
        prev = center.copy()
        events, goals = [], []
        for i in range(first, first + 81):
            rows = [dict(q=v, goal=v, traj=v, cur=0, motor_q=4096-v) for v in prev]
            prev = source(i, rows, prev, plan[i], events)
            goals.append(prev.copy())
        self.assertEqual(mock.next_goal.call_count, 40)
        np.testing.assert_array_equal(goals[40:80], [*goals[:39][::-1], center])
        np.testing.assert_array_equal(prev, center)
        rows[1]["goal"] += 1
        with self.assertRaisesRegex(RuntimeError, "applied S14"):
            source(first, rows, prev, plan[first], [])

    def test_policy_replay_envelope_and_independent_trials(self):
        from plan_s14 import select

        rng = np.random.default_rng(130)
        replay = {"method": "s14", "hz": 20, "windows": []}
        for seed in range(3):
            x = rng.integers(-3, 4, size=(500, 1, 16))
            _, offsets, ref = select(x * wide.SCALE, np.ones(1, dtype=bool))
            np.testing.assert_array_equal(offsets[20:-20] + ref, x[30:470, 0])
            replay["windows"].append(dict(seed=seed, world=0, weights_sha="fixed",
                                          waveform_sha=str(seed), ref_ticks=ref.tolist(),
                                          offsets=offsets.tolist()))
        plan, info = wide.build(wide.ANCHOR, wide.ANCHOR, 150, replay=replay)
        self.assertEqual(info["waveform"], "s14_replay")
        self.assertLessEqual(abs(np.diff(plan, axis=0)).max(), 7)
        offsets = replay["windows"][-1]["offsets"]
        for value in (8 + offsets[39][1], 151, -151, 2**35):
            old = offsets[40][1]
            offsets[40][1] = value
            with self.assertRaises(RuntimeError):
                list(wide.s14_blocks(replay))
            offsets[40][1] = old
        replay["windows"][2]["offsets"] = replay["windows"][0]["offsets"]
        with self.assertRaisesRegex(RuntimeError, "duplicate"):
            list(wide.s14_blocks(replay))

    def test_signs_at_bus_boundary(self):
        bus = object.__new__(wide.ReversedThumbBus)
        raw = {"q": 1900, "goal": 1800, "traj": 1810, "v": 3, "gv": -5, "cur": 10}
        with patch.object(staged.z.Bus, "sync_rows", return_value=[raw] * 16):
            rows = bus.sync_rows()
        self.assertEqual(rows[:14], [raw] * 14)
        for row in rows[14:]:
            self.assertEqual([row[k] for k in raw], [2196, 2296, 2286, -3, 5, 10])
        with patch.object(staged.z.Bus, "sample", return_value=raw):
            self.assertEqual(bus.sample(15), rows[15])
        with patch.object(staged.z.Bus, "sync_set") as write:
            bus.sync_set(116, 4, [r["goal"] for r in rows])
            write.assert_called_once_with(116, 4, [1800] * 16)
            bus.sync_set(102, 2, [500] * 16)
            write.assert_called_with(102, 2, [500] * 16)

    def test_upright_extension_is_only_for_entry_and_return(self):
        start = wide.ANCHOR.copy()
        start[13] = 5163
        plan, info = wide.build(start, start)
        self.assertEqual(plan[-1, 13], 5163)
        self.assertLessEqual(max(plan[info["aligned_frame"] : info["thumb_return_frame"], 13]), 5060)
        idx = (
            int(np.argmax(plan[info["aligned_frame"] : info["thumb_return_frame"], 13]))
            + info["aligned_frame"]
        )
        rows = [{"q": int(v), "cur": 0} for v in plan[idx]]
        rows[13]["q"] = 5061
        with self.assertRaisesRegex(RuntimeError, "axial range"):
            wide.live_guard(info)(idx, rows, plan[idx - 1], plan[idx], [])

    def test_full_finger_return_and_safe_root_positions(self):
        start = np.array(
            [1840, 1908, 1989, 2506, 1822, 2140, 1842, 2387, 1844, 2153, 1766, 2536, 3076, 4997, 2105, 1935]
        )
        goal = start.copy()
        goal[[0, 4, 8]] = 1877
        for amplitude in (100, 150):
            plan, info = wide.build(start, goal, amplitude)
            np.testing.assert_array_equal(plan[-1], goal)
            self.assertLessEqual(abs(np.diff(plan, axis=0)).max(), 7)
            self.assertTrue(np.all(plan[info["id12_return_frame"] :, 13] == start[13]))
            for w in info["windows"]:
                wave = plan[w["begin"] : w["end"]] - w["center"]
                self.assertLessEqual(abs(wave).max(), amplitude)
                self.assertGreaterEqual(np.ptp(wave, axis=0).min(), 2 * amplitude - 10)
                self.assertEqual(np.linalg.matrix_rank(wave), 16)
                if amplitude == 150:
                    self.assertLessEqual((wave[:, 1] + w["center"][1]).max(), 2110)
        with self.assertRaises(RuntimeError):
            wide.build(start, goal, 151)

    def test_tracking_is_separate_from_applied_step_and_passive_drift(self):
        start = wide.ANCHOR.copy()
        start[0] = 2000
        plan, info = wide.build(start, start, 150)
        i = info["thumb_return_frame"]
        self.assertTrue(np.all(np.diff(plan[i:, 0]) <= 0))
        guard = wide.live_guard(info)
        prev = plan[i - 1]
        for lag in (51, 97, 100, 101):
            rows = [dict(q=int(q), traj=int(q), cur=0, motor_q=4096 - int(q)) for q in prev]
            rows[0]["q"] -= lag
            if lag <= 100:
                guard(i, rows, prev, plan[i], [])
            else:
                with self.assertRaisesRegex(RuntimeError, "tracking"):
                    guard(i, rows, prev, plan[i], [])
        with self.assertRaisesRegex(RuntimeError, "passive drift"):
            wide.check_drift(start, start + 51)

    def test_fast_sweep_only_changes_the_three_probe_windows(self):
        start = wide.ANCHOR.copy()
        start[13] = 5058
        base, before = wide.build(start, start, 150)
        plan, info = wide.build(start, start, 150, fast=True)
        self.assertTrue(info["fast"])
        self.assertFalse(before["fast"])
        outside = np.ones(len(plan), dtype=bool)
        self.assertLessEqual(abs(np.diff(plan, axis=0)).max(), 7)
        for window, old in zip(info["windows"], before["windows"], strict=True):
            span = slice(window["begin"], window["end"])
            outside[span] = False
            wave = plan[span] - window["center"]
            self.assertEqual(wave.shape, (480, 16))
            self.assertTrue(np.all(wave.max(0) == 150) and np.all(wave.min(0) == -150))
            self.assertFalse(wave[[0, -1]].any())
            self.assertEqual(np.linalg.matrix_rank(wave), 16)
            self.assertGreater(min(window["hz"]), max(old["hz"]))
            self.assertEqual(window["hz"][15], min(window["hz"]))
            self.assertGreater(min(window["probe_hz"]), max(old["probe_hz"]))
        np.testing.assert_array_equal(plan[outside], base[outside])
        with self.assertRaisesRegex(RuntimeError, "requires 150"):
            wide.build(start, start, 100, fast=True)

    def test_priority_scope(self):
        with (
            patch.object(wide.os, "sched_getscheduler", return_value=wide.os.SCHED_OTHER),
            patch.object(wide.os, "sched_getparam", return_value=wide.os.sched_param(0)),
            patch.object(wide.os, "sched_setscheduler") as set_policy,
        ):
            with self.assertRaisesRegex(RuntimeError, "end"):
                with wide.loop_priority(True):
                    set_policy.assert_called_with(0, wide.os.SCHED_RR, wide.os.sched_param(1))
                    raise RuntimeError("end")
            set_policy.assert_called_with(0, wide.os.SCHED_OTHER, wide.os.sched_param(0))

    def test_waves(self):
        for center, (block, _, _) in zip(wide.CENTERS, wide.excitation(), strict=True):
            self.assertTrue(np.max(abs(block - center)) <= 100)
            self.assertTrue(np.min(np.ptp(block, axis=0)) >= 190)
            self.assertTrue(np.max(abs(np.diff(block, axis=0))) <= 7)
            self.assertEqual(np.linalg.matrix_rank(block - center), 16)

    def trial(self, drift, failure=None):
        bus = self.bus = Group()
        old = bus.scan()
        start = np.array([r["q"] for r in old])
        self.events = []

        def inject(addr, values):
            if addr == 98 and values[0]:
                for key in ("q", "traj", "goal"):
                    bus.rows[15][key] += drift
                if failure == "setting":
                    bus.rows[3]["p"] += 1
            if addr == 64 and values[0] and failure == "rx":
                bus.rows[4]["hw"] = 1
            if addr == 64 and not values[0]:
                bus.rows[4]["hw"] = 0

        bus.inject = inject
        with patch.object(staged.z, "clock", lambda: bus.t), patch.object(staged.time, "sleep", bus.sleep):
            staged.collect(
                bus,
                old,
                start,
                [start],
                Clear(),
                wide.RecoveryGuard(old, start.tolist()),
                self.events,
                max_goal_step=7,
                check_passive_pose=lambda q: wide.check_drift(start, q),
                single_preflight=True,
                command_hz=20,
            )

    def test_single_read_and_slew(self):
        for d in (-50, 0, 50):
            self.trial(d)
            commands = [e for e in self.events if e["event"] == "command"]
            self.assertEqual(commands[0]["target"][15], 2048 + d - int(np.clip(d, -7, 7)))
            self.assertEqual(sum(e["event"] == "preload" for e in self.events), 1)
            self.assertEqual(sum(e["event"] == "rest" for e in self.events), 0)
            self.assertTrue(self.events[-1]["restored"])

    def test_abort(self):
        for drift, error in [(51, None), (0, "setting"), (0, "rx")]:
            with self.assertRaises(RuntimeError):
                self.trial(drift, error)
            self.assertEqual(self.bus.writes.count((64, [1] * 16)), int(error == "rx"))
            self.assertTrue(self.events[-1]["restored"])
            self.assertTrue(all(r["torque"] == 0 for r in self.bus.rows))
