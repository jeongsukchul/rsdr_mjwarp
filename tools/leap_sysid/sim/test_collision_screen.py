"""Offline regression checks for collision screening; never opens hardware."""

import unittest
import json
import tempfile
import math
import sys
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np

from inspect_collisions import inspect, make_pairs
from plan_collision_screen import closest, search
from collision_model import load_hand_model
import check_combined_stages
import staged_sysid
from test_zero_hold import Group
from model_limits import RecoveryGuard, StrictGuard


class CollisionScreenTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.model_hash = load_hand_model()
        cls.pairs = make_pairs(cls.model)

    def test_disabled_thumb_geometry_is_explicitly_screened(self):
        names = {entry[1] for pair in self.pairs for entry in pair[:2]}
        self.assertIn("th_bs_collision_1", names)
        self.assertTrue(any(category == "finger_palm" for _, _, category in self.pairs))

    def test_nominal_zero_is_clear_but_known_pose_overlaps(self):
        data = mj.MjData(self.model)
        mj.mj_forward(self.model, data)
        self.assertGreater(closest(self.model, data, self.pairs)[0], 0.005)
        data.qpos[:] = [0.541495, -0.521553, 0.345146, 0.239301,
                        1.573864, -0.268447, 0.081301, 1.438874,
                        1.322291, -0.523087, 1.024699, 0.243903,
                        1.471088, 1.224117, 0.530757, 0.81301]
        mj.mj_forward(self.model, data)
        self.assertLess(closest(self.model, data, self.pairs)[0], 0)

    def test_search_respects_joint_amplitude_limits(self):
        found = search(self.model, self.pairs, 0.05, 20261223, 128, 0.005)
        self.assertIsNotNone(found)
        amp = found[0]
        anchor = found[-1]
        self.assertTrue(np.all(anchor-amp >= self.model.jnt_range[:, 0]))
        self.assertTrue(np.all(anchor+amp <= self.model.jnt_range[:, 1]))

    def test_compiled_model_with_wrong_hash_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            model_path = Path(tmp) / "hand.mjb"
            model_path.write_bytes(b"not a model")
            model_path.with_suffix(".mjb.json").write_text(json.dumps(
                {"binary_sha256": "wrong", "mujoco_version": mj.__version__}))
            with self.assertRaisesRegex(ValueError, "hash or MuJoCo version mismatch"):
                load_hand_model(model_path)

    def test_log_replay_detects_known_overlap(self):
        zero = [2048] * 13 + [4096, 2048, 2048]
        q = [0.541495, -0.521553, 0.345146, 0.239301,
             1.573864, -0.268447, 0.081301, 1.438874,
             1.322291, -0.523087, 1.024699, 0.243903,
             1.471088, 1.224117, 0.530757, 0.81301]
        ticks = [z + round(a * 4096 / math.tau) for z, a in zip(zero, q, strict=True)]
        events = [{"event": "pre", "source_sha256": self.model_hash},
                  {"event": "design", "center": zero},
                  {"event": "hold", "t": 0, "rows": [{"q": x} for x in zero], "target": zero},
                  {"event": "hold", "t": 1, "rows": [{"q": x} for x in ticks], "target": ticks}]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "log.jsonl"
            path.write_text("".join(json.dumps(event) + "\n" for event in events))
            result = inspect(path)
        self.assertGreater(result["measured"]["poses_with_overlap"], 0)
        self.assertGreater(result["sent_targets"]["poses_with_overlap"], 0)

    def test_combined_stages_reject_model_hash_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = Path(tmp) / "plan.json"
            plan.write_text(json.dumps({"model_source_sha256": "wrong"}))
            with patch.object(sys, "argv", ["check_combined_stages", str(plan),
                                           "--out", str(Path(tmp) / "out.json")]):
                with self.assertRaisesRegex(ValueError, "plan and collision model hashes differ"):
                    check_combined_stages.main()

    def test_staged_collection_rechecks_measured_preparation_endpoint(self):
        class ClearanceStub:
            def require_clear(self, _, minimum=0.005):
                return 0.01

            def preparation_margin(self, _):
                return 0.005

        for match in (True, False):
            with self.subTest(match=match):
                bus = Group()
                old = bus.scan()
                start = np.asarray([row["q"] for row in old])
                recovery = RecoveryGuard(old, start.tolist())
                expected = start.copy()
                expected[12] += 0 if match else 13
                events = []
                commands = [start] * 201
                with (patch.object(staged_sysid.z, "clock", lambda: bus.t),
                      patch.object(staged_sysid.time, "sleep", bus.sleep)):
                    call = lambda: staged_sysid.collect(
                        bus, old, start, commands, ClearanceStub(), recovery, events,
                        (expected, StrictGuard(recovery.bounds)),
                    )
                    if match:
                        call()
                    else:
                        with self.assertRaisesRegex(RuntimeError, "endpoint differs"):
                            call()
                self.assertEqual(sum(e["event"] == "hold" for e in events), 1608 if match else 1600)
                self.assertTrue(events[-1]["restored"])
                self.assertTrue(all(not row["torque"] for row in bus.rows))


if __name__ == "__main__":
    unittest.main()
