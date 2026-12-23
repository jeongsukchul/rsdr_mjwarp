"""Read-only nominal model range planning tests."""

import unittest

import numpy as np

import model_coverage_plan as p


class CoveragePlanTest(unittest.TestCase):
    def test_nominal_half_range_and_independent_targets(self):
        ticks = [1838, 1943, 1983, 2045, 1821, 2061, 1937, 2045,
                 1848, 2048, 1875, 2047, 1801, 4094, 1809, 2047]
        d = p.plan([{"q": q} for q in ticks])
        self.assertEqual(d["initial_outside"], [0, 4, 12])
        self.assertEqual(d["central_50_ticks"][0], (2258, 3087))
        self.assertEqual(d["central_50_ticks"][13], (4267, 5062))
        self.assertGreaterEqual(d["minimum_planned_dwell_seconds"], 2)
        self.assertEqual(d["duration_seconds"], 2880)
        for axis, (lower, upper) in enumerate(d["central_50_ticks"]):
            model_lower, model_upper = d["bounds_ticks"][axis]
            self.assertTrue(model_lower <= lower < upper <= model_upper)
            self.assertEqual({row[axis] for row in d["epoch_targets"]}, {lower, upper})
        targets = np.asarray(d["epoch_targets"])
        signed = np.where(targets == np.asarray(d["central_50_ticks"])[:, 1], 1, -1)
        self.assertEqual(np.linalg.matrix_rank(signed[:16]), 16)


if __name__ == "__main__":
    unittest.main()
