import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app import (  # noqa: E402
    analyse, connected_components, detect_landmarks, dice_coefficient,
    generate_scan, largest_component_mask, measure, otsu_threshold,
    threshold_mask,
)


class TestSegmentation(unittest.TestCase):
    def test_otsu_separates_bimodal_grid(self):
        grid = [[10.0] * 10 for _ in range(5)] + [[200.0] * 10 for _ in range(5)]
        t = otsu_threshold(grid)
        self.assertGreaterEqual(t, 10)
        self.assertLess(t, 200)

    def test_connected_components_and_cleanup(self):
        mask = [[True, True, False, True],
                [True, False, False, False],
                [False, False, True, True]]
        comps = connected_components(mask)
        self.assertEqual([len(c) for c in comps], [3, 2, 1])
        cleaned, sizes = largest_component_mask(mask)
        self.assertEqual(sizes, [3, 2, 1])
        self.assertEqual(sum(sum(r) for r in cleaned), 3)

    def test_dice_extremes(self):
        a = [[True, False], [False, True]]
        self.assertEqual(dice_coefficient(a, a), 1.0)
        self.assertEqual(dice_coefficient(a, [[False, True], [True, False]]), 0.0)
        self.assertEqual(dice_coefficient([[False]], [[False]]), 1.0)


class TestPipeline(unittest.TestCase):
    def setUp(self):
        self.scan = generate_scan(seed=42)
        self.result = analyse(self.scan)

    def test_dice_high_on_synthetic_scan(self):
        self.assertGreaterEqual(self.result.dice, 0.90)

    def test_all_sanity_checks_pass(self):
        self.assertTrue(self.result.all_checks_pass, self.result.checks)

    def test_artefacts_removed_by_cleanup(self):
        # 3 bright specks were planted; largest component must dominate
        sizes = self.result.component_sizes
        self.assertGreater(sizes[0], 10 * sizes[1])

    def test_measurements_in_mm_are_consistent(self):
        m = self.result.measurements
        self.assertAlmostEqual(m.area_mm2, m.area_px * 0.25)  # 0.5 mm/px
        self.assertGreater(m.length_mm, m.width_mm)
        self.assertGreater(m.aspect_ratio, 2.0)
        self.assertGreater(m.mean_inside, m.mean_outside + 60)

    def test_landmarks_and_axis(self):
        lm = self.result.landmarks
        # rotated ~18 degrees: axis should be in that neighbourhood
        self.assertAlmostEqual(abs(lm.principal_axis_deg), 18, delta=6)
        self.assertLessEqual(lm.topmost[0], lm.centroid[0])
        self.assertGreaterEqual(lm.bottommost[0], lm.centroid[0])
        self.assertLessEqual(lm.leftmost[1], lm.centroid[1])
        self.assertGreaterEqual(lm.rightmost[1], lm.centroid[1])

    def test_seeded_generation_is_reproducible(self):
        again = generate_scan(seed=42)
        self.assertEqual(self.scan.grid, again.grid)
        self.assertNotEqual(self.scan.grid, generate_scan(seed=7).grid)

    def test_empty_mask_raises(self):
        empty = [[False] * 4 for _ in range(4)]
        with self.assertRaises(ValueError):
            detect_landmarks(empty)
        with self.assertRaises(ValueError):
            measure(self.scan, empty, self.result.landmarks)

    def test_threshold_mask_shape(self):
        mask = threshold_mask(self.scan.grid, self.result.threshold)
        self.assertEqual(len(mask), 64)
        self.assertTrue(all(len(r) == 64 for r in mask))


if __name__ == "__main__":
    unittest.main()
