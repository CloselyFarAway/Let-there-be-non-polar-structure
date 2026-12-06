import unittest
from data_pipeline.bcs_geometry import reconstruct

class GeometryTests(unittest.TestCase):
    def test_hexagonal_metric_and_orbit_counts(self):
        q = reconstruct("190\n4.3666 4.3666 7.1373 90 90 113.03\n3\nSb 1 2d 0.666667 0.333333 0.25\nF 1 4f 0.333333 0.666667 0.068681\nF 2 2b 0 0 0.25")
        self.assertAlmostEqual(q["corrected_cell"][5], 120)
        self.assertEqual(q["counts"], {"Sb": 2, "F": 6})
        self.assertEqual(len(q["frac_coords"]), 8)

    def test_overlap_is_not_repaired_by_deletion(self):
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            reconstruct("1\n4 4 4 90 90 90\n2\nNa 1 1a 0 0 0\nCl 2 1a 0 0 0")

if __name__ == "__main__":
    unittest.main()
