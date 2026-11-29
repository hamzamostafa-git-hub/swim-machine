import unittest

import numpy as np

from stroke_mirror.smoothing import _fill_short_gaps, _smooth_1d


class SmoothingTests(unittest.TestCase):
    def test_short_gap_filled_long_gap_kept(self):
        x = np.array([0, 1, np.nan, 3, 4, np.nan, np.nan, np.nan, np.nan, 9], dtype=float)
        y = _fill_short_gaps(x, 2)
        self.assertAlmostEqual(y[2], 2.0)
        self.assertTrue(np.isnan(y[5:9]).all())

    def test_smoothing_keeps_a_line_and_reduces_noise(self):
        line = np.linspace(0, 10, 50)
        self.assertTrue(np.allclose(_smooth_1d(line, 7, 2), line))
        rng = np.random.default_rng(0)
        noisy = np.sin(np.linspace(0, 6, 200)) + rng.normal(0, 0.1, 200)
        sm = _smooth_1d(noisy, 7, 2)
        self.assertLess(np.abs(np.diff(sm)).mean(), np.abs(np.diff(noisy)).mean())


if __name__ == "__main__":
    unittest.main()
