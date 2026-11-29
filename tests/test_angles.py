import math
import unittest

import numpy as np

from stroke_mirror.angles import angle_between, compute_angles, rotation_about_spine
from stroke_mirror.landmarks import IDX


class AngleTests(unittest.TestCase):
    def test_right_angle(self):
        self.assertAlmostEqual(angle_between([1, 0, 0], [0, 0, 0], [0, 1, 0]), 90.0)

    def test_straight(self):
        self.assertAlmostEqual(angle_between([-1, 0, 0], [0, 0, 0], [1, 0, 0]), 180.0)

    def test_zero_length_is_nan(self):
        self.assertTrue(math.isnan(angle_between([0, 0, 0], [0, 0, 0], [1, 0, 0])))

    def test_nan_input_is_nan(self):
        self.assertTrue(math.isnan(angle_between([float("nan"), 0, 0], [0, 0, 0], [1, 0, 0])))

    def test_rotation_square_to_camera(self):
        # upright body (spine along -y in image coords), shoulders level across x
        self.assertAlmostEqual(rotation_about_spine([-1, 0, 0], [1, 0, 0], [0, -1, 0]), 0.0)

    def test_rotation_45(self):
        r = rotation_about_spine([-1, 0, -1], [1, 0, 1], [0, -1, 0])
        self.assertAlmostEqual(abs(r), 45.0)

    def test_rotation_lying_horizontal(self):
        # body lying along x (pool view from the side): spine along x, shoulders across y
        self.assertAlmostEqual(abs(rotation_about_spine([0, -1, 0], [0, 1, 0], [1, 0, 0])), 0.0)
        self.assertAlmostEqual(abs(rotation_about_spine([0, 0, -1], [0, 0, 1], [1, 0, 0])), 90.0)

    def test_compute_angles_keys(self):
        world = np.zeros((33, 3))
        world[IDX["left_shoulder"]] = [-0.2, -0.5, 0]
        world[IDX["right_shoulder"]] = [0.2, -0.5, 0]
        world[IDX["left_elbow"]] = [-0.5, -0.5, 0]
        world[IDX["left_wrist"]] = [-0.5, -0.2, 0]
        world[IDX["left_hip"]] = [-0.1, 0, 0]
        world[IDX["right_hip"]] = [0.1, 0, 0]
        a = compute_angles(world)
        self.assertAlmostEqual(a["left_elbow"], 90.0)
        self.assertAlmostEqual(a["shoulder_rotation"], 0.0)


if __name__ == "__main__":
    unittest.main()
