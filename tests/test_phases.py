import unittest

import numpy as np

from stroke_mirror.phases import ArmSignals, _turning_points, detect


def fake_arm(fps=30, seconds=8, period=1.5, hold=0.0):
    t = np.arange(int(fps * seconds)) / fps
    # hand swings between +0.9 (forward) and -1.1 (behind the hip)
    phase = (t % period) / period
    fwd = 0.9 - 1.0 * (1 - np.cos(2 * np.pi * phase))
    n = len(t)
    return ArmSignals(
        side="right", t=t, forward=fwd, down=np.zeros(n), elbow_down=-np.ones(n) * 0.1,
        elbow_deg=np.full(n, 150.0), shoulder_deg=np.full(n, 10.0), torso_m=np.full(n, 0.5), hand_thigh_m=np.full(n, 0.1),
        visibility=np.ones(n),
    )


class PhaseTests(unittest.TestCase):
    def test_turning_points_alternate(self):
        x = np.sin(np.linspace(0, 6 * np.pi, 300))
        pts = _turning_points(x, 0.5)
        kinds = [k for _, k in pts]
        self.assertTrue(all(a != b for a, b in zip(kinds, kinds[1:])))
        self.assertGreaterEqual(len(pts), 5)

    def test_cycles_found(self):
        labels, cycles = detect(fake_arm())
        self.assertGreaterEqual(len(cycles), 3)
        for c in cycles:
            self.assertAlmostEqual(c.cycle_s, 1.5, delta=0.1)
            # trough at -1.1, hips at -1.0, torso 0.5 m -> 5 cm past hip
            self.assertAlmostEqual(c.finish_past_hip_cm, 5.0, delta=1.0)
            self.assertEqual(c.recovery_elbow_above_wrist_pct, 100.0)
        self.assertEqual(set(labels) - {""}, {"entry_glide", "pull", "finish", "recovery"})


    def test_no_phases_where_tracking_lost(self):
        arm = fake_arm()
        arm.visibility[60:150] = 0.0      # tracker lost the swimmer for 3 s
        labels, cycles = detect(arm)
        self.assertTrue(all(l == "" for l in labels[60:150]))
        for c in cycles:
            self.assertFalse(c.entry_t < 150 / 30 and c.end_t > 60 / 30)

    def test_nothing_tracked_means_no_phases(self):
        arm = fake_arm()
        arm.visibility[:] = 0.0
        labels, cycles = detect(arm)
        self.assertEqual(cycles, [])
        self.assertTrue(all(l == "" for l in labels))


if __name__ == "__main__":
    unittest.main()
