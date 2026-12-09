"""Small contract tests; no simulator, recordings or model training required."""
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from learning_compensation.data.features import build_window, causal_indices, FEATURE_NAMES
from learning_compensation.evaluation.evaluate import integrate_residual


class Contracts(unittest.TestCase):
    def test_future_input_cannot_fill_missing_history(self):
        with self.assertRaises(ValueError):
            causal_indices(np.array([1., 2.]), np.array([.99]), .1)
        np.testing.assert_array_equal(causal_indices(np.array([1., 2.]), np.array([1.99]), 1.), [0])

    def test_coordinate_convention_and_no_truth_features(self):
        t = np.array([0., .1, .2])
        r = Rotation.from_euler('z', 90, degrees=True)
        state = np.zeros((3, 30))
        state[:, 3:7] = r.as_quat()
        state[:, 7:10] = [0, 1, 0]
        state[:, 16:19] = [0, 0, -9.81]
        state[:, 19:28] = np.diag([0, 1, 1]).reshape(9)
        state[:, 28:] = [1, .001]
        config = dict(samples=3, rate_hz=10., max_imu_age_s=.11, max_state_age_s=.11)
        x, rotation = build_window(t, np.zeros((3, 6)), t, state, .2, config)
        np.testing.assert_allclose(x[-1, 6:9], [1, 0, 0], atol=1e-6)
        np.testing.assert_allclose(x[-1, 27:36].reshape(3, 3), np.diag([1, 0, 1]), atol=1e-6)
        np.testing.assert_allclose(rotation, r.as_matrix())
        # Alter future samples and absolute positions: past window is unchanged.
        future = np.concatenate([state, state[-1:]], axis=0)
        future[:, :3] = 123456
        y, _ = build_window(np.r_[t, .3], np.zeros((4, 6)), np.r_[t, .3], future, .2, config)
        np.testing.assert_array_equal(x, y)
        self.assertEqual(len(FEATURE_NAMES), 38)

    def test_position_correction_and_gap_rejection(self):
        result = integrate_residual(np.array([0., .1, .2]), np.tile([1., 0, 0], (3, 1)), .15)
        np.testing.assert_allclose(result[-1], [.2, 0, 0])
        with self.assertRaises(ValueError):
            integrate_residual(np.array([0., 2.]), np.zeros((2, 3)), .3)


if __name__ == '__main__':
    unittest.main()
