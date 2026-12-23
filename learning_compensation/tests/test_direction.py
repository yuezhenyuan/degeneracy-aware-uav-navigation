import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from learning_compensation.data.features import FEATURE_NAMES
from learning_compensation.runtime.direction import restrict_body_residual, PROJECTION_START, VALID_INDEX


def frame(matrix, valid=True):
    features = np.zeros(len(FEATURE_NAMES))
    features[PROJECTION_START:PROJECTION_START + 9] = matrix.reshape(9)
    features[VALID_INDEX] = valid
    return features


class Direction(unittest.TestCase):
    def test_rotated_corridor_and_body_world_equivalence(self):
        weak_world = np.array([1., 1., 0.]) / np.sqrt(2)
        p_world = np.eye(3) - np.outer(weak_world, weak_world)
        rotation = Rotation.from_euler('xyz', [12, -7, 90], degrees=True).as_matrix()
        p_body = rotation.T @ p_world @ rotation
        raw = np.array([.1, -.2, .3])
        restricted = rotation @ restrict_body_residual(raw, frame(p_body))
        expected = np.outer(weak_world, weak_world) @ (rotation @ raw)
        np.testing.assert_allclose(restricted, expected, atol=1e-12)
        np.testing.assert_allclose(p_world @ restricted, 0, atol=1e-12)
        # Flipping eigenvector sign does not change the projector or output.
        np.testing.assert_array_equal(np.outer(weak_world, weak_world), np.outer(-weak_world, -weak_world))

    def test_recovery_follows_existing_gain_ramp(self):
        output = [restrict_body_residual(np.array([2., 3., 4.]), frame(np.diag([g, 1, 1])))
                  for g in (0, .2, .4, .6, .8, 1)]
        np.testing.assert_allclose(np.array(output)[:, 0], [2, 1.6, 1.2, .8, .4, 0])
        np.testing.assert_allclose(np.array(output)[:, 1:], 0)

    def test_invalid_geometry_is_not_all_direction_compensation(self):
        np.testing.assert_array_equal(restrict_body_residual(np.ones(3), frame(np.zeros((3, 3)), False)), np.zeros(3))
        np.testing.assert_array_equal(restrict_body_residual(np.ones(3), frame(np.eye(3))), np.zeros(3))

    def test_batch_matches_individual_frames_and_sign_is_preserved(self):
        features = np.stack([frame(np.diag([0., 1., 1.])), frame(np.diag([1., 0., 1.]))])
        raw = np.array([[-2., 3., 4.], [2., -3., 4.]])
        result = restrict_body_residual(raw, features)
        np.testing.assert_allclose(result, [[-2, 0, 0], [0, -3, 0]])
        np.testing.assert_array_equal(result, np.stack([restrict_body_residual(r, f) for r, f in zip(raw, features)]))


if __name__ == '__main__':
    unittest.main()
