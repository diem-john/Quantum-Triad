import unittest
import numpy as np
from src.quantum_inputs import prepare_angle_vector
from src.representation_fusion import fuse_weighted_features


class Phase1FoundationTests(unittest.TestCase):
    def test_padding_retains_all_features(self):
        np.testing.assert_array_equal(prepare_angle_vector([0.5, -1], 3), [0.5, -1, 0])

    def test_oversized_inputs_fail(self):
        with self.assertRaisesRegex(ValueError, "truncation"):
            prepare_angle_vector([1, 2, 3], 2)

    def test_nonfinite_and_wrong_shape_fail(self):
        for vector in ([float("nan")], [], [[1, 2]]):
            with self.assertRaises(ValueError):
                prepare_angle_vector(vector, 2)

    def test_svc_fusion_changes_with_weight(self):
        a, b = np.array([[0., 1.], [1., 2.], [2., 0.]]), np.array([[0.], [1.], [0.5]])
        low, _ = fuse_weighted_features(a, a, b, b, 0.1)
        high, _ = fuse_weighted_features(a, a, b, b, 0.5)
        self.assertFalse(np.allclose(low, high))
        self.assertAlmostEqual(float(np.var(low[:, 2])), 0.1)
        self.assertAlmostEqual(float(np.var(high[:, 2])), 0.5)

    def test_fusion_endpoints_and_train_only_scaling(self):
        a = np.array([[0.], [1.], [2.]])
        b = np.array([[3.], [4.], [5.]])
        train, test = fuse_weighted_features(a, [[100.]], b, [[100.]], 0.0)
        np.testing.assert_array_equal(train[:, 1], 0)
        self.assertGreater(test[0, 0], 100)
        train, test = fuse_weighted_features(a, [[100.]], b, [[100.]], 1.0)
        np.testing.assert_array_equal(train[:, 0], 0)
        self.assertGreater(test[0, 1], 100)

    def test_fusion_invalid_input(self):
        a = np.array([[0.], [1.]])
        with self.assertRaises(ValueError):
            fuse_weighted_features(a, a, a, a, 1.01)
        with self.assertRaises(ValueError):
            fuse_weighted_features(a, a, a[:1], a, 0.5)


    def test_preflight_profiles_require_the_correct_gpu(self):
        from scripts.preflight import profile_probes
        self.assertEqual(profile_probes("core"), ["core"])
        self.assertEqual(profile_probes("reference", True),
                         ["core", "reference", "torch_gpu"])
        self.assertEqual(profile_probes("cudaq", True),
                         ["core", "reference", "cudaq"])
        self.assertEqual(profile_probes("cudaq", False),
                         ["core", "reference", "cudaq"])
