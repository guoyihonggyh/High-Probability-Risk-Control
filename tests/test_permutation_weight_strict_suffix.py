"""Check suffix weights against direct enumeration of injective assignments."""

from itertools import permutations
import unittest

import numpy as np
import permutation_weight as mod

compute = mod.compute_w_ptest_split_active_replacement


def oracle(matrix, depth):
    matrix = np.asarray(matrix, dtype=float)
    rows = matrix[-min(depth, len(matrix)) :]
    values = np.zeros(matrix.shape[1])
    for assignment in permutations(range(matrix.shape[1]), len(rows)):
        probability = 1.0
        for row, column in zip(rows, assignment):
            probability *= row[column]
        values[assignment[-1]] += probability
    return values


class StrictSuffixTests(unittest.TestCase):
    def test_known_all_earlier_rows_regression(self):
        matrix = np.arange(1.0, 10.0).reshape(3, 3)
        np.testing.assert_array_equal(compute(matrix, 2), [77.0, 80.0, 81.0])
        self.assertFalse(np.allclose(compute(matrix, 2), [112.0, 112.0, 108.0]))

    def test_d2_d3_match_independent_injective_enumeration(self):
        rng = np.random.default_rng(20261013)
        for shape in [(4, 5), (7, 6), (3, 3)]:
            for depth in [2, 3]:
                matrix = rng.uniform(0.01, 0.99, shape)
                with self.subTest(shape=shape, depth=depth):
                    np.testing.assert_allclose(
                        compute(matrix, depth),
                        oracle(matrix, depth),
                        rtol=2e-14,
                        atol=1e-14,
                    )

    def test_old_rows_cannot_affect_truncated_weights(self):
        tail = np.array(
            [[0.1, 0.4, 0.9, 0.2], [0.7, 0.2, 0.3, 0.8], [0.2, 0.8, 0.6, 0.1]]
        )
        earlier = np.array([[1e12, 1.0, 2.0, 3.0], [0.3, 1e11, 0.1, 0.2]])
        for depth in [1, 2, 3]:
            np.testing.assert_allclose(
                compute(np.vstack([earlier, tail]), depth),
                compute(tail, depth),
                rtol=0,
                atol=0,
            )

    def test_full_depth_still_matches_exact_assignment(self):
        matrix = np.array(
            [
                [0.1, 0.8, 0.3, 0.2],
                [0.9, 0.2, 0.4, 0.7],
                [0.3, 0.4, 0.7, 0.2],
                [0.4, 0.1, 0.3, 0.8],
            ]
        )
        np.testing.assert_allclose(
            compute(matrix, 4), oracle(matrix, 4), rtol=1e-14, atol=1e-15
        )
        np.testing.assert_allclose(
            mod.normalize_weights(compute(matrix, 4)),
            mod.exact_fixed_enumeration(matrix),
            rtol=1e-13,
            atol=1e-14,
        )

    def test_depth_exceeding_rows_uses_all_available_rows(self):
        matrix = np.array(
            [[0.2, 0.7, 0.3, 0.9], [0.6, 0.3, 0.8, 0.1], [0.1, 0.4, 0.2, 0.9]]
        )
        for available in [1, 2, 3]:
            np.testing.assert_allclose(
                compute(matrix[-available:], 9),
                oracle(matrix[-available:], available),
                rtol=1e-14,
                atol=1e-15,
            )

    def test_initial_single_row_keeps_target_distribution(self):
        matrix = np.array([[0.1, 0.4, 0.2, 0.3]])
        for depth in [1, 2, 3, 100]:
            np.testing.assert_array_equal(compute(matrix, depth), matrix[0])

    def test_repeated_rows_are_separate_assignment_factors(self):
        a = np.array([0.2, 0.6, 0.7, 0.1])
        b = np.array([0.8, 0.3, 0.4, 0.2])
        matrix = np.vstack([a, a, b])
        actual = compute(matrix, 3)
        np.testing.assert_allclose(actual, oracle(matrix, 3), rtol=1e-14, atol=1e-15)
        self.assertFalse(
            np.allclose(
                mod.normalize_weights(actual), mod.normalize_weights(compute(matrix, 2))
            )
        )

    def test_zero_probabilities_are_not_floored(self):
        matrix = np.array(
            [[9.0, 1.0, 3.0, 2.0], [0.0, 0.7, 0.1, 0.4], [0.2, 0.0, 0.8, 0.1]]
        )
        for depth in [2, 3]:
            actual = compute(matrix, depth)
            np.testing.assert_allclose(
                actual, oracle(matrix, depth), rtol=1e-14, atol=1e-15
            )
            self.assertEqual(actual[1], 0.0)

    def test_column_order_is_equivariant_and_inputs_unchanged(self):
        matrix = np.array(
            [[0.1, 0.9, 0.3, 0.4], [0.4, 0.5, 0.7, 0.3], [0.2, 0.1, 0.4, 0.8]]
        )
        saved = matrix.copy()
        order = [2, 0, 3, 1]
        for depth in [1, 2, 3]:
            np.testing.assert_allclose(
                compute(matrix[:, order], depth),
                compute(matrix, depth)[order],
                rtol=1e-14,
                atol=1e-15,
            )
        np.testing.assert_array_equal(matrix, saved)

    def test_invalid_depth_is_explicitly_rejected(self):
        matrix = np.ones((3, 4))
        for depth in [
            0,
            -1,
            1.5,
            2.0,
            True,
            np.bool_(False),
            float("nan"),
            float("inf"),
            "2",
            None,
        ]:
            with self.subTest(depth=depth), self.assertRaises(ValueError):
                compute(matrix, depth)
        np.testing.assert_array_equal(compute(matrix, np.int64(2)), oracle(matrix, 2))

    def test_invalid_matrices_are_rejected(self):
        for matrix in [
            [],
            [1, 2, 3],
            np.empty((0, 3)),
            np.empty((3, 0)),
            [[1.0, -1.0]],
            [[1.0, np.nan]],
            [[1.0, np.inf]],
        ]:
            with self.subTest(matrix=repr(matrix)), self.assertRaises(ValueError):
                compute(matrix, 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
