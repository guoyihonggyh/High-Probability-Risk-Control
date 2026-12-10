import unittest

import numpy as np

from permutation_weight import (
    SinkhornResult,
    compare_weight_layers,
    compute_w_ptest_split_active_replacement,
    exact_adaptive_ordered_enumeration,
    exact_adaptive_subset_dp,
    exact_fixed_enumeration,
    exact_fixed_grouped_dp,
    exact_fixed_subset_dp,
    expand_grouped_rows,
    normalize_weights,
    risk_perturbation_inequality,
    risk_perturbation_terms,
    sinkhorn_log_domain,
    sinkhorn_log_domain_with_row_masses,
    total_variation,
)


class ProbabilityAssertions:
    def assert_probability_vector(self, values, atol=1e-12):
        values = np.asarray(values)
        self.assertTrue(np.all(np.isfinite(values)))
        self.assertTrue(np.all(values >= -atol))
        self.assertAlmostEqual(float(values.sum()), 1.0, delta=atol)


class ExactFixedTests(ProbabilityAssertions, unittest.TestCase):
    def test_enumeration_dp_and_legacy_full_depth_recursion_agree(self):
        rng = np.random.RandomState(30952)
        matrix = rng.lognormal(mean=-0.5, sigma=1.2, size=(5, 5))

        enumeration = exact_fixed_enumeration(matrix)
        subset_dp = exact_fixed_subset_dp(matrix)
        legacy = normalize_weights(
            compute_w_ptest_split_active_replacement(matrix, depth_max=5)
        )

        self.assert_probability_vector(enumeration)
        self.assert_probability_vector(subset_dp)
        self.assert_probability_vector(legacy)
        np.testing.assert_allclose(enumeration, subset_dp, rtol=1e-12, atol=1e-13)
        np.testing.assert_allclose(enumeration, legacy, rtol=1e-12, atol=1e-13)

    def test_identical_rows_have_uniform_exact_marginal(self):
        row = np.array([0.01, 0.2, 1.7, 8.0, 0.6])
        matrix = np.repeat(row[None, :], repeats=row.size, axis=0)
        expected = np.full(row.size, 1.0 / row.size)

        enumeration = exact_fixed_enumeration(matrix)
        subset_dp = exact_fixed_subset_dp(matrix)

        self.assert_probability_vector(enumeration)
        np.testing.assert_allclose(enumeration, expected, rtol=1e-12, atol=1e-13)
        np.testing.assert_allclose(subset_dp, expected, rtol=1e-12, atol=1e-13)

    def test_fixed_behavior_plus_target_reduces_to_snips(self):
        behavior = np.array([0.04, 0.18, 0.51, 0.22, 0.73, 0.31])
        target = np.array([0.60, 0.11, 0.32, 0.88, 0.15, 0.43])
        matrix = np.vstack(
            [np.repeat(behavior[None, :], behavior.size - 1, axis=0), target]
        )
        expected_snips = normalize_weights(target / behavior)

        exact = exact_fixed_subset_dp(matrix)

        self.assert_probability_vector(exact)
        np.testing.assert_allclose(exact, expected_snips, rtol=1e-12, atol=1e-13)

    def test_compact_exact_interface_matches_expansion(self):
        compact = np.array(
            [
                [0.3, 0.8, 0.2, 0.7],
                [0.6, 0.1, 0.9, 0.4],
                [0.5, 0.2, 0.4, 0.8],
            ]
        )
        masses = np.array([2, 1, 1])
        expanded = expand_grouped_rows(compact, masses)

        compact_result = exact_fixed_subset_dp(
            compact, row_masses=masses, target_row=-1
        )
        grouped_result = exact_fixed_grouped_dp(
            compact, row_masses=masses, target_row=-1
        )
        expanded_result = exact_fixed_subset_dp(expanded, target_row=-1)

        np.testing.assert_allclose(
            compact_result, expanded_result, rtol=1e-12, atol=1e-13
        )
        np.testing.assert_allclose(
            grouped_result, expanded_result, rtol=1e-12, atol=1e-13
        )

    def test_grouped_dp_matches_expansion_for_every_target_group(self):
        rng = np.random.RandomState(5026)
        compact = rng.lognormal(mean=-0.4, sigma=0.8, size=(3, 6))
        masses = np.array([3, 2, 1])

        for target in range(len(masses)):
            grouped = exact_fixed_grouped_dp(
                compact, row_masses=masses, target_row=target
            )
            expanded = exact_fixed_subset_dp(
                compact, row_masses=masses, target_row=target
            )

            self.assert_probability_vector(grouped)
            np.testing.assert_allclose(
                grouped, expanded, rtol=1e-12, atol=1e-13
            )

    def test_grouped_dp_handles_zero_entries_without_flooring(self):
        compact = np.array(
            [
                [0.0, 0.7, 0.3, 0.9],
                [0.8, 0.0, 0.6, 0.2],
                [0.4, 0.5, 0.0, 0.7],
            ]
        )
        masses = np.array([2, 1, 1])

        grouped = exact_fixed_grouped_dp(
            compact, row_masses=masses, target_row=-1
        )
        expanded = exact_fixed_subset_dp(
            compact, row_masses=masses, target_row=-1
        )

        self.assert_probability_vector(grouped)
        np.testing.assert_allclose(
            grouped, expanded, rtol=1e-12, atol=1e-13
        )

    def test_log_domain_exact_routines_avoid_product_underflow(self):
        rng = np.random.RandomState(19)
        matrix = rng.uniform(0.2, 1.0, size=(5, 5)) * 1e-200

        enumeration = exact_fixed_enumeration(matrix)
        subset_dp = exact_fixed_subset_dp(matrix)

        self.assert_probability_vector(enumeration)
        np.testing.assert_allclose(enumeration, subset_dp, rtol=1e-12, atol=1e-13)


class AdaptiveExactTests(ProbabilityAssertions, unittest.TestCase):
    def test_no_update_adaptive_matches_fixed(self):
        rng = np.random.RandomState(7)
        matrix = rng.uniform(0.03, 1.0, size=(5, 5))

        def ordered_callback(prefix, item):
            return matrix[len(prefix), item]

        def subset_callback(prefix_set, item):
            return matrix[len(prefix_set), item]

        fixed = exact_fixed_subset_dp(matrix)
        ordered = exact_adaptive_ordered_enumeration(
            matrix.shape[0], ordered_callback
        )
        subset = exact_adaptive_subset_dp(matrix.shape[0], subset_callback)

        self.assert_probability_vector(ordered)
        self.assert_probability_vector(subset)
        np.testing.assert_allclose(ordered, fixed, rtol=1e-12, atol=1e-13)
        np.testing.assert_allclose(subset, fixed, rtol=1e-12, atol=1e-13)

    def test_subset_dp_matches_enumeration_for_set_dependent_updates(self):
        rng = np.random.RandomState(71)
        base = rng.uniform(0.05, 0.95, size=(5, 5))

        def set_dependent_weight(prefix_set, item):
            history_factor = 1.0 + 0.07 * sum(index + 1 for index in prefix_set)
            interaction = 1.0 + 0.03 * (item + 1) * len(prefix_set)
            return base[len(prefix_set), item] * history_factor * interaction

        def ordered_callback(prefix, item):
            return set_dependent_weight(frozenset(prefix), item)

        ordered = exact_adaptive_ordered_enumeration(5, ordered_callback)
        subset = exact_adaptive_subset_dp(5, set_dependent_weight)

        np.testing.assert_allclose(ordered, subset, rtol=1e-12, atol=1e-13)


class SinkhornTests(ProbabilityAssertions, unittest.TestCase):
    def test_stopping_uses_returned_primal_residual(self):
        # This deterministic case straddles the tolerance by floating-point
        # roundoff at iteration 28 when residuals are computed indirectly in
        # the log domain.  The returned primal matrix is still just above the
        # threshold, so the solver must continue rather than stop and report
        # a contradictory nonconvergence diagnostic.
        rng = np.random.default_rng(0)
        num_rows = int(rng.integers(2, 20))
        num_columns = int(rng.integers(num_rows + 1, 100))
        masses = np.ones(num_rows)
        masses[0] += num_columns - num_rows
        matrix = np.exp(
            rng.uniform(-10.0, 0.0, size=(num_rows, num_columns))
        )
        tolerance = 9.833679115445193e-8

        result = sinkhorn_log_domain(
            matrix,
            masses,
            max_iter=1000,
            tol=tolerance,
        )

        self.assertTrue(result.converged)
        self.assertGreater(result.iterations, 28)
        self.assertLessEqual(result.max_residual, tolerance)
        self.assertLessEqual(
            np.max(np.abs(result.Q.sum(axis=1) - masses)),
            tolerance,
        )
        self.assertLessEqual(
            np.max(np.abs(result.Q.sum(axis=0) - 1.0)),
            tolerance,
        )

    def test_compact_and_expanded_sinkhorn_agree(self):
        rng = np.random.RandomState(11)
        compact = rng.uniform(0.05, 1.0, size=(3, 6))
        masses = np.array([3.0, 2.0, 1.0])
        expanded = expand_grouped_rows(compact, masses)

        compact_result = sinkhorn_log_domain(
            compact,
            row_masses=masses,
            target_row=2,
            max_iter=10000,
            tol=1e-12,
        )
        expanded_result = sinkhorn_log_domain(
            expanded,
            row_masses=np.ones(6),
            target_row=5,
            max_iter=10000,
            tol=1e-12,
        )

        self.assertTrue(compact_result.converged)
        self.assertTrue(expanded_result.converged)
        self.assertLessEqual(compact_result.max_residual, 1e-12)
        self.assertLessEqual(expanded_result.max_residual, 1e-12)
        self.assert_probability_vector(compact_result.p, atol=2e-12)
        self.assert_probability_vector(expanded_result.p, atol=2e-12)
        np.testing.assert_allclose(
            compact_result.p, expanded_result.p, rtol=1e-11, atol=2e-12
        )
        np.testing.assert_allclose(
            compact_result.Q[0],
            expanded_result.Q[:3].sum(axis=0),
            rtol=1e-11,
            atol=2e-12,
        )
        np.testing.assert_allclose(
            compact_result.Q[1],
            expanded_result.Q[3:5].sum(axis=0),
            rtol=1e-11,
            atol=2e-12,
        )

    def test_finite_iterations_approach_strict_solution(self):
        matrix = np.array(
            [
                [0.02, 0.70, 0.10, 0.90],
                [0.80, 0.03, 0.60, 0.15],
                [0.25, 0.95, 0.04, 0.50],
                [0.65, 0.20, 0.85, 0.01],
            ]
        )
        row_masses = np.ones(4)
        strict = sinkhorn_log_domain(
            matrix, row_masses, max_iter=20000, tol=1e-14
        )
        one_step = sinkhorn_log_domain(
            matrix, row_masses, max_iter=1, tol=0.0
        )
        finite_k = sinkhorn_log_domain(
            matrix, row_masses, max_iter=50, tol=0.0
        )

        one_step_error = total_variation(one_step.p, strict.p)
        finite_k_error = total_variation(finite_k.p, strict.p)
        self.assertTrue(strict.converged)
        self.assertLess(finite_k_error, one_step_error)
        self.assertLess(finite_k.max_residual, one_step.max_residual)
        self.assertLess(finite_k_error, 1e-10)

    def test_result_diagnostics_and_legacy_wrapper(self):
        matrix = np.array([[0.0, 0.4, 0.7], [0.2, 0.9, 0.1]])
        masses = np.array([2.0, 1.0])
        result = sinkhorn_log_domain(
            matrix,
            masses,
            target_row=-1,
            eps=1e-12,
            max_iter=20000,
            tol=1e-10,
        )
        legacy = sinkhorn_log_domain_with_row_masses(
            matrix,
            masses,
            target_row=-1,
            eps=1e-12,
            max_iter=20000,
            tol=1e-10,
        )
        legacy_full = sinkhorn_log_domain_with_row_masses(
            matrix,
            masses,
            target_row=-1,
            eps=1e-12,
            max_iter=20000,
            tol=1e-10,
            return_full=True,
        )
        diagnostic_wrapper = sinkhorn_log_domain_with_row_masses(
            matrix,
            masses,
            target_row=-1,
            eps=1e-12,
            max_iter=20000,
            tol=1e-10,
            return_result=True,
        )

        self.assertIsInstance(result, SinkhornResult)
        self.assertIsInstance(diagnostic_wrapper, SinkhornResult)
        self.assertEqual(result.n_clipped, 1)
        self.assertAlmostEqual(result.clipped_fraction, 1.0 / matrix.size)
        self.assertGreater(result.clipping_mass, 0.0)
        self.assertGreaterEqual(result.iterations, 1)
        self.assertEqual(len(legacy_full), 6)
        np.testing.assert_allclose(legacy, result.p, rtol=0.0, atol=0.0)
        np.testing.assert_allclose(legacy_full[0], result.p, rtol=0.0, atol=0.0)
        np.testing.assert_allclose(legacy_full[1], result.Q, rtol=0.0, atol=0.0)


class WeightComparisonTests(unittest.TestCase):
    def test_risk_perturbation_inequality_randomized(self):
        rng = np.random.RandomState(123)
        loss_bound = 3.5
        for _ in range(200):
            p = rng.dirichlet(np.full(12, 0.4))
            q = rng.dirichlet(np.full(12, 0.4))
            losses = rng.uniform(0.0, loss_bound, size=12)
            terms = risk_perturbation_terms(
                p, q, losses, loss_bound=loss_bound
            )
            self.assertTrue(terms.holds)
            self.assertTrue(
                risk_perturbation_inequality(
                    p, q, losses, loss_bound=loss_bound
                )
            )
            self.assertLessEqual(
                terms.absolute_difference, terms.bound + 1e-12
            )

    def test_compare_weight_layers_reports_requested_decomposition(self):
        layers = {
            "p_adaptive": np.array([0.1, 0.3, 0.6]),
            "p_fixed": np.array([0.2, 0.3, 0.5]),
            "p_sinkhorn": np.array([0.25, 0.25, 0.5]),
            "p_K": np.array([0.24, 0.27, 0.49]),
        }
        losses = np.array([0.0, 0.4, 1.0])
        pairs = [
            ("p_adaptive", "p_fixed"),
            ("p_fixed", "p_sinkhorn"),
            ("p_sinkhorn", "p_K"),
            ("p_adaptive", "p_K"),
        ]

        comparisons = compare_weight_layers(
            layers, losses=losses, loss_bound=1.0, pairs=pairs
        )

        self.assertEqual(set(comparisons), set(pairs))
        for comparison in comparisons.values():
            self.assertTrue(comparison.inequality_holds)
            self.assertLessEqual(
                comparison.risk_difference,
                comparison.risk_bound + 1e-12,
            )


if __name__ == "__main__":
    unittest.main()
