import numpy as np

from diagnostics.exact import (
    RidgePolicyConfig,
    build_fixed_policy_matrix,
    fit_ridge_outcome_coefficients,
    make_positive_uci_bag,
    ridge_action_probabilities,
    transition_probability,
)


def test_ridge_policy_is_permutation_invariant():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(7, 4))
    actions = np.array([0, 1, 0, 1, 1, 0, 1])
    rewards = np.array([1, 0, 1, 1, 0, 0, 1], dtype=float)
    permutation = rng.permutation(len(X))
    first = fit_ridge_outcome_coefficients(
        X, actions, rewards, ridge=0.7, prior_reward=0.5
    )
    second = fit_ridge_outcome_coefficients(
        X[permutation],
        actions[permutation],
        rewards[permutation],
        ridge=0.7,
        prior_reward=0.5,
    )
    np.testing.assert_allclose(first, second, atol=1e-12)


def test_empty_history_probabilities_are_normalized():
    config = RidgePolicyConfig()
    probabilities = ridge_action_probabilities(
        np.zeros((3, 2)),
        np.empty((0, 2)),
        np.empty(0, dtype=int),
        np.empty(0),
        config=config,
        pos_bias=1.0,
        temperature=1.0,
        epsilon=0.1,
    )
    assert probabilities.shape == (3, 2)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
    assert np.all(probabilities > 0.0)


def test_fixed_matrix_matches_observed_prefix_probabilities():
    config = RidgePolicyConfig(behavior_epsilon=0.2)
    bag = make_positive_uci_bag(n=4, seed=5, config=config)
    J = build_fixed_policy_matrix(bag, target_bias=2.0, config=config)
    assert J.shape == (4, 4)
    assert np.all(J > 0.0)
    for item in range(bag.n):
        expected = transition_probability(
            bag,
            tuple(range(bag.n - 1)),
            item,
            target_bias=2.0,
            config=config,
        )
        np.testing.assert_allclose(J[-1, item], expected)
