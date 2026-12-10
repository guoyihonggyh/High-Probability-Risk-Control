import numpy as np

from bandits.stock.high_probability import select


def test_fixed_sequence_stops_at_first_failed_test_from_safe_end():
    # Candidates 0 and 2 assign mass only to zero losses. Candidate 1 fails.
    weights = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
    common = dict(
        weights=weights,
        losses=np.array([0.0, 1.0]),
        method="ltt",
        target=0.2,
        delta=0.1,
    )
    assert select(**common, correction="fixed-sequence")[0] == 2
    assert select(**common, correction="bonferroni")[0] == 0


def test_weighted_hoeffding_uses_candidate_count_and_effective_size():
    losses = np.zeros(100)
    weights = np.ones((2, 100))
    index, bound = select(
        weights, losses, method="ucb-hoeffding", target=0.2, delta=0.1
    )
    assert index == 0
    np.testing.assert_allclose(bound, np.sqrt(np.log(2 / 0.1) / (2 * 100)))
