"""Verify count compression against the uncompressed assignment matrix."""

import numpy as np

from diagnostics.transport import transport
from permutation_weight import sinkhorn_log_domain


def test_repeated_contexts_and_hypothetical_observation():
    # Two historical policies supplied two and one logged observations.
    # A third row is the target, and the extra observation repeats context 0.
    policies = np.array([[[0.9, 0.7, 0.2], [0.3, 0.1, 0.8]]])
    counts = np.array([2, 1])
    columns = np.array([[2, 1, 1]])
    targets = np.array([[0.6, 0.1], [0.3, 0.2], [0.1, 0.7]])
    weights, residual, _ = transport(policies, counts, columns, targets)
    assert residual.max() < 2e-11
    contexts = np.repeat(np.arange(3), columns[0])
    expanded_history = np.repeat(policies[0], counts, axis=0)
    for j, target in enumerate(targets.T):
        matrix = np.vstack([expanded_history, target])[:, contexts]
        dense = sinkhorn_log_domain(matrix, np.ones(4), tol=1e-12)
        np.testing.assert_allclose(weights[0, contexts, j], dense.p, atol=2e-11)
