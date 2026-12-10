"""Estimate two candidate risks and choose a feasible policy on a small bag."""

import numpy as np
from bootstrap_utils import gaussian_multiplier_max_ucb_single
from permutation_weight import exact_fixed_subset_dp, sinkhorn_log_domain


def main():
    # Columns are the same logged context-action observations for every policy.
    # The last column is a hypothetical deployment point with worst-case loss.
    historical = np.array(
        [[0.8, 0.2, 0.7, 0.3], [0.7, 0.4, 0.6, 0.2], [0.5, 0.6, 0.4, 0.3]]
    )
    candidates = np.array([[0.9, 0.1, 0.8, 0.15], [0.1, 0.9, 0.15, 0.8]])
    losses = np.array([0.0, 1.0, 0.0, 1.0])
    weights = []
    for target in candidates:
        matrix = np.vstack([historical, target])
        result = sinkhorn_log_domain(matrix, row_masses=np.ones(len(matrix)))
        if not result.converged:
            raise RuntimeError("Sinkhorn marginal constraints did not converge")
        weights.append(result.p)
        exact = exact_fixed_subset_dp(matrix)
        print(f"Frozen-exact/Sinkhorn row TV: {np.abs(exact - result.p).sum() / 2:.3f}")
    bound = gaussian_multiplier_max_ucb_single(
        np.array(weights), losses, n_boot=2000, alpha=0.1, seed=5
    )
    # Candidate order represents the deployment preference in this example.
    target_risk = 0.6
    feasible = np.flatnonzero(bound.ucb <= target_risk)
    print("Estimated risks:", np.round(bound.risk_hat, 3))
    print("Simultaneous upper bounds:", np.round(bound.ucb, 3))
    print("Selected candidate:", feasible[0] if feasible.size else "none")


if __name__ == "__main__":
    main()
