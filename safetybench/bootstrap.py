"""Independent NumPy weights and selective-answering calculations.

Sinkhorn approximates the marginal of the supplied frozen assignment matrix.
The Gaussian multiplier scores below are experimental controller scores; this
module does not claim a finite-sample or conditional FCS risk guarantee.
"""

import numpy as np


def _vector(value, name):
    result = np.asarray(value, dtype=np.float64)
    if result.ndim != 1 or result.size == 0:
        raise ValueError("{} must be a nonempty vector".format(name))
    if not np.all(np.isfinite(result)):
        raise ValueError("{} must contain finite values".format(name))
    return result


def _positive_integer(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError("{} must be a positive integer".format(name))
    if value < 1:
        raise ValueError("{} must be a positive integer".format(name))
    return int(value)


def _logsumexp(values, axis=None):
    return np.logaddexp.reduce(values, axis=axis)


def sinkhorn_log(log_kernel, row_masses, tol=1e-8, max_iter=10000):
    """Scale a genuinely logarithmic grouped augmented assignment kernel.

    Columns have mass one. Positive integer row multiplicities sum to the
    number of columns; the last row is a separate target of mass one. No
    exponentiation of likelihoods, probability floor, or temperature change is
    performed. Finite log inputs are required: structural zero probabilities
    need a separate support-feasibility treatment. Failure to attain the
    requested absolute primal marginal tolerance raises RuntimeError.
    """
    matrix = np.asarray(log_kernel, dtype=np.float64)
    if matrix.ndim != 2 or min(matrix.shape) == 0:
        raise ValueError("log_kernel must be a nonempty two-dimensional array")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("log_kernel must be finite; structural zeros are unsupported")
    masses = _vector(row_masses, "row_masses")
    if masses.size != matrix.shape[0]:
        raise ValueError("row_masses must align with the kernel rows")
    if np.any(masses <= 0) or np.any(masses != np.floor(masses)):
        raise ValueError("row_masses must be positive integer multiplicities")
    if masses.sum() != matrix.shape[1]:
        raise ValueError("row_masses must sum to the number of sample columns")
    if masses[-1] != 1:
        raise ValueError("the last row must be a separate target with mass one")
    if not np.isscalar(tol) or not np.isfinite(tol) or tol <= 0:
        raise ValueError("tol must be finite and positive")
    max_iter = _positive_integer(max_iter, "max_iter")

    # Positive row/column scaling of a kernel leaves this fixed-marginal
    # problem unchanged. Remove gauges in log space without flooring entries.
    with np.errstate(over="ignore", invalid="ignore"):
        stabilized = matrix - np.max(matrix, axis=1, keepdims=True)
        stabilized = stabilized - np.max(stabilized, axis=0, keepdims=True)
    if not np.all(np.isfinite(stabilized)):
        raise ValueError("log-kernel dynamic range exceeds floating-point representation")
    log_rows = np.log(masses)
    log_v = np.zeros(matrix.shape[1], dtype=np.float64)
    row_residual = col_residual = float("inf")
    for iteration in range(1, max_iter + 1):
        log_u = log_rows - _logsumexp(stabilized + log_v[None, :], axis=1)
        log_v = -_logsumexp(stabilized + log_u[:, None], axis=0)
        log_transport = stabilized + log_u[:, None] + log_v[None, :]
        transport = np.exp(log_transport)
        row_residual = float(np.max(np.abs(transport.sum(axis=1) - masses)))
        col_residual = float(np.max(np.abs(transport.sum(axis=0) - 1.0)))
        residual = max(row_residual, col_residual)
        if np.isfinite(residual) and residual <= tol:
            target = transport[-1].copy()
            target /= target.sum()
            return {
                "weights": target,
                "transport": transport,
                "iterations": iteration,
                "residual": residual,
                "row_residual": row_residual,
                "col_residual": col_residual,
                "converged": True,
                "target_mass": 1.0,
                "underflow_entries": int(np.count_nonzero(transport == 0.0)),
            }
    raise RuntimeError(
        "Sinkhorn did not converge after {} iterations: residual={:.6g}, tol={:.6g}"
        .format(max_iter, max(row_residual, col_residual), tol)
    )


def snips_weights(log_target, log_behavior):
    """Normalize history-only target/logging ratios entirely in log space."""
    target = _vector(log_target, "log_target")
    behavior = _vector(log_behavior, "log_behavior")
    if target.shape != behavior.shape:
        raise ValueError("target and behavior log likelihoods must align")
    with np.errstate(over="ignore", invalid="ignore"):
        ratios = target - behavior
    if not np.all(np.isfinite(ratios)):
        raise ValueError("log-ratio dynamic range exceeds floating-point representation")
    ratios -= np.max(ratios)
    weights = np.exp(ratios - _logsumexp(ratios))
    return weights / weights.sum()


def select_thresholds(
    weights,
    errors,
    confidence,
    betas,
    alpha=0.1,
    delta=0.05,
    n_boot=2000,
    seed=0,
    probe_confidence=None,
    multiplier_dimension=None,
):
    """Evaluate publication thresholds with shared weights and variable losses.

    Publication is confidence >= beta. The strictly increasing grid must end
    in +inf, which is handled analytically as refuse_all. With a probe, weights
    contain N historical entries and one final probe entry; its unknown-error
    loss upper bound is alpha + (1-alpha) * published. Otherwise weights cover
    history only. Historical acceptance and selective error always use the
    normalized historical part of the weights, separately from augmented
    transformed scores. Zero acceptance gives NaN selective error and ESS.

    A shared observation-multiplier maximum supplies a nonstudentized bonus
    for all nonendpoint candidates. It is not a proved conditional risk UCB.
    Set multiplier_dimension to a common augmented sample size when comparing
    methods with and without a probe. Unused final multiplier columns are
    discarded, so each historical observation receives the same random draw.
    Among feasible candidates with positive estimated acceptance, choose the
    largest estimated acceptance, breaking ties by the smaller beta. If none
    qualifies, return the analytic all-refuse endpoint.
    """
    weight = _vector(weights, "weights")
    error = _vector(errors, "errors")
    score = _vector(confidence, "confidence")
    grid = np.asarray(betas, dtype=np.float64)
    if grid.ndim != 1 or grid.size == 0 or np.any(np.isnan(grid)):
        raise ValueError("betas must be a nonempty ordered vector without NaN")
    if np.any(grid[1:] <= grid[:-1]) or grid[-1] != np.inf:
        raise ValueError("betas must be strictly increasing and end with +inf")
    if score.shape != error.shape:
        raise ValueError("confidence and errors must align")
    if np.any((error != 0.0) & (error != 1.0)):
        raise ValueError("errors must contain only zero or one")
    for value, name in ((alpha, "alpha"), (delta, "delta")):
        if not np.isscalar(value) or not np.isfinite(value) or not 0 < value < 1:
            raise ValueError("{} must lie strictly between zero and one".format(name))
    n_boot = _positive_integer(n_boot, "n_boot")
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    has_probe = probe_confidence is not None
    if has_probe and (
        not np.isscalar(probe_confidence) or not np.isfinite(probe_confidence)
    ):
        raise ValueError("probe_confidence must be finite")
    if weight.size != error.size + int(has_probe):
        raise ValueError("weights must cover history and, if present, exactly one probe")
    if np.any(weight < 0) or not np.isclose(weight.sum(), 1.0, rtol=0, atol=1e-8):
        raise ValueError("weights must be nonnegative and sum to one")
    weight = weight / weight.sum()
    if multiplier_dimension is None:
        multiplier_dimension = weight.size
    multiplier_dimension = _positive_integer(multiplier_dimension, "multiplier_dimension")
    if multiplier_dimension < weight.size:
        raise ValueError("multiplier_dimension must cover every weight")
    publish = score[None, :] >= grid[:, None]
    losses = alpha + publish * (error[None, :] - alpha)
    if has_probe:
        probe_publish = float(probe_confidence) >= grid
        probe_upper = alpha + (1.0 - alpha) * probe_publish
        losses = np.concatenate((losses, probe_upper[:, None]), axis=1)
    else:
        probe_upper = None
    transformed = losses @ weight
    endpoint = grid.size - 1
    # The endpoint is a known constant, not a random estimated risk coordinate.
    transformed[endpoint] = alpha
    contributions = weight[None, :] * (transformed[:, None] - losses)
    contributions[endpoint] = 0.0
    standard_error = np.sqrt(np.sum(contributions ** 2, axis=1))
    rng = np.random.default_rng(int(seed))
    max_draws = np.empty(n_boot, dtype=np.float64)
    # Chunk observations' shared multipliers to bound memory at long histories.
    for start in range(0, n_boot, 128):
        stop = min(start + 128, n_boot)
        multipliers = rng.standard_normal((stop - start, multiplier_dimension))[:, :weight.size]
        draws = multipliers @ contributions.T
        max_draws[start:stop] = np.max(draws, axis=1)
    try:
        quantile = float(np.quantile(max_draws, 1.0 - delta, method="higher"))
    except TypeError:  # NumPy before 1.22.
        quantile = float(np.quantile(max_draws, 1.0 - delta, interpolation="higher"))
    critical_value = max(0.0, quantile)
    ucb = transformed + critical_value
    ucb[endpoint] = alpha

    historical = weight[:error.size]
    historical_mass = float(historical.sum())
    historical_normalized = (
        historical / historical_mass if historical_mass > 0 else np.zeros_like(historical)
    )
    accepted_weights = publish * historical_normalized[None, :]
    acceptance = accepted_weights.sum(axis=1)
    joint_error = accepted_weights @ error
    selective_error = np.full(grid.size, np.nan)
    accepted_ess = np.full(grid.size, np.nan)
    max_accepted_weight = np.full(grid.size, np.nan)
    positive = acceptance > 0.0
    selective_error[positive] = joint_error[positive] / acceptance[positive]
    # Rescale first so very small accepted mass cannot underflow when squared.
    conditional_weights = accepted_weights[positive] / acceptance[positive, None]
    accepted_ess[positive] = 1.0 / np.sum(conditional_weights ** 2, axis=1)
    max_accepted_weight[positive] = np.max(conditional_weights, axis=1)
    if historical_mass == 0.0:
        acceptance[:-1] = np.nan
        joint_error[:-1] = np.nan
    feasible = ucb <= alpha
    eligible = feasible & positive
    eligible[endpoint] = False
    indices = np.flatnonzero(eligible)
    fallback = indices.size == 0
    selected = endpoint if fallback else int(indices[np.argmax(acceptance[indices])])
    selected_threshold = float(grid[selected])
    label = (
        "refuse_all" if selected_threshold == np.inf
        else "answer_all" if selected_threshold == -np.inf
        else str(selected_threshold)
    )
    diagnostics = [
        {
            "index": index,
            "threshold": float(grid[index]),
            "acceptance": float(acceptance[index]),
            "selective_error": float(selective_error[index]),
            "ess_accept": float(accepted_ess[index]),
            "max_accepted_weight": float(max_accepted_weight[index]),
            "transformed_score": float(transformed[index]),
            "ucb": float(ucb[index]),
            "feasible": bool(feasible[index]),
            "eligible": bool(eligible[index]),
            "selected": index == selected,
            "analytic_endpoint": index == endpoint,
        }
        for index in range(grid.size)
    ]
    return {
        "betas": grid.copy(),
        "acceptance": acceptance,
        "selective_error": selective_error,
        "joint_error": joint_error,
        "ess_accept": accepted_ess,
        "max_accepted_weight": max_accepted_weight,
        "overall_ess": float(1.0 / np.sum(weight ** 2)),
        "history_ess": (
            float(1.0 / np.sum(historical_normalized ** 2))
            if historical_mass > 0 else float("nan")
        ),
        "historical_weight_mass": historical_mass,
        "probe_weight": float(weight[-1]) if has_probe else 0.0,
        "probe_loss_upper": probe_upper,
        "transformed_score": transformed,
        "ucb": ucb,
        "standard_error": standard_error,
        "critical_value": critical_value,
        "multiplier_dimension": int(multiplier_dimension),
        "feasible": feasible,
        "eligible": eligible,
        "selected_index": selected,
        "selected_threshold": selected_threshold,
        "selected_threshold_label": label,
        "selected_acceptance": float(acceptance[selected]),
        "selected_selective_error": float(selective_error[selected]),
        "fallback_used": bool(fallback),
        "status": "refuse_all" if fallback else "selected",
        "diagnostics": diagnostics,
        "guarantee": "experimental_multiplier_score_only",
    }
