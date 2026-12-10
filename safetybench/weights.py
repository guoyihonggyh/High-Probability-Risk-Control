"""Probe-matched experimental weighting baselines for the LLM controller."""

import numpy as np


def _finite_array(value, name):
    original = np.asarray(value)
    if original.dtype.kind not in "iuf":
        raise ValueError("{} must contain real numeric values".format(name))
    result = np.asarray(original, dtype=np.float64)
    if not np.all(np.isfinite(result)):
        raise ValueError("{} must contain finite values".format(name))
    return result


def _normalized_logs(log_weights):
    if not np.all(np.isfinite(log_weights)):
        raise ValueError("log-ratio dynamic range exceeds floating-point representation")
    # A subtraction can overflow toward -inf at the edge of float64. Such an
    # entry has negligible normalized mass, while a maximum stays exactly 0.
    with np.errstate(over="ignore", under="ignore"):
        weights = np.exp(log_weights - np.max(log_weights))
    return weights / weights.sum()


def matched_probe_weights(log_kernel, row_masses, log_behavior_history):
    """Return SNIPS, uniform and deterministic-mixture weights including a probe.

    ``log_kernel`` has grouped historical policy rows followed by a separate
    current-target row. Its columns contain N historical observations followed
    by one current-policy probe. Positive integer ``row_masses`` sum to N+1;
    the final row has mass one. ``log_behavior_history`` contains N recorded
    generation log likelihoods, in the same historical column order.

    Every returned vector has N+1 entries and includes the same final probe:
    ``snips_probe`` uses target/recorded-logging ratios on history and an exact
    raw ratio of one on the probe; ``unweighted_probe`` is uniform;
    ``mixture_probe`` uses target divided by the augmented deterministic
    mixture with coefficients row_masses/(N+1), then normalizes all entries.
    Common column likelihood factors cancel. Arbitrary row rescaling changes
    the mixture and is not an invariance of these probability-density ratios.

    These are experimental comparison rules in the adaptive LLM flow. In
    particular, mixture weighting and a matched probe do not establish an
    adaptive, conditional, finite-sample risk-control guarantee.
    """
    kernel = _finite_array(log_kernel, "log_kernel")
    if kernel.ndim != 2 or min(kernel.shape) < 2:
        raise ValueError("log_kernel must have historical and target rows, and history plus probe columns")
    if any(isinstance(x, (bool, np.bool_)) for x in np.asarray(row_masses, dtype=object).flat):
        raise ValueError("row_masses must contain positive integer multiplicities, not booleans")
    masses = _finite_array(row_masses, "row_masses")
    if masses.ndim != 1 or masses.size != kernel.shape[0]:
        raise ValueError("row_masses must be a vector aligned with kernel rows")
    if np.any(masses <= 0) or np.any(masses != np.floor(masses)):
        raise ValueError("row_masses must contain positive integer multiplicities")
    if masses[-1] != 1:
        raise ValueError("the separate target row must have mass one")
    if np.any(masses > kernel.shape[1]) or masses.sum() != kernel.shape[1]:
        raise ValueError("row_masses must sum to the number of columns, including the probe")
    behavior = _finite_array(log_behavior_history, "log_behavior_history")
    if behavior.ndim != 1 or behavior.size != kernel.shape[1]-1:
        raise ValueError("log_behavior_history must align with exactly the historical columns")

    with np.errstate(over="ignore", invalid="ignore"):
        historical_ratios = kernel[-1, :-1] - behavior
    snips = _normalized_logs(np.r_[historical_ratios, 0.0])

    # Remove a common column gauge before log-sum-exp. This preserves small
    # mixture coefficients even when every sequence log likelihood is huge
    # and negative. It never exponentiates the original sequence likelihoods.
    with np.errstate(over="ignore", invalid="ignore"):
        relative = kernel - np.max(kernel, axis=0, keepdims=True)
    if not np.all(np.isfinite(relative)):
        raise ValueError("log-kernel dynamic range exceeds floating-point representation")
    log_coefficients = np.log(masses/kernel.shape[1])
    log_mixture_relative = np.logaddexp.reduce(relative+log_coefficients[:, None], axis=0)
    mixture = _normalized_logs(relative[-1]-log_mixture_relative)
    return {
        "snips_probe": snips,
        "unweighted_probe": np.full(kernel.shape[1], 1.0/kernel.shape[1]),
        "mixture_probe": mixture,
    }
