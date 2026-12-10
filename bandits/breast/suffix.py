"""Target-row marginals for one to three frozen chronological likelihood factors."""

from numbers import Integral
from typing import Sequence

import numpy as np


def _integer(value, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer")
    return int(value)


def frozen_suffix_log_marginal(
    log_kernel: np.ndarray, retained_row_indices: Sequence[int]
) -> np.ndarray:
    """Return normalized log weights for the last retained row.

    ``log_kernel`` is K x M; retained rows are chronological, can repeat,
    and include the target last. All M columns participate. Dropped M-d
    rows are ones, so their common (M-d)! assignment count cancels.

    A log-domain prefix/suffix subset DP sums injective assignments of the
    first d-1 retained rows to columns other than the proposed target column.
    Time O(M * (d-1) * 2**(d-1)); memory O(M * 2**(d-1)).
    The result is combinatorially exact, up to float64 arithmetic, without
    interval certification. -inf denotes an exact zero input factor.
    """
    kernel = np.asarray(log_kernel, dtype=np.float64)
    if kernel.ndim != 2 or min(kernel.shape) < 1:
        raise ValueError("log_kernel must be a nonempty two-dimensional array")
    if np.isnan(kernel).any() or np.isposinf(kernel).any():
        raise ValueError("log_kernel may contain finite values or -inf, not NaN/+inf")
    rows = tuple(_integer(row, "row index") for row in retained_row_indices)
    if len(rows) not in (1, 2, 3) or len(rows) > kernel.shape[1]:
        raise ValueError("Retain 1, 2 or 3 factors, no more than the column count")
    if any(row < 0 or row >= kernel.shape[0] for row in rows):
        raise ValueError("A retained row index is outside log_kernel")
    factors = kernel[list(rows)].copy()
    maxima = np.max(factors, axis=1)
    if not np.isfinite(maxima).all():
        raise ValueError("Each retained factor must be positive on at least one column")
    # Remove row constants before additions, preserving meaningful differences.
    with np.errstate(over="raise", invalid="raise"):
        factors -= maxima[:, None]
    m = kernel.shape[1]
    history_factors = len(rows) - 1
    states = 1 << history_factors
    full = states - 1
    forward = np.full((m + 1, states), -np.inf)
    backward = np.full((m + 1, states), -np.inf)
    forward[0, 0] = backward[m, 0] = 0.0
    transitions = [
        (mask, row, mask ^ (1 << row))
        for mask in range(1, states)
        for row in range(history_factors)
        if mask & (1 << row)
    ]
    for column in range(m):
        forward[column + 1] = forward[column]
        for mask, row, previous in transitions:
            forward[column + 1, mask] = np.logaddexp(
                forward[column + 1, mask],
                forward[column, previous] + factors[row, column],
            )
    for column in range(m - 1, -1, -1):
        backward[column] = backward[column + 1]
        for mask, row, previous in transitions:
            backward[column, mask] = np.logaddexp(
                backward[column, mask],
                backward[column + 1, previous] + factors[row, column],
            )
    # Partition retained history rows between columns strictly before/after j.
    minor = np.full(m, -np.inf)
    for mask in range(states):
        minor = np.logaddexp(minor, forward[:-1, mask] + backward[1:, full ^ mask])
    log_mass = factors[-1] + minor
    normalizer = np.logaddexp.reduce(log_mass)
    if not np.isfinite(normalizer):
        raise ValueError("No positive injective suffix assignment exists")
    return log_mass - normalizer


def frozen_suffix_marginal(
    log_kernel: np.ndarray, retained_row_indices: Sequence[int]
) -> np.ndarray:
    """Return all M probabilities; tiny positive weights may underflow to zero.

    Use ``frozen_suffix_log_marginal`` to retain values below float64's
    representable probability range. There is no clipping or probability floor.
    """
    weights = np.exp(frozen_suffix_log_marginal(log_kernel, retained_row_indices))
    return weights / weights.sum()
