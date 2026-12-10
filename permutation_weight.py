"""Exact and Sinkhorn permutation weights.

The matrix convention throughout this module is ``(policy rows, sample
columns)``.  A compact matrix may represent repeated policy rows through
``row_masses``; :func:`expand_grouped_rows` turns that representation into the
square assignment matrix used by the exact routines.

The exact routines deliberately do *not* floor zero probabilities.  Sinkhorn
uses a tiny, explicit floor for numerical feasibility and reports every entry
that was changed, so this source of approximation is observable.
"""

from copy import deepcopy
from dataclasses import dataclass
from itertools import combinations, permutations
from typing import Callable, Dict, FrozenSet, Mapping, Optional, Sequence, Tuple

import numpy as np


ArrayLike = Sequence[float]
AdaptiveOrderedCallback = Callable[[Tuple[int, ...], int], float]
AdaptiveSubsetCallback = Callable[[FrozenSet[int], int], float]


def logsumexp(a: np.ndarray, axis=None, keepdims: bool = False) -> np.ndarray:
    """Stable log-sum-exp, including the all-``-inf`` case."""
    values = np.asarray(a, dtype=np.float64)
    if values.size == 0:
        raise ValueError("logsumexp is undefined for an empty array.")
    return np.logaddexp.reduce(values, axis=axis, keepdims=keepdims)


def _validate_nonnegative_matrix(A: np.ndarray, name: str = "A") -> np.ndarray:
    matrix = np.asarray(A, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError(f"{name} must be a 2D array.")
    if matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise ValueError(f"{name} must have at least one row and one column.")
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"{name} must contain only finite values.")
    if np.any(matrix < 0.0):
        raise ValueError(f"{name} must be nonnegative.")
    return matrix


def _normalize_index(index: int, size: int, name: str = "index") -> int:
    normalized = int(index)
    if normalized < 0:
        normalized += size
    if normalized < 0 or normalized >= size:
        raise IndexError(f"{name}={index} is out of bounds for size {size}.")
    return normalized


def _integer_row_masses(row_masses: np.ndarray, n_rows: int) -> np.ndarray:
    masses = np.asarray(row_masses, dtype=np.float64)
    if masses.shape != (n_rows,):
        raise ValueError(f"row_masses must have shape ({n_rows},).")
    if not np.all(np.isfinite(masses)):
        raise ValueError("row_masses must contain only finite values.")
    rounded = np.rint(masses)
    if np.any(masses < 0.0) or not np.allclose(masses, rounded, rtol=0.0, atol=1e-12):
        raise ValueError("row_masses must be nonnegative integer counts.")
    return rounded.astype(np.int64)


def expand_grouped_rows(
    A: np.ndarray,
    row_masses: np.ndarray,
    require_square: bool = True,
) -> np.ndarray:
    """Repeat each compact policy row according to its integer row mass.

    Parameters
    ----------
    A:
        Compact ``(number of policy groups, number of samples)`` matrix.
    row_masses:
        Nonnegative integer multiplicities for the rows of ``A``.
    require_square:
        If true (the default), require the expanded assignment matrix to be
        square.  Exact permutation marginals require this condition.
    """
    matrix = _validate_nonnegative_matrix(A)
    counts = _integer_row_masses(row_masses, matrix.shape[0])
    expanded = np.repeat(matrix, counts, axis=0)
    if expanded.shape[0] == 0:
        raise ValueError("At least one row mass must be positive.")
    if require_square and expanded.shape[0] != expanded.shape[1]:
        raise ValueError(
            "Expanded matrix must be square: "
            f"sum(row_masses)={expanded.shape[0]}, columns={expanded.shape[1]}."
        )
    return expanded


def _prepare_exact_matrix(
    A: np.ndarray,
    row_masses: Optional[np.ndarray],
    target_row: int,
) -> Tuple[np.ndarray, int]:
    matrix = _validate_nonnegative_matrix(A)
    if row_masses is None:
        if matrix.shape[0] != matrix.shape[1]:
            raise ValueError("Exact permutation weights require a square matrix.")
        return matrix, _normalize_index(target_row, matrix.shape[0], "target_row")

    compact_target = _normalize_index(target_row, matrix.shape[0], "target_row")
    counts = _integer_row_masses(row_masses, matrix.shape[0])
    if counts[compact_target] < 1:
        raise ValueError("The target row must have positive row mass.")
    expanded_target = int(np.sum(counts[:compact_target]))
    return expand_grouped_rows(matrix, counts), expanded_target


def _log_matrix(A: np.ndarray, floor: float) -> np.ndarray:
    if not np.isfinite(floor) or floor < 0.0:
        raise ValueError("floor must be a finite nonnegative number.")
    values = np.maximum(A, floor) if floor > 0.0 else A
    with np.errstate(divide="ignore"):
        return np.log(values)


def _normalized_log_marginal(log_numerators: np.ndarray) -> np.ndarray:
    log_total = float(logsumexp(log_numerators))
    if not np.isfinite(log_total):
        raise ValueError("The assignment matrix has zero total permutation weight.")
    probabilities = np.exp(log_numerators - log_total)
    probabilities /= probabilities.sum()
    return probabilities


def exact_fixed_enumeration(
    A: np.ndarray,
    row_masses: Optional[np.ndarray] = None,
    target_row: int = -1,
    floor: float = 0.0,
) -> np.ndarray:
    """Compute a fixed-policy exact marginal by enumerating all permutations.

    Computation is entirely in the log domain.  If ``row_masses`` is supplied,
    ``target_row`` refers to the compact row; otherwise it refers to the square
    matrix row.  Repeated rows are exchangeable, so selecting one expanded copy
    gives the normalized per-copy target marginal.
    """
    matrix, target = _prepare_exact_matrix(A, row_masses, target_row)
    n = matrix.shape[0]
    log_matrix = _log_matrix(matrix, floor)
    log_numerators = np.full(n, -np.inf, dtype=np.float64)
    rows = np.arange(n)

    for assignment in permutations(range(n)):
        assigned_columns = np.fromiter(assignment, dtype=np.int64, count=n)
        log_weight = float(np.sum(log_matrix[rows, assigned_columns]))
        target_column = assignment[target]
        log_numerators[target_column] = np.logaddexp(
            log_numerators[target_column], log_weight
        )

    return _normalized_log_marginal(log_numerators)


def exact_fixed_subset_dp(
    A: np.ndarray,
    row_masses: Optional[np.ndarray] = None,
    target_row: int = -1,
    floor: float = 0.0,
) -> np.ndarray:
    """Compute a fixed-policy exact marginal with log-domain subset DP.

    This evaluates the ``n`` target-row minors in one ``O(n 2**n)`` forward
    dynamic program.  It is independent of the factorial-time enumeration and
    therefore serves as an exact cross-check for small assignment matrices.
    """
    matrix, target = _prepare_exact_matrix(A, row_masses, target_row)
    n = matrix.shape[0]
    log_matrix = _log_matrix(matrix, floor)
    other_rows = [row for row in range(n) if row != target]
    full_mask = (1 << n) - 1

    log_forward = np.full(1 << n, -np.inf, dtype=np.float64)
    log_forward[0] = 0.0
    for depth, row in enumerate(other_rows):
        for mask in range(1 << n):
            if bin(mask).count("1") != depth or not np.isfinite(log_forward[mask]):
                continue
            remaining = full_mask ^ mask
            while remaining:
                bit = remaining & -remaining
                column = bit.bit_length() - 1
                next_mask = mask | bit
                candidate = log_forward[mask] + log_matrix[row, column]
                log_forward[next_mask] = np.logaddexp(log_forward[next_mask], candidate)
                remaining ^= bit

    log_numerators = np.full(n, -np.inf, dtype=np.float64)
    for column in range(n):
        minor_mask = full_mask ^ (1 << column)
        log_numerators[column] = log_forward[minor_mask] + log_matrix[target, column]
    return _normalized_log_marginal(log_numerators)


def exact_fixed_grouped_dp(
    A: np.ndarray,
    row_masses: np.ndarray,
    target_row: int = -1,
    floor: float = 0.0,
) -> np.ndarray:
    """Compute an exact fixed-policy marginal without expanding repeated rows.

    ``A`` has one row per distinct policy snapshot, and ``row_masses`` gives
    the number of identical rows represented by each compact row.  The
    expanded matrix must be square.  The dynamic-programming states are count
    vectors ``c`` satisfying ``0 <= c[g] <= row_masses[g]``, so the number of
    states is ``prod(row_masses + 1)`` rather than ``2**n``.

    The calculation is combinatorially exact: every permutation of the
    expanded matrix is represented.  Labeled permutations of identical rows
    contribute the same factor ``prod(factorial(row_masses[g]))``, which
    cancels from the normalized target marginal.  Computation is performed in
    the log domain, so the only remaining error is floating-point roundoff.

    If the target group has mass greater than one, the returned probabilities
    describe one distinguished expanded copy of that row and therefore sum to
    one.
    """
    matrix = _validate_nonnegative_matrix(A)
    counts = _integer_row_masses(row_masses, matrix.shape[0])
    target = _normalize_index(target_row, matrix.shape[0], "target_row")
    if counts[target] < 1:
        raise ValueError("The target row must have positive row mass.")
    if int(counts.sum()) != matrix.shape[1]:
        raise ValueError(
            "Expanded matrix must be square: "
            f"sum(row_masses)={int(counts.sum())}, columns={matrix.shape[1]}."
        )

    log_matrix = _log_matrix(matrix, floor)
    n_groups, n_columns = matrix.shape
    bases = counts + 1
    strides = np.ones(n_groups, dtype=np.int64)
    for group in range(1, n_groups):
        strides[group] = strides[group - 1] * bases[group - 1]
    n_states = int(np.prod(bases, dtype=object))
    if n_states > np.iinfo(np.int64).max:
        raise ValueError("The grouped state space is too large to index.")

    state_indices = np.arange(n_states, dtype=np.int64)
    group_counts = [
        (state_indices // strides[group]) % bases[group] for group in range(n_groups)
    ]
    state_depth = np.zeros(n_states, dtype=np.int64)
    for values in group_counts:
        state_depth += values
    layers = [np.flatnonzero(state_depth == depth) for depth in range(n_columns + 1)]

    log_forward = np.full(n_states, -np.inf, dtype=np.float64)
    log_forward[0] = 0.0
    for column in range(n_columns):
        layer = layers[column]
        for group in range(n_groups):
            if counts[group] == 0:
                continue
            sources = layer[group_counts[group][layer] < counts[group]]
            destinations = sources + strides[group]
            candidates = log_forward[sources] + log_matrix[group, column]
            log_forward[destinations] = np.logaddexp(
                log_forward[destinations], candidates
            )

    full_state = n_states - 1
    log_reverse = np.full(n_states, -np.inf, dtype=np.float64)
    log_reverse[full_state] = 0.0
    log_numerators = np.full(n_columns, -np.inf, dtype=np.float64)
    target_stride = strides[target]

    for column in range(n_columns - 1, -1, -1):
        layer = layers[column]
        target_sources = layer[group_counts[target][layer] < counts[target]]
        target_terms = (
            log_forward[target_sources]
            + log_matrix[target, column]
            + log_reverse[target_sources + target_stride]
        )
        log_numerators[column] = float(logsumexp(target_terms))

        for group in range(n_groups):
            if counts[group] == 0:
                continue
            sources = layer[group_counts[group][layer] < counts[group]]
            candidates = (
                log_matrix[group, column] + log_reverse[sources + strides[group]]
            )
            log_reverse[sources] = np.logaddexp(log_reverse[sources], candidates)

    return _normalized_log_marginal(log_numerators)


def _callback_log_weight(
    value: float,
    log_weights: bool,
    prefix_description: str,
    item: int,
) -> float:
    scalar = float(value)
    if log_weights:
        if np.isnan(scalar) or scalar == np.inf:
            raise ValueError(
                f"Callback returned invalid log weight for {prefix_description}, item={item}."
            )
        return scalar
    if not np.isfinite(scalar) or scalar < 0.0:
        raise ValueError(
            f"Callback returned invalid weight for {prefix_description}, item={item}."
        )
    return -np.inf if scalar == 0.0 else float(np.log(scalar))


def exact_adaptive_ordered_enumeration(
    n_items: int,
    weight_callback: AdaptiveOrderedCallback,
    log_weights: bool = False,
) -> np.ndarray:
    """Exact adaptive marginal for an order-sensitive update rule.

    ``weight_callback(prefix, item)`` is called at every permutation prefix and
    must return the probability/weight assigned to ``item`` after the ordered
    history ``prefix``.  With ``log_weights=True`` it instead returns its log.
    The returned marginal is over the final item in the adaptive permutation.
    """
    if int(n_items) != n_items or n_items < 1:
        raise ValueError("n_items must be a positive integer.")
    n = int(n_items)
    log_numerators = np.full(n, -np.inf, dtype=np.float64)

    for assignment in permutations(range(n)):
        prefix: Tuple[int, ...] = ()
        log_weight = 0.0
        for item in assignment:
            value = weight_callback(prefix, item)
            log_weight += _callback_log_weight(
                value, log_weights, f"prefix={prefix}", item
            )
            prefix = prefix + (item,)
        log_numerators[assignment[-1]] = np.logaddexp(
            log_numerators[assignment[-1]], log_weight
        )

    return _normalized_log_marginal(log_numerators)


def exact_adaptive_subset_dp(
    n_items: int,
    weight_callback: AdaptiveSubsetCallback,
    log_weights: bool = False,
) -> np.ndarray:
    """Exact adaptive marginal for a permutation-invariant update rule.

    ``weight_callback(prefix_set, item)`` may depend on the set of previously
    selected items but not their order.  Each state/transition is evaluated once
    and a log-domain subset DP sums over all histories reaching that state.
    """
    if int(n_items) != n_items or n_items < 1:
        raise ValueError("n_items must be a positive integer.")
    n = int(n_items)
    full_mask = (1 << n) - 1
    log_forward = np.full(1 << n, -np.inf, dtype=np.float64)
    log_forward[0] = 0.0

    for size in range(n - 1):
        for members in combinations(range(n), size):
            mask = sum(1 << item for item in members)
            if not np.isfinite(log_forward[mask]):
                continue
            prefix = frozenset(members)
            for item in range(n):
                bit = 1 << item
                if mask & bit:
                    continue
                value = weight_callback(prefix, item)
                log_transition = _callback_log_weight(
                    value, log_weights, f"prefix_set={prefix}", item
                )
                next_mask = mask | bit
                log_forward[next_mask] = np.logaddexp(
                    log_forward[next_mask],
                    log_forward[mask] + log_transition,
                )

    log_numerators = np.full(n, -np.inf, dtype=np.float64)
    for item in range(n):
        minor_mask = full_mask ^ (1 << item)
        members = frozenset(index for index in range(n) if index != item)
        value = weight_callback(members, item)
        log_transition = _callback_log_weight(
            value, log_weights, f"prefix_set={members}", item
        )
        log_numerators[item] = log_forward[minor_mask] + log_transition

    return _normalized_log_marginal(log_numerators)


# Alternate word order kept as discoverable aliases for experiment code.
adaptive_exact_ordered_enumeration = exact_adaptive_ordered_enumeration
adaptive_exact_subset_dp = exact_adaptive_subset_dp


@dataclass
class SinkhornResult:
    """Sinkhorn output together with numerical and clipping diagnostics."""

    p: np.ndarray
    Q: np.ndarray
    u: np.ndarray
    v: np.ndarray
    log_u: np.ndarray
    log_v: np.ndarray
    iterations: int
    row_residual: float
    col_residual: float
    row_residual_vector: np.ndarray
    col_residual_vector: np.ndarray
    converged: bool
    target_row: int
    tolerance: float
    max_iter: int
    floor: float
    n_clipped: int
    clipped_fraction: float
    clipping_mass: float
    max_clipping_delta: float

    @property
    def max_residual(self) -> float:
        """Maximum absolute primal marginal residual."""
        return max(self.row_residual, self.col_residual)

    @property
    def clipping_stats(self) -> Dict[str, float]:
        """JSON-friendly clipping summary."""
        return {
            "floor": float(self.floor),
            "n_clipped": int(self.n_clipped),
            "clipped_fraction": float(self.clipped_fraction),
            "clipping_mass": float(self.clipping_mass),
            "max_clipping_delta": float(self.max_clipping_delta),
        }


def _sinkhorn_inputs(
    A: np.ndarray,
    row_masses: np.ndarray,
    col_masses: Optional[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    matrix = _validate_nonnegative_matrix(A)
    m, n = matrix.shape
    rows = np.asarray(row_masses, dtype=np.float64)
    if rows.shape != (m,):
        raise ValueError(f"row_masses must have shape ({m},).")
    columns = (
        np.ones(n, dtype=np.float64)
        if col_masses is None
        else np.asarray(col_masses, dtype=np.float64)
    )
    if columns.shape != (n,):
        raise ValueError(f"col_masses must have shape ({n},).")
    if not np.all(np.isfinite(rows)) or np.any(rows <= 0.0):
        raise ValueError("All row masses must be finite and positive.")
    if not np.all(np.isfinite(columns)) or np.any(columns <= 0.0):
        raise ValueError("All column masses must be finite and positive.")
    if not np.isclose(rows.sum(), columns.sum(), rtol=1e-10, atol=1e-10):
        raise ValueError(
            f"Total mass mismatch: sum(row_masses)={rows.sum()}, "
            f"sum(col_masses)={columns.sum()}"
        )
    return matrix, rows, columns


def sinkhorn_log_domain(
    A: np.ndarray,
    row_masses: np.ndarray,
    col_masses: Optional[np.ndarray] = None,
    target_row: int = -1,
    max_iter: int = 5000,
    tol: float = 1e-10,
    eps: float = 1e-300,
) -> SinkhornResult:
    """Run log-domain Sinkhorn and return full primal diagnostics.

    Convergence is checked after every complete row/column scaling step using
    the maximum *primal* row and column marginal residual.  This is distinct
    from checking changes in the dual variables and matches the stopping
    criterion needed by Algorithm 2.
    """
    matrix, rows, columns = _sinkhorn_inputs(A, row_masses, col_masses)
    if int(max_iter) != max_iter or max_iter < 1:
        raise ValueError("max_iter must be a positive integer.")
    if not np.isfinite(tol) or tol < 0.0:
        raise ValueError("tol must be a finite nonnegative number.")
    if not np.isfinite(eps) or eps <= 0.0:
        raise ValueError("eps must be a finite positive number.")

    target = _normalize_index(target_row, matrix.shape[0], "target_row")
    clipping_delta = np.maximum(eps - matrix, 0.0)
    clipped_mask = clipping_delta > 0.0
    floored = np.maximum(matrix, eps)
    log_matrix = np.log(floored)
    log_rows = np.log(rows)
    log_columns = np.log(columns)
    log_u = np.zeros(matrix.shape[0], dtype=np.float64)
    log_v = np.zeros(matrix.shape[1], dtype=np.float64)

    converged = False
    row_residual_vector = np.full_like(rows, np.inf)
    col_residual_vector = np.full_like(columns, np.inf)
    iterations = 0
    for iteration in range(1, int(max_iter) + 1):
        log_u = log_rows - logsumexp(log_matrix + log_v[None, :], axis=1)
        log_v = log_columns - logsumexp(log_matrix + log_u[:, None], axis=0)

        # Check the same explicitly reconstructed primal matrix that is
        # returned below.  A log-sum-exp residual can straddle ``tol`` by a
        # few ulps relative to ``exp(log_Q).sum(...)``; stopping on the former
        # and then diagnosing the latter can otherwise report a premature
        # nonconvergence even though more iterations were available.
        log_Q = log_u[:, None] + log_matrix + log_v[None, :]
        Q = np.exp(log_Q)
        row_residual_vector = Q.sum(axis=1) - rows
        col_residual_vector = Q.sum(axis=0) - columns
        row_residual = float(np.max(np.abs(row_residual_vector)))
        col_residual = float(np.max(np.abs(col_residual_vector)))
        iterations = iteration
        if max(row_residual, col_residual) <= tol:
            converged = True
            break

    log_Q = log_u[:, None] + log_matrix + log_v[None, :]
    Q = np.exp(log_Q)
    row_residual_vector = Q.sum(axis=1) - rows
    col_residual_vector = Q.sum(axis=0) - columns
    row_residual = float(np.max(np.abs(row_residual_vector)))
    col_residual = float(np.max(np.abs(col_residual_vector)))
    converged = max(row_residual, col_residual) <= tol

    return SinkhornResult(
        p=Q[target, :].copy(),
        Q=Q,
        u=np.exp(log_u),
        v=np.exp(log_v),
        log_u=log_u,
        log_v=log_v,
        iterations=iterations,
        row_residual=row_residual,
        col_residual=col_residual,
        row_residual_vector=row_residual_vector,
        col_residual_vector=col_residual_vector,
        converged=converged,
        target_row=target,
        tolerance=float(tol),
        max_iter=int(max_iter),
        floor=float(eps),
        n_clipped=int(np.count_nonzero(clipped_mask)),
        clipped_fraction=float(np.mean(clipped_mask)),
        clipping_mass=float(np.sum(clipping_delta)),
        max_clipping_delta=float(np.max(clipping_delta)),
    )


# Descriptive alias for callers that want to emphasize diagnostics.
sinkhorn_log_domain_with_diagnostics = sinkhorn_log_domain


def sinkhorn_log_domain_with_row_masses(
    A: np.ndarray,
    row_masses: np.ndarray,
    col_masses: Optional[np.ndarray] = None,
    target_row: int = -1,
    max_iter: int = 5000,
    tol: float = 1e-10,
    eps: float = 1e-300,
    return_full: bool = False,
    return_result: bool = False,
):
    """Backward-compatible wrapper around :func:`sinkhorn_log_domain`.

    The historical return values are unchanged.  Set ``return_result=True`` to
    obtain :class:`SinkhornResult`; this option takes precedence over
    ``return_full``.
    """
    result = sinkhorn_log_domain(
        A=A,
        row_masses=row_masses,
        col_masses=col_masses,
        target_row=target_row,
        max_iter=max_iter,
        tol=tol,
        eps=eps,
    )
    if return_result:
        return result
    if return_full:
        return (
            result.p,
            result.Q,
            result.u,
            result.v,
            result.log_u,
            result.log_v,
        )
    return result.p


def normalize_weights(weights: ArrayLike) -> np.ndarray:
    """Return a validated probability vector."""
    values = np.asarray(weights, dtype=np.float64)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("weights must be a nonempty one-dimensional array.")
    if not np.all(np.isfinite(values)) or np.any(values < 0.0):
        raise ValueError("weights must be finite and nonnegative.")
    total = float(values.sum())
    if total <= 0.0:
        raise ValueError("weights must have positive total mass.")
    return values / total


def total_variation(
    p: ArrayLike,
    q: ArrayLike,
    normalize: bool = True,
) -> float:
    """Return ``0.5 * ||p - q||_1`` for two discrete measures."""
    left = normalize_weights(p) if normalize else np.asarray(p, dtype=np.float64)
    right = normalize_weights(q) if normalize else np.asarray(q, dtype=np.float64)
    if left.shape != right.shape or left.ndim != 1:
        raise ValueError("p and q must be one-dimensional arrays of equal shape.")
    if not normalize:
        if (
            not np.all(np.isfinite(left))
            or not np.all(np.isfinite(right))
            or np.any(left < 0.0)
            or np.any(right < 0.0)
        ):
            raise ValueError("p and q must be finite and nonnegative.")
    return 0.5 * float(np.sum(np.abs(left - right)))


def weighted_risk(weights: ArrayLike, losses: ArrayLike) -> float:
    """Compute risk after normalizing a nonnegative weight vector."""
    probabilities = normalize_weights(weights)
    loss_values = np.asarray(losses, dtype=np.float64)
    if loss_values.shape != probabilities.shape:
        raise ValueError("losses and weights must have the same shape.")
    if not np.all(np.isfinite(loss_values)):
        raise ValueError("losses must contain only finite values.")
    return float(np.dot(probabilities, loss_values))


@dataclass(frozen=True)
class RiskPerturbationResult:
    """Terms in ``|R_p-R_q| <= B TV(p,q)``."""

    risk_p: float
    risk_q: float
    absolute_difference: float
    total_variation: float
    bound: float
    holds: bool


def risk_perturbation_terms(
    p: ArrayLike,
    q: ArrayLike,
    losses: ArrayLike,
    loss_bound: float = 1.0,
    atol: float = 1e-12,
) -> RiskPerturbationResult:
    """Evaluate the bounded-loss total-variation perturbation inequality."""
    if not np.isfinite(loss_bound) or loss_bound < 0.0:
        raise ValueError("loss_bound must be finite and nonnegative.")
    if not np.isfinite(atol) or atol < 0.0:
        raise ValueError("atol must be finite and nonnegative.")
    loss_values = np.asarray(losses, dtype=np.float64)
    if (
        not np.all(np.isfinite(loss_values))
        or np.any(loss_values < -atol)
        or np.any(loss_values > loss_bound + atol)
    ):
        raise ValueError("losses must lie in [0, loss_bound].")
    risk_p = weighted_risk(p, loss_values)
    risk_q = weighted_risk(q, loss_values)
    difference = abs(risk_p - risk_q)
    tv = total_variation(p, q)
    bound = float(loss_bound) * tv
    return RiskPerturbationResult(
        risk_p=risk_p,
        risk_q=risk_q,
        absolute_difference=difference,
        total_variation=tv,
        bound=bound,
        holds=difference <= bound + atol,
    )


def risk_perturbation_inequality(
    p: ArrayLike,
    q: ArrayLike,
    losses: ArrayLike,
    loss_bound: float = 1.0,
    atol: float = 1e-12,
) -> bool:
    """Return whether the bounded-loss TV perturbation inequality holds."""
    return risk_perturbation_terms(
        p=p,
        q=q,
        losses=losses,
        loss_bound=loss_bound,
        atol=atol,
    ).holds


@dataclass(frozen=True)
class WeightLayerComparison:
    """Pairwise comparison between two normalized weight layers."""

    left: str
    right: str
    total_variation: float
    risk_left: Optional[float]
    risk_right: Optional[float]
    risk_difference: Optional[float]
    risk_bound: Optional[float]
    inequality_holds: Optional[bool]


def compare_weight_layers(
    layers: Mapping[str, ArrayLike],
    losses: Optional[ArrayLike] = None,
    loss_bound: float = 1.0,
    pairs: Optional[Sequence[Tuple[str, str]]] = None,
    atol: float = 1e-12,
) -> Dict[Tuple[str, str], WeightLayerComparison]:
    """Compare exact/adaptive/Sinkhorn weight layers without side effects.

    By default, compare adjacent layers in mapping order and the first layer to
    the last.  Passing explicit ``pairs`` is useful for a fixed output schema.
    """
    if len(layers) < 2:
        raise ValueError("At least two weight layers are required.")
    normalized = {name: normalize_weights(values) for name, values in layers.items()}
    shapes = {values.shape for values in normalized.values()}
    if len(shapes) != 1:
        raise ValueError("All weight layers must have the same shape.")

    names = list(normalized)
    if pairs is None:
        selected_pairs = list(zip(names[:-1], names[1:]))
        if len(names) > 2:
            selected_pairs.append((names[0], names[-1]))
    else:
        selected_pairs = list(pairs)

    comparisons: Dict[Tuple[str, str], WeightLayerComparison] = {}
    for left_name, right_name in selected_pairs:
        if left_name not in normalized or right_name not in normalized:
            raise KeyError(f"Unknown weight layer pair: {(left_name, right_name)}")
        left = normalized[left_name]
        right = normalized[right_name]
        tv = total_variation(left, right, normalize=False)
        if losses is None:
            comparison = WeightLayerComparison(
                left=left_name,
                right=right_name,
                total_variation=tv,
                risk_left=None,
                risk_right=None,
                risk_difference=None,
                risk_bound=None,
                inequality_holds=None,
            )
        else:
            terms = risk_perturbation_terms(
                left,
                right,
                losses,
                loss_bound=loss_bound,
                atol=atol,
            )
            comparison = WeightLayerComparison(
                left=left_name,
                right=right_name,
                total_variation=tv,
                risk_left=terms.risk_p,
                risk_right=terms.risk_q,
                risk_difference=terms.absolute_difference,
                risk_bound=terms.bound,
                inequality_holds=terms.holds,
            )
        comparisons[(left_name, right_name)] = comparison
    return comparisons


def compute_w_ptest_split_active_replacement(cal_test_vals_mat, depth_max):
    """Return unnormalized target-column weights for the final likelihood factors.

    Supply chronological rows explicitly, including repeated policies, with the
    target policy last. The depth limits the number of rows; every observation
    column remains available for assignment."""
    if (
        isinstance(depth_max, (bool, np.bool_))
        or not isinstance(depth_max, (int, np.integer))
        or depth_max < 1
    ):
        raise ValueError(
            "Error: depth_max should be an integer >= 1. Currently, depth_max="
            + str(depth_max)
        )
    cal_test_vals_mat = _validate_nonnegative_matrix(
        cal_test_vals_mat, "cal_test_vals_mat"
    )
    depth_max = min(int(depth_max), cal_test_vals_mat.shape[0])
    # The recursion's base case sums its input; pass exactly the retained rows.
    cal_test_vals_mat = cal_test_vals_mat[-depth_max:]

    if depth_max == 1:
        return cal_test_vals_mat[-1]

    n_cal_test = np.shape(cal_test_vals_mat)[1]
    adjusted_vals = deepcopy(cal_test_vals_mat[-1])
    idx_include = np.repeat(True, n_cal_test)

    for i in range(n_cal_test):
        idx_include[i] = False
        idx_include[i - 1] = True
        summation = compute_w_ptest_split_active_replacement_helper(
            cal_test_vals_mat[:-1, idx_include], depth_max - 1
        )
        adjusted_vals[i] = adjusted_vals[i] * summation
    return adjusted_vals


def compute_w_ptest_split_active_replacement_helper(cal_test_vals_mat, depth_max):
    """Sum injective assignments of the remaining rows to eligible columns."""
    if depth_max == 1 or len(cal_test_vals_mat) == 1:
        return np.sum(cal_test_vals_mat)

    else:
        summation = 0
        n_cal_test = np.shape(cal_test_vals_mat)[1]
        idx_include = np.repeat(True, n_cal_test)
        for i in range(n_cal_test):
            idx_include[i] = False
            idx_include[i - 1] = True
            summation += cal_test_vals_mat[
                -1, i
            ] * compute_w_ptest_split_active_replacement_helper(
                cal_test_vals_mat[:-1, idx_include], depth_max - 1
            )
        return summation
