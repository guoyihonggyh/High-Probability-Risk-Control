"""Gaussian multiplier bootstrap utilities for simultaneous risk UCBs.

The functions in this module treat every candidate/risk pair as one
coordinate of a simultaneous confidence bound.  A single Gaussian
multiplier vector is reused across *all* coordinates in each bootstrap
replicate.  This is important: drawing multipliers independently for each
coordinate would destroy the dependence induced by the shared observations
and generally make the max statistic unnecessarily conservative.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass(frozen=True)
class GaussianMultiplierUCBResult:
    """Result of a simultaneous Gaussian multiplier upper confidence bound.

    Attributes
    ----------
    risk_hat:
        Weighted empirical risk for every coordinate.
    standard_error:
        Conditional standard deviation of the centered multiplier statistic
        for every coordinate.
    critical_value:
        The nonnegative empirical ``(1 - alpha)`` max-statistic quantile.  It
        has risk units for a nonstudentized bootstrap and is dimensionless
        for a studentized bootstrap.
    ucb:
        Simultaneous upper confidence bound, with the same shape as
        ``risk_hat``.
    max_draws:
        One maximum across all coordinates for each bootstrap replicate.
        For a studentized bootstrap these are maxima of standardized draws.
    coordinate_shape:
        Shape of the coordinate grid: ``(L,)`` for a single risk and
        ``(L, M)`` for ``M`` risks.
    """

    risk_hat: np.ndarray
    standard_error: np.ndarray
    critical_value: float
    ucb: np.ndarray
    max_draws: np.ndarray
    coordinate_shape: Tuple[int, ...]

    @property
    def q_star(self) -> float:
        """Alias used in the paper and experiment logs."""

        return self.critical_value


# A shorter name is convenient for callers and keeps the result type explicit.
BootstrapUCBResult = GaussianMultiplierUCBResult


def _validate_bootstrap_parameters(
    *,
    alpha: float,
    n_boot: int,
    seed: int,
    studentized: bool,
    normalization_tolerance: float,
    min_standard_error: float,
) -> None:
    if isinstance(n_boot, (bool, np.bool_)) or not isinstance(
        n_boot, (int, np.integer)
    ):
        raise TypeError("n_boot must be a positive integer")
    if n_boot <= 0:
        raise ValueError("n_boot must be a positive integer")

    if isinstance(alpha, (bool, np.bool_)) or not np.isscalar(alpha):
        raise TypeError("alpha must be a scalar in (0, 1)")
    if not np.isfinite(alpha) or not 0.0 < float(alpha) < 1.0:
        raise ValueError("alpha must be strictly between 0 and 1")

    if isinstance(seed, (bool, np.bool_)) or not isinstance(
        seed, (int, np.integer)
    ):
        raise TypeError("seed must be an integer")
    if not isinstance(studentized, (bool, np.bool_)):
        raise TypeError("studentized must be a boolean")

    if (
        not np.isscalar(normalization_tolerance)
        or not np.isfinite(normalization_tolerance)
        or float(normalization_tolerance) < 0.0
    ):
        raise ValueError("normalization_tolerance must be finite and nonnegative")
    if (
        not np.isscalar(min_standard_error)
        or not np.isfinite(min_standard_error)
        or float(min_standard_error) <= 0.0
    ):
        raise ValueError("min_standard_error must be finite and positive")


def _validate_multi_inputs(
    weights: np.ndarray,
    losses: np.ndarray,
    *,
    normalization_tolerance: float,
) -> Tuple[np.ndarray, np.ndarray]:
    weights_array = np.asarray(weights, dtype=np.float64)
    losses_array = np.asarray(losses, dtype=np.float64)

    if weights_array.ndim != 3:
        raise ValueError(
            "multi-risk weights must have shape (L, M, n); "
            f"received {weights_array.shape}"
        )
    if losses_array.ndim != 2:
        raise ValueError(
            "multi-risk losses must have shape (M, n); "
            f"received {losses_array.shape}"
        )

    num_candidates, num_risks, num_observations = weights_array.shape
    if min(num_candidates, num_risks, num_observations) <= 0:
        raise ValueError("weights must have nonempty L, M, and n dimensions")
    if losses_array.shape != (num_risks, num_observations):
        raise ValueError(
            "shape mismatch: weights have shape "
            f"{weights_array.shape}, but losses have shape {losses_array.shape}"
        )
    if not np.all(np.isfinite(weights_array)):
        raise ValueError("weights must contain only finite values")
    if np.any(weights_array < 0.0):
        raise ValueError("weights must be nonnegative")
    if not np.all(np.isfinite(losses_array)):
        raise ValueError("losses must contain only finite values")

    row_sums = np.sum(weights_array, axis=-1)
    if not np.allclose(
        row_sums,
        1.0,
        rtol=0.0,
        atol=float(normalization_tolerance),
    ):
        largest_error = float(np.max(np.abs(row_sums - 1.0)))
        raise ValueError(
            "each (candidate, risk) weight vector must sum to 1; "
            f"largest absolute error is {largest_error:.3g}"
        )

    return weights_array, losses_array


def _higher_quantile(values: np.ndarray, probability: float) -> float:
    """Return a deterministic conservative empirical quantile.

    ``method`` was named ``interpolation`` in older NumPy releases, so the
    fallback keeps this module usable in the project's older environments.
    """

    try:
        return float(np.quantile(values, probability, method="higher"))
    except TypeError:  # pragma: no cover - exercised only with old NumPy
        return float(np.quantile(values, probability, interpolation="higher"))


def _gaussian_multiplier_max_ucb_multi(
    weights: np.ndarray,
    losses: np.ndarray,
    *,
    n_boot: int,
    alpha: float,
    seed: int,
    studentized: bool,
    normalization_tolerance: float,
    min_standard_error: float,
) -> GaussianMultiplierUCBResult:
    _validate_bootstrap_parameters(
        alpha=alpha,
        n_boot=n_boot,
        seed=seed,
        studentized=studentized,
        normalization_tolerance=normalization_tolerance,
        min_standard_error=min_standard_error,
    )
    weights_array, losses_array = _validate_multi_inputs(
        weights,
        losses,
        normalization_tolerance=normalization_tolerance,
    )

    risk_hat = np.einsum(
        "lmn,mn->lm", weights_array, losses_array, optimize=True
    )
    # The UCB targets the upper-tail process
    #     true_risk(lambda) - estimated_risk(lambda).
    # Its multiplier analogue therefore uses estimated risk minus each
    # observed loss.  Gaussian symmetry leaves each coordinate's marginal
    # law unchanged, but the sign matters for fixed draws of the shared
    # maximum across coordinates.
    centered_contributions = weights_array * (
        risk_hat[:, :, None] - losses_array[None, :, :]
    )
    standard_error = np.sqrt(
        np.sum(np.square(centered_contributions), axis=-1)
    )

    # Shape is (n_boot, n).  Each row is one shared multiplier vector used
    # for every (candidate, risk) coordinate.
    rng = np.random.default_rng(int(seed))
    multipliers = rng.standard_normal(
        (int(n_boot), weights_array.shape[-1])
    )
    flat_contributions = centered_contributions.reshape(
        -1, weights_array.shape[-1]
    )
    coordinate_draws = multipliers @ flat_contributions.T

    if studentized:
        flat_standard_error = standard_error.reshape(-1)
        nondegenerate = flat_standard_error > float(min_standard_error)
        standardized_draws = np.zeros_like(coordinate_draws)
        standardized_draws[:, nondegenerate] = (
            coordinate_draws[:, nondegenerate]
            / flat_standard_error[None, nondegenerate]
        )
        max_draws = np.max(standardized_draws, axis=1)
    else:
        max_draws = np.max(coordinate_draws, axis=1)

    critical_value = max(
        0.0, _higher_quantile(max_draws, 1.0 - float(alpha))
    )
    if studentized:
        ucb = risk_hat + critical_value * standard_error
    else:
        ucb = risk_hat + critical_value

    return GaussianMultiplierUCBResult(
        risk_hat=risk_hat,
        standard_error=standard_error,
        critical_value=critical_value,
        ucb=ucb,
        max_draws=max_draws,
        coordinate_shape=risk_hat.shape,
    )


def gaussian_multiplier_max_ucb_single(
    weights: np.ndarray,
    loss: np.ndarray,
    *,
    n_boot: int,
    alpha: float,
    seed: int,
    studentized: bool = False,
    normalization_tolerance: float = 1e-8,
    min_standard_error: float = 1e-12,
) -> GaussianMultiplierUCBResult:
    """Compute a simultaneous max-UCB for one risk over ``L`` candidates.

    Parameters
    ----------
    weights:
        Nonnegative normalized weights with shape ``(L, n)``.
    loss:
        Observed losses with shape ``(n,)``.
    n_boot, alpha, seed:
        Bootstrap replicate count, failure probability, and deterministic
        random seed.
    studentized:
        If true, bootstrap the maximum of coordinate-wise t statistics and
        rescale the resulting critical value by each coordinate's standard
        error.  Otherwise bootstrap the raw centered deviations.
    """

    weights_array = np.asarray(weights, dtype=np.float64)
    loss_array = np.asarray(loss, dtype=np.float64)
    if weights_array.ndim != 2:
        raise ValueError(
            "single-risk weights must have shape (L, n); "
            f"received {weights_array.shape}"
        )
    if loss_array.ndim != 1:
        raise ValueError(
            "single-risk loss must have shape (n,); "
            f"received {loss_array.shape}"
        )

    multi_result = _gaussian_multiplier_max_ucb_multi(
        weights_array[:, None, :],
        loss_array[None, :],
        n_boot=n_boot,
        alpha=alpha,
        seed=seed,
        studentized=studentized,
        normalization_tolerance=normalization_tolerance,
        min_standard_error=min_standard_error,
    )
    return GaussianMultiplierUCBResult(
        risk_hat=multi_result.risk_hat[:, 0],
        standard_error=multi_result.standard_error[:, 0],
        critical_value=multi_result.critical_value,
        ucb=multi_result.ucb[:, 0],
        max_draws=multi_result.max_draws,
        coordinate_shape=(weights_array.shape[0],),
    )


def gaussian_multiplier_max_ucb_multi(
    weights: np.ndarray,
    losses: np.ndarray,
    *,
    n_boot: int,
    alpha: float,
    seed: int,
    studentized: bool = False,
    normalization_tolerance: float = 1e-8,
    min_standard_error: float = 1e-12,
) -> GaussianMultiplierUCBResult:
    """Compute a max-UCB jointly over ``L`` candidates and ``M`` risks.

    ``weights`` must have shape ``(L, M, n)`` and ``losses`` shape
    ``(M, n)``.  Within each replicate, the same length-``n`` Gaussian
    multiplier vector is used for all ``L * M`` coordinates.
    """

    return _gaussian_multiplier_max_ucb_multi(
        weights,
        losses,
        n_boot=n_boot,
        alpha=alpha,
        seed=seed,
        studentized=studentized,
        normalization_tolerance=normalization_tolerance,
        min_standard_error=min_standard_error,
    )


def gaussian_multiplier_max_ucb(
    weights: np.ndarray,
    losses: np.ndarray,
    *,
    n_boot: int,
    alpha: float,
    seed: int,
    studentized: bool = False,
    normalization_tolerance: float = 1e-8,
    min_standard_error: float = 1e-12,
) -> GaussianMultiplierUCBResult:
    """Dispatch to the single- or multi-risk implementation by array rank."""

    weights_array = np.asarray(weights)
    if weights_array.ndim == 2:
        return gaussian_multiplier_max_ucb_single(
            weights,
            losses,
            n_boot=n_boot,
            alpha=alpha,
            seed=seed,
            studentized=studentized,
            normalization_tolerance=normalization_tolerance,
            min_standard_error=min_standard_error,
        )
    if weights_array.ndim == 3:
        return gaussian_multiplier_max_ucb_multi(
            weights,
            losses,
            n_boot=n_boot,
            alpha=alpha,
            seed=seed,
            studentized=studentized,
            normalization_tolerance=normalization_tolerance,
            min_standard_error=min_standard_error,
        )
    raise ValueError(
        "weights must have shape (L, n) or (L, M, n); "
        f"received {weights_array.shape}"
    )


__all__ = [
    "BootstrapUCBResult",
    "GaussianMultiplierUCBResult",
    "gaussian_multiplier_max_ucb",
    "gaussian_multiplier_max_ucb_multi",
    "gaussian_multiplier_max_ucb_single",
]
