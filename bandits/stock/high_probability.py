"""Concentration and Learn-then-Test rules for the ETF candidate grid."""

import numpy as np
from scipy.special import ndtr
from scipy.stats import binom


METHODS = ("ucb-hoeffding", "ucb-bernstein", "ltt")


def hb_pvalue(risk, target, count):
    """Hoeffding-Bentkus p-values with the stock experiment's endpoint convention."""
    n = np.maximum(1, np.floor(count)).astype(int)
    x = np.clip(risk, 0.0, 1.0)
    target = np.clip(target, 1e-12, 1 - 1e-12)
    a = np.minimum(x, target)
    kl = a * np.log((a + 1e-12) / target) + (1 - a) * np.log(
        (1 - a + 1e-12) / (1 - target)
    )
    return np.minimum.reduce(
        [np.ones_like(x), np.exp(-n * kl), np.e * binom.cdf(np.ceil(n * x), n, target)]
    )


def select(
    weights, losses, *, method, target, delta, test="clt", correction="fixed-sequence"
):
    """Return the selected row and its bound (UCB) or weighted point estimate (LTT).

    Rows are ordered from smallest to largest policy parameter. The final row is
    deployed when the admissible set is empty, as in the stock experiment.
    """
    weights = np.asarray(weights, dtype=float)
    losses = np.asarray(losses, dtype=float)
    if (
        weights.ndim != 2
        or min(weights.shape) < 1
        or losses.shape != (weights.shape[1],)
    ):
        raise ValueError(
            "Expected a candidate-by-observation weight matrix and one loss per observation"
        )
    if (
        not np.isfinite(weights).all()
        or (weights < 0).any()
        or (weights.sum(axis=1) <= 0).any()
    ):
        raise ValueError(
            "Each candidate needs finite, nonnegative weights of positive total mass"
        )
    if not np.isfinite(losses).all() or (losses < 0).any() or (losses > 1).any():
        raise ValueError("Stock losses must lie in [0, 1]")
    if not (0 < target < 1 and 0 < delta < 1):
        raise ValueError("Target and delta must lie strictly between zero and one")

    total = weights.sum(axis=1, keepdims=True)
    # The archived LTT and Bernstein implementations add epsilon to the row mass.
    w = weights / (total if method == "ucb-hoeffding" else total + 1e-12)
    point = w @ losses
    count = len(point)
    squared_mass = (w**2).sum(axis=1)
    variance = (w**2 * (losses - point[:, None]) ** 2).sum(axis=1)
    log_factor = np.log(count / delta)
    if method == "ucb-hoeffding":
        scores = point + np.sqrt(0.5 * log_factor * squared_mass)
        accepted = scores <= target
    elif method == "ucb-bernstein":
        scores = point + (
            np.sqrt(2 * variance * log_factor)
            + 3 * w.max(axis=1) * losses.max() * log_factor
        )
        accepted = scores < target
    elif method == "ltt":
        if test == "clt":
            p = ndtr((point - target) / np.sqrt(np.maximum(variance, 1e-12)))
        elif test == "hb":
            p = hb_pvalue(point, target, 1 / (squared_mass + 1e-12))
        elif test == "hb-original":
            p = hb_pvalue(point, target, len(losses))
        else:
            raise ValueError(f"Unknown stock LTT test: {test}")
        if correction == "fixed-sequence":
            accepted = np.logical_and.accumulate((p <= delta)[::-1])[::-1]
        elif correction == "bonferroni":
            accepted = p <= delta / count
        else:
            raise ValueError(f"Unknown stock LTT correction: {correction}")
        scores = point
    else:
        raise ValueError(f"Unknown stock calibration method: {method}")

    feasible = np.flatnonzero(accepted)
    index = int(feasible[0]) if feasible.size else count - 1
    return index, float(scores[index])
