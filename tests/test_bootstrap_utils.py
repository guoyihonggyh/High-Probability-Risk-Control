import numpy as np
import pytest

from bootstrap_utils import (
    GaussianMultiplierUCBResult,
    gaussian_multiplier_max_ucb,
    gaussian_multiplier_max_ucb_multi,
    gaussian_multiplier_max_ucb_single,
)


def _single_inputs():
    weights = np.array(
        [
            [0.10, 0.20, 0.30, 0.40],
            [0.40, 0.30, 0.20, 0.10],
            [0.25, 0.25, 0.25, 0.25],
        ],
        dtype=np.float64,
    )
    loss = np.array([0.0, 1.0, 0.25, 0.75], dtype=np.float64)
    return weights, loss


def _higher_quantile(values, probability):
    try:
        return float(np.quantile(values, probability, method="higher"))
    except TypeError:
        return float(
            np.quantile(values, probability, interpolation="higher")
        )


def test_fixed_seed_is_exactly_reproducible():
    weights, loss = _single_inputs()
    kwargs = dict(n_boot=257, alpha=0.1, seed=831)

    first = gaussian_multiplier_max_ucb_single(weights, loss, **kwargs)
    second = gaussian_multiplier_max_ucb_single(weights, loss, **kwargs)

    assert isinstance(first, GaussianMultiplierUCBResult)
    np.testing.assert_array_equal(first.risk_hat, second.risk_hat)
    np.testing.assert_array_equal(
        first.standard_error, second.standard_error
    )
    np.testing.assert_array_equal(first.max_draws, second.max_draws)
    np.testing.assert_array_equal(first.ucb, second.ucb)
    assert first.critical_value == second.critical_value
    assert first.q_star == first.critical_value


def test_single_and_multi_ucb_shapes():
    weights, loss = _single_inputs()
    single = gaussian_multiplier_max_ucb(
        weights, loss, n_boot=101, alpha=0.2, seed=4
    )

    assert single.risk_hat.shape == (3,)
    assert single.standard_error.shape == (3,)
    assert single.ucb.shape == (3,)
    assert single.max_draws.shape == (101,)
    assert single.coordinate_shape == (3,)

    losses = np.stack([loss, 1.0 - loss])
    multi_weights = np.repeat(weights[:, None, :], repeats=2, axis=1)
    multi = gaussian_multiplier_max_ucb(
        multi_weights, losses, n_boot=101, alpha=0.2, seed=4
    )

    assert multi.risk_hat.shape == (3, 2)
    assert multi.standard_error.shape == (3, 2)
    assert multi.ucb.shape == (3, 2)
    assert multi.max_draws.shape == (101,)
    assert multi.coordinate_shape == (3, 2)


def test_shared_multipliers_preserve_duplicate_coordinate_dependence():
    """Duplicating a coordinate must not change its max-statistic draws.

    With shared multipliers, the duplicate coordinate has exactly the same
    draw in every replicate.  Independent coordinate-wise multipliers would
    make the maximum differ almost surely.
    """

    weights, loss = _single_inputs()
    reference = gaussian_multiplier_max_ucb_single(
        weights[:1], loss, n_boot=400, alpha=0.1, seed=19
    )

    duplicate_weights = np.broadcast_to(
        weights[:1, None, :], (1, 2, weights.shape[1])
    ).copy()
    duplicate_losses = np.stack([loss, loss])
    duplicated = gaussian_multiplier_max_ucb_multi(
        duplicate_weights,
        duplicate_losses,
        n_boot=400,
        alpha=0.1,
        seed=19,
    )

    # BLAS may accumulate the duplicated matrix product in a different order,
    # so require machine-precision agreement rather than bitwise identity.
    np.testing.assert_allclose(
        duplicated.max_draws, reference.max_draws, rtol=1e-13, atol=1e-15
    )
    assert duplicated.critical_value == reference.critical_value


def test_single_risk_matches_multi_risk_with_m_equal_to_one():
    weights, loss = _single_inputs()
    kwargs = dict(n_boot=301, alpha=0.05, seed=97)

    single = gaussian_multiplier_max_ucb_single(weights, loss, **kwargs)
    multi = gaussian_multiplier_max_ucb_multi(
        weights[:, None, :], loss[None, :], **kwargs
    )

    np.testing.assert_array_equal(single.risk_hat, multi.risk_hat[:, 0])
    np.testing.assert_array_equal(
        single.standard_error, multi.standard_error[:, 0]
    )
    np.testing.assert_array_equal(single.max_draws, multi.max_draws)
    np.testing.assert_array_equal(single.ucb, multi.ucb[:, 0])
    assert single.critical_value == multi.critical_value
    assert single.coordinate_shape == (weights.shape[0],)
    assert multi.coordinate_shape == (weights.shape[0], 1)


def test_studentized_bootstrap_matches_manual_shared_draws():
    weights, loss = _single_inputs()
    n_boot = 211
    alpha = 0.1
    seed = 1234

    result = gaussian_multiplier_max_ucb_single(
        weights,
        loss,
        n_boot=n_boot,
        alpha=alpha,
        seed=seed,
        studentized=True,
    )

    risk_hat = weights @ loss
    # The upper-bound process is true risk minus estimated risk, so its
    # multiplier analogue uses risk_hat - observed loss.
    centered = weights * (risk_hat[:, None] - loss[None, :])
    standard_error = np.sqrt(np.sum(centered**2, axis=1))
    multipliers = np.random.default_rng(seed).standard_normal(
        (n_boot, loss.size)
    )
    coordinate_draws = multipliers @ centered.T
    expected_max_draws = np.max(
        coordinate_draws / standard_error[None, :], axis=1
    )
    expected_q_star = max(
        0.0, _higher_quantile(expected_max_draws, 1.0 - alpha)
    )

    np.testing.assert_allclose(result.risk_hat, risk_hat, rtol=0, atol=1e-15)
    np.testing.assert_allclose(
        result.standard_error, standard_error, rtol=0, atol=1e-15
    )
    np.testing.assert_allclose(
        result.max_draws, expected_max_draws, rtol=0, atol=1e-15
    )
    assert result.critical_value == pytest.approx(
        expected_q_star, rel=0, abs=1e-15
    )
    np.testing.assert_allclose(
        result.ucb,
        risk_hat + expected_q_star * standard_error,
        rtol=0,
        atol=1e-15,
    )


@pytest.mark.parametrize(
    "weights, loss, expected_message",
    [
        (
            np.array([[0.2, 0.2]]),
            np.array([0.0, 1.0]),
            "sum to 1",
        ),
        (
            np.array([[1.1, -0.1]]),
            np.array([0.0, 1.0]),
            "nonnegative",
        ),
        (
            np.array([[0.5, 0.5]]),
            np.array([0.0, np.nan]),
            "finite",
        ),
    ],
)
def test_invalid_weights_and_losses_are_rejected(
    weights, loss, expected_message
):
    with pytest.raises(ValueError, match=expected_message):
        gaussian_multiplier_max_ucb_single(
            weights, loss, n_boot=20, alpha=0.1, seed=1
        )


@pytest.mark.parametrize(
    "kwargs, error_type, expected_message",
    [
        ({"n_boot": 0, "alpha": 0.1, "seed": 1}, ValueError, "n_boot"),
        ({"n_boot": 10.5, "alpha": 0.1, "seed": 1}, TypeError, "n_boot"),
        ({"n_boot": 10, "alpha": 0.0, "seed": 1}, ValueError, "alpha"),
        ({"n_boot": 10, "alpha": 1.0, "seed": 1}, ValueError, "alpha"),
        ({"n_boot": 10, "alpha": 0.1, "seed": 1.5}, TypeError, "seed"),
    ],
)
def test_invalid_bootstrap_parameters_are_rejected(
    kwargs, error_type, expected_message
):
    weights, loss = _single_inputs()
    with pytest.raises(error_type, match=expected_message):
        gaussian_multiplier_max_ucb_single(weights, loss, **kwargs)
