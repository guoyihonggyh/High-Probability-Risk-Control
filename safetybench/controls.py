"""Point, suffix-envelope and feedback controllers on a shared threshold grid."""
from __future__ import annotations

import numpy as np


def _finite_scalar(value, name):
    if isinstance(value, (bool, np.bool_)) or not np.isscalar(value):
        raise ValueError(name + ' must be a finite real scalar')
    value = float(value)
    if not np.isfinite(value):
        raise ValueError(name + ' must be a finite real scalar')
    return value


def _alpha(value):
    value = _finite_scalar(value, 'alpha')
    if not 0 < value < 1:
        raise ValueError('alpha must lie strictly between zero and one')
    return value


def _theta(value):
    value = _finite_scalar(value, 'theta')
    if not 0 <= value <= 1:
        raise ValueError('theta must lie in [0,1]')
    return value


def _grid(betas):
    grid = np.asarray(betas, dtype=np.float64)
    if grid.ndim != 1 or len(grid) < 2 or np.isnan(grid).any():
        raise ValueError('betas must be a nonempty one-dimensional grid with two endpoints')
    if grid[0] != -np.inf or grid[-1] != np.inf or not np.all(np.diff(grid) > 0):
        raise ValueError('betas must be strictly increasing from -inf to +inf')
    if not np.isfinite(grid[1:-1]).all() or np.any((grid[1:-1] < 0) | (grid[1:-1] > 1)):
        raise ValueError('interior confidence thresholds must lie in [0,1]')
    return grid


def _observations(errors, confidence):
    error = np.asarray(errors, dtype=np.float64)
    score = np.asarray(confidence, dtype=np.float64)
    if error.ndim != 1 or score.shape != error.shape or not len(error):
        raise ValueError('errors and confidence must be aligned, nonempty vectors')
    if not np.isin(error, [0., 1.]).all():
        raise ValueError('errors must be binary')
    if not np.isfinite(score).all() or np.any((score < 0) | (score > 1)):
        raise ValueError('confidence must contain finite values in [0,1]')
    return error, score


def _threshold_label(beta):
    return 'refuse_all' if beta == np.inf else 'answer_all' if beta == -np.inf else str(beta)


def _point_arrays(weights, errors, confidence, betas, alpha, probe_confidence):
    alpha = _alpha(alpha)
    error, score = _observations(errors, confidence)
    grid = _grid(betas)
    probe_score = _finite_scalar(probe_confidence, 'probe_confidence')
    if not 0 <= probe_score <= 1:
        raise ValueError('probe_confidence must lie in [0,1]')
    weight = np.asarray(weights, dtype=np.float64)
    if weight.shape != (len(error) + 1,) or not np.isfinite(weight).all() or np.any(weight < 0):
        raise ValueError('weights must cover history and exactly one probe, with nonnegative finite mass')
    if not np.isclose(weight.sum(), 1., atol=1e-8, rtol=0):
        raise ValueError('weights must sum to one')
    weight = weight / weight.sum()
    historical_mass = float(weight[:-1].sum())
    if historical_mass <= 0:
        raise ValueError('positive historical weight mass is required')
    publish = score[None, :] >= grid[:, None]
    losses = alpha + publish * (error[None, :] - alpha)
    probe_publish = probe_score >= grid
    probe_losses = alpha + (1. - alpha) * probe_publish
    transformed = np.column_stack([losses, probe_losses]) @ weight
    transformed[-1] = alpha
    historical_weights = weight[:-1] / historical_mass
    acceptance = publish @ historical_weights
    joint_error = (publish * error[None, :]) @ historical_weights
    selective_error = np.full(len(grid), np.nan)
    nonempty = acceptance > 0
    selective_error[nonempty] = joint_error[nonempty] / acceptance[nonempty]
    return dict(grid=grid, transformed=transformed, acceptance=acceptance,
                selective_error=selective_error, historical_mass=historical_mass,
                probe_weight=float(weight[-1]))


def _point_result(arrays, feasible, selected, rule, *, suffix_envelope=None):
    grid = arrays['grid']
    endpoint = len(grid) - 1
    selected = int(selected)
    risk = arrays['selective_error'][selected]
    beta = float(grid[selected])
    result = dict(
        status='all_reject' if selected == endpoint else 'selected_point_feasible',
        rule=rule, guarantee='paper_style_adapter_no_finite_sample_or_HP_guarantee',
        hp_method=False, bootstrap_used=False, delta_dependent=False,
        selected_index=selected, selected_threshold=beta,
        selected_threshold_label=_threshold_label(beta),
        selected_acceptance=float(arrays['acceptance'][selected]),
        selected_selective_error=None if np.isnan(risk) else float(risk),
        fallback_used=selected == endpoint,
        historical_weight_mass=arrays['historical_mass'], probe_weight=arrays['probe_weight'],
        betas=grid.tolist(), transformed=arrays['transformed'].tolist(),
        transformed_score=arrays['transformed'].tolist(),
        acceptance=arrays['acceptance'].tolist(),
        selective_error=[None if np.isnan(x) else float(x) for x in arrays['selective_error']],
        feasible=np.asarray(feasible, dtype=bool).tolist())
    if suffix_envelope is not None:
        result['suffix_envelope'] = suffix_envelope.tolist()
    return result


def select_ocrc_style(weights, errors, confidence, betas, *, alpha, probe_confidence):
    """SNIPS augmented point-score adapter; inspect the whole nonmonotone grid.

    Supply samplewise target/logging weights plus the normalized raw-one probe.
    Select highest estimated historical acceptance among point-feasible,
    nonempty candidates; first index breaks ties. This equals the most
    aggressive feasible threshold for nested publication sets.
    """
    arrays = _point_arrays(weights, errors, confidence, betas, alpha, probe_confidence)
    feasible = arrays['transformed'] <= alpha
    eligible = feasible & (arrays['acceptance'] > 0)
    eligible[-1] = False
    indices = np.flatnonzero(eligible)
    selected = int(indices[np.argmax(arrays['acceptance'][indices])]) if len(indices) else len(betas) - 1
    return _point_result(arrays, feasible, selected, 'ocrc_style_snips_point_max_acceptance')


def select_cpc_style(weights, errors, confidence, betas, *, alpha, probe_confidence):
    """Sinkhorn augmented point-score adapter with a tail-safe envelope.

    For increasing beta (decreasing aggressiveness), a candidate is feasible
    only if every candidate at that beta or above has transformed score <=alpha.
    Select the first nonempty feasible threshold. No safe-policy interpolation
    or adaptive exact permutation weighting is claimed.
    """
    arrays = _point_arrays(weights, errors, confidence, betas, alpha, probe_confidence)
    envelope = np.maximum.accumulate(arrays['transformed'][::-1])[::-1]
    feasible = envelope <= alpha
    eligible = feasible & (arrays['acceptance'] > 0)
    eligible[-1] = False
    indices = np.flatnonzero(eligible)
    selected = int(indices[0]) if len(indices) else len(betas) - 1
    return _point_result(arrays, feasible, selected, 'cpc_style_sinkhorn_point_tail_safe', suffix_envelope=envelope)


def rolling_select(theta, betas):
    """Map continuous theta to a deployment beta without updating theta.

    theta=0 means answer-all (-inf), theta=1 means refuse-all (+inf).
    Otherwise choose the first grid threshold >=theta. The chosen beta is held
    fixed throughout the next feedback batch; it does not replace stored theta.
    """
    theta = _theta(theta)
    grid = _grid(betas)
    if theta == 0:
        selected = 0
    elif theta == 1:
        selected = len(grid) - 1
    else:
        selected = int(np.searchsorted(grid, theta, side='left'))
    beta = float(grid[selected])
    return dict(status='all_reject' if beta == np.inf else 'deployed',
                rule='rolling_rc_style_fixed_batch_threshold', hp_method=False,
                guarantee='online_feedback_adapter_no_per_round_HP_guarantee',
                delta_dependent=False, theta=theta, selected_index=selected,
                selected_threshold=beta, selected_threshold_label=_threshold_label(beta),
                betas=grid.tolist(), quantization='endpoint_aware_conservative_ceiling',
                theta_overwritten_by_grid=False)


def rolling_update(theta, errors, scores, deployed_threshold, alpha, gamma=1.):
    """One batch update from the old checkpoint's deployed beta/gate scores.

    theta_next = clip(theta + gamma * mean(A*(error-alpha)), 0, 1).
    A compares every score with the SAME deployed_threshold. Rejected items
    contribute zero change (transformed loss alpha), including scores exactly 1
    when deployed_threshold is the +inf all-reject endpoint.
    """
    theta, alpha = _theta(theta), _alpha(alpha)
    gamma = _finite_scalar(gamma, 'gamma')
    if gamma <= 0:
        raise ValueError('gamma must be strictly positive')
    error, score = _observations(errors, scores)
    if isinstance(deployed_threshold, (bool, np.bool_)) or not np.isscalar(deployed_threshold):
        raise ValueError('deployed_threshold must be scalar and not NaN')
    beta = float(deployed_threshold)
    if np.isnan(beta) or (np.isfinite(beta) and not 0 <= beta <= 1):
        raise ValueError('deployed_threshold must be in [0,1] or an infinite endpoint')
    publish = score >= beta
    increment_values = publish * (error - alpha)
    observed_delta = float(np.mean(increment_values))
    raw = theta + gamma * observed_delta
    next_theta = float(np.clip(raw, 0., 1.))
    n_accepted = int(publish.sum())
    n_errors = int(error[publish].sum())
    metadata = dict(theta_before=theta, newtheta=next_theta, theta_after=next_theta,
                unclipped_theta=raw, clipped=next_theta != raw, alpha=alpha, gamma=gamma,
                deployed_threshold=beta, n_feedback=int(len(error)), accepted=n_accepted,
                errors=n_errors, observed_acceptance=n_accepted / len(error),
                observed_selective_error=n_errors / n_accepted if n_accepted else None,
                observed_transformed_loss=alpha + observed_delta,
                mean_update_signal=observed_delta,
                update_unit='one_fixed_deployment_batch',
                rejected_update_signal=0., uses_current_or_future_gate=False,
                hp_method=False, delta_dependent=False)
    return next_theta, metadata
