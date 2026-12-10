"""Training-only heads with explicitly supplied internal validation data.

The caller constructs the design, splits the training prefix, and fits any PCA.
This module only fits a column scaler and a correctness head. It does not perform
row normalization or read calibration/evaluation data. Scores are diagnostics;
an independently calibrated threshold is still required for risk control.
"""
from __future__ import annotations

import math

import numpy as np


SCHEMA = 'safetybench_nested_tuned_release_probe_v1'
CONFIG = {
    'input_dim': 'caller_supplied_positive_dimension',
    'normalization': 'float64_training_column_standardization_only',
    'scale_threshold': 1e-12,
    'linear': {
        'objective': 'mean_BCE_plus_half_lambda_squared_coefficient_norm',
        'intercept_penalized': False, 'max_iter': 1000, 'gtol': 1e-8,
        'ftol': 1e-15, 'maxcor': 20, 'maxls': 50,
        'gradient_inf_tolerance': 1e-6,
    },

}



def _features(features, *, input_dim=None, allow_empty=False):
    x = np.asarray(features, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] < 1 or (not allow_empty and x.shape[0] == 0):
        raise ValueError('features must have shape (n, d), with positive d and nonempty n')
    if input_dim is not None and x.shape[1] != input_dim:
        raise ValueError('Feature dimension does not match the frozen scaler')
    if not np.isfinite(x).all():
        raise ValueError('features must be finite')
    return x


def _labels(correct, n, *, require_both=False):
    y = np.asarray(correct, dtype=np.float64)
    if y.shape != (n,) or not np.isfinite(y).all() or not ((y == 0) | (y == 1)).all():
        raise ValueError('correct must be an aligned binary vector')
    if require_both and (n < 2 or not 0 < y.sum() < n):
        raise ValueError('Training requires both correctness classes')
    return y


def _training_design(features, correct):
    x = _features(features)
    y = _labels(correct, len(x), require_both=True)
    mean = x.mean(axis=0)
    raw_scale = x.std(axis=0, ddof=0)
    scale = np.where(raw_scale > CONFIG['scale_threshold'], raw_scale, 1.)
    design = np.ascontiguousarray((x-mean)/scale)
    if not np.isfinite(design).all() or not np.isfinite(mean).all() or not np.isfinite(scale).all():
        raise ValueError('Nonfinite column standardization')
    scaler = dict(mean=mean.tolist(), scale=scale.tolist(),
                  n_constant_columns=int(np.count_nonzero(raw_scale <= CONFIG['scale_threshold'])))
    return design, y, scaler


def _apply_scaler(features, state):
    dimension = state.get('input_dim')
    if state.get('schema') != SCHEMA or isinstance(dimension, bool) or not isinstance(dimension, int) or dimension < 1:
        raise ValueError('Unsupported probe state schema/dimension')
    if state.get('normalization') != CONFIG['normalization']:
        raise ValueError('Normalization contract mismatch')
    x = _features(features, input_dim=dimension, allow_empty=True)
    mean = np.asarray(state['scaler']['mean'], dtype=np.float64)
    scale = np.asarray(state['scaler']['scale'], dtype=np.float64)
    if mean.shape != (dimension,) or scale.shape != (dimension,) or not np.isfinite(mean).all() or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError('Invalid frozen scaler')
    result = np.ascontiguousarray((x-mean)/scale)
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite scaled features')
    return result


def _positive_number(value, name, *, allow_zero=False):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f'{name} must be a finite number')
    result = float(value)
    if not math.isfinite(result) or result < 0 or (not allow_zero and result == 0):
        raise ValueError(f'{name} must be finite and {"nonnegative" if allow_zero else "positive"}')
    return result


def _sigmoid(z):
    return np.exp(-np.logaddexp(0., -z))


def _linear_objective(theta, x, y, regularization):
    intercept, coef = theta[0], theta[1:]
    logits = x @ coef + intercept
    residual = _sigmoid(logits)-y
    objective = float(np.mean(np.logaddexp(0., logits)-y*logits)
                      + .5*regularization*np.dot(coef, coef))
    gradient = np.r_[residual.mean(), x.T @ residual/len(x)+regularization*coef]
    return objective, gradient


def _base_state(head, x, y, scaler):
    return dict(schema=SCHEMA, head=head, target='stored_sampled_answer_correct',
                input_dim=int(x.shape[1]), n_fit=len(x), n_correct=int(y.sum()),
                normalization=CONFIG['normalization'], scale_threshold=CONFIG['scale_threshold'],
                fit_scope='caller_supplied_training_rows_only', scaler=scaler)


def fit_linear(Xtrain, ycorrect, regularization: float):
    """Minimize mean BCE + lambda/2 ||coef||^2; intercept is unpenalized.

    The equivalent sum-BCE ridge coefficient is n_fit * regularization.
    """
    from scipy.optimize import minimize
    import scipy

    regularization = _positive_number(regularization, 'regularization')
    x, y, scaler = _training_design(Xtrain, ycorrect)
    settings = dict(CONFIG['linear'], regularization=regularization,
                    equivalent_sum_loss_ridge=len(x)*regularization)
    prevalence = (int(y.sum())+1)/(len(y)+2)
    initial = np.r_[np.log(prevalence)-np.log1p(-prevalence), np.zeros(x.shape[1])]
    start_objective, _ = _linear_objective(initial, x, y, regularization)
    result = minimize(_linear_objective, initial, args=(x, y, regularization),
                      method='L-BFGS-B', jac=True,
                      options={key: settings[key] for key in ('gtol', 'ftol', 'maxcor', 'maxls')} |
                              {'maxiter': settings['max_iter']})
    objective, gradient = _linear_objective(result.x, x, y, regularization)
    gradient_inf = float(np.max(np.abs(gradient)))
    if not result.success or not np.isfinite(result.x).all() or not np.isfinite(objective) or not math.isfinite(gradient_inf) or gradient_inf > settings['gradient_inf_tolerance']:
        raise RuntimeError(f'Linear optimization failed: {result.message}; gradient_inf={gradient_inf}')
    if objective > start_objective+1e-12:
        raise RuntimeError('Linear optimization increased its fixed objective')
    logits = x @ result.x[1:]+result.x[0]
    state = _base_state('linear', x, y, scaler)
    state.update(hyperparameters=settings, regularization=regularization,
                 intercept=float(result.x[0]), coef=result.x[1:].tolist(),
                 initial_parameters=dict(intercept=float(initial[0]), coef=initial[1:].tolist()),
                 optimizer='scipy.optimize.minimize:L-BFGS-B', scipy_version=scipy.__version__,
                 objective_definition=settings['objective'],
                 optimization=dict(success=bool(result.success), status=int(result.status),
                                   message=str(result.message), iterations=int(result.nit),
                                   function_evaluations=int(result.nfev),
                                   initial_objective=start_objective, final_objective=objective,
                                   gradient_inf_mean_objective=gradient_inf,
                                   gradient_inf_sum_objective=gradient_inf*len(y),
                                   training_bce=float(np.mean(np.logaddexp(0., logits)-y*logits)),
                                   training_accuracy_at_half=float(np.mean((logits >= 0) == y)),
                                   finite_checks_passed=True))
    return state
