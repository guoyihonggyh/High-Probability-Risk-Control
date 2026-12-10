#!/usr/bin/env python3
"""Small-n exact decomposition on UCI Breast Cancer.

This experiment compares four weight calculations on the same observation bag:

``p_adaptive -> p_fixed -> p_sinkhorn -> p_K``.

The adaptive oracle uses a deterministic, permutation-invariant ridge outcome
learner so that the counterfactual policy can be refit for every subset prefix.
This is deliberately labelled as a small-n diagnostic rather than as a drop-in
replacement for the order-sensitive neural learner used in the main online
experiment.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from bootstrap_utils import gaussian_multiplier_max_ucb_single
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from permutation_weight import (
    exact_adaptive_ordered_enumeration,
    exact_adaptive_subset_dp,
    exact_fixed_enumeration,
    exact_fixed_subset_dp,
    normalize_weights,
    risk_perturbation_terms,
    sinkhorn_log_domain,
    weighted_risk,
)


LOGGER = logging.getLogger("medical_small_t_exact")


@dataclass(frozen=True)
class RidgePolicyConfig:
    ridge: float = 1.0
    prior_reward: float = 0.5
    behavior_temperature: float = 1.0
    behavior_epsilon: float = 0.1
    behavior_pos_bias: float = 0.0
    target_temperature: float = 1.0
    target_epsilon: float = 0.0


@dataclass(frozen=True)
class LoggedBag:
    X: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    losses: np.ndarray
    source_indices: np.ndarray

    @property
    def n(self) -> int:
        return int(len(self.actions))


def _softmax(scores: np.ndarray, temperature: float) -> np.ndarray:
    if not np.isfinite(temperature) or temperature <= 0.0:
        raise ValueError("temperature must be finite and positive")
    shifted = scores / temperature
    shifted = shifted - np.max(shifted, axis=-1, keepdims=True)
    exp_scores = np.exp(shifted)
    return exp_scores / exp_scores.sum(axis=-1, keepdims=True)


def fit_ridge_outcome_coefficients(
    X: np.ndarray,
    actions: np.ndarray,
    rewards: np.ndarray,
    *,
    ridge: float,
    prior_reward: float,
    num_actions: int = 2,
) -> np.ndarray:
    """Fit deterministic per-action ridge reward models.

    The learner is invariant to the order of its input rows.  A prior reward is
    added back after fitting centered outcomes, so an unseen action has the
    explicit prior instead of an arbitrary zero score.
    """

    X_array = np.asarray(X, dtype=np.float64)
    action_array = np.asarray(actions, dtype=np.int64)
    reward_array = np.asarray(rewards, dtype=np.float64)
    if X_array.ndim != 2:
        raise ValueError("X must be two-dimensional")
    if action_array.shape != (len(X_array),) or reward_array.shape != (len(X_array),):
        raise ValueError("actions and rewards must align with X")
    if ridge <= 0.0 or not np.isfinite(ridge):
        raise ValueError("ridge must be finite and positive")
    if not 0.0 <= prior_reward <= 1.0:
        raise ValueError("prior_reward must lie in [0, 1]")

    coefficients = np.zeros((num_actions, X_array.shape[1] + 1), dtype=np.float64)
    if len(X_array) == 0:
        return coefficients

    design = np.column_stack([np.ones(len(X_array)), X_array])
    penalty = np.eye(design.shape[1], dtype=np.float64) * ridge
    penalty[0, 0] = ridge * 0.1
    for action in range(num_actions):
        mask = action_array == action
        if not np.any(mask):
            continue
        action_design = design[mask]
        centered_reward = reward_array[mask] - prior_reward
        gram = action_design.T @ action_design + penalty
        rhs = action_design.T @ centered_reward
        coefficients[action] = np.linalg.solve(gram, rhs)
    return coefficients


def ridge_action_probabilities(
    X_query: np.ndarray,
    history_X: np.ndarray,
    history_actions: np.ndarray,
    history_rewards: np.ndarray,
    *,
    config: RidgePolicyConfig,
    pos_bias: float,
    temperature: float,
    epsilon: float,
) -> np.ndarray:
    """Evaluate the deterministic ridge bandit policy."""

    query = np.asarray(X_query, dtype=np.float64)
    if query.ndim == 1:
        query = query[None, :]
    coefficients = fit_ridge_outcome_coefficients(
        history_X,
        history_actions,
        history_rewards,
        ridge=config.ridge,
        prior_reward=config.prior_reward,
    )
    query_design = np.column_stack([np.ones(len(query)), query])
    scores = config.prior_reward + query_design @ coefficients.T
    scores[:, 1] += float(pos_bias)
    policy = _softmax(scores, temperature)
    if not 0.0 <= epsilon <= 1.0:
        raise ValueError("epsilon must lie in [0, 1]")
    return (1.0 - epsilon) * policy + epsilon / policy.shape[1]


def _history_from_prefix(
    bag: LoggedBag, prefix: Iterable[int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    indices = np.fromiter(prefix, dtype=np.int64)
    if indices.size == 0:
        return (
            np.empty((0, bag.X.shape[1]), dtype=np.float64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float64),
        )
    return bag.X[indices], bag.actions[indices], bag.rewards[indices]


def transition_probability(
    bag: LoggedBag,
    prefix: Iterable[int],
    item: int,
    *,
    target_bias: float,
    config: RidgePolicyConfig,
) -> float:
    """Probability of an item's logged action after a counterfactual prefix."""

    prefix_tuple = tuple(prefix)
    history_X, history_actions, history_rewards = _history_from_prefix(
        bag, prefix_tuple
    )
    is_target_stage = len(prefix_tuple) == bag.n - 1
    probabilities = ridge_action_probabilities(
        bag.X[item],
        history_X,
        history_actions,
        history_rewards,
        config=config,
        pos_bias=target_bias if is_target_stage else config.behavior_pos_bias,
        temperature=(
            config.target_temperature
            if is_target_stage
            else config.behavior_temperature
        ),
        epsilon=config.target_epsilon if is_target_stage else config.behavior_epsilon,
    )
    return float(probabilities[0, bag.actions[item]])


def build_fixed_policy_matrix(
    bag: LoggedBag,
    *,
    target_bias: float,
    config: RidgePolicyConfig,
) -> np.ndarray:
    """Build J from the policy sequence learned along the observed ordering."""

    J = np.empty((bag.n, bag.n), dtype=np.float64)
    for row in range(bag.n):
        prefix = tuple(range(row))
        history_X, history_actions, history_rewards = _history_from_prefix(bag, prefix)
        is_target_stage = row == bag.n - 1
        probabilities = ridge_action_probabilities(
            bag.X,
            history_X,
            history_actions,
            history_rewards,
            config=config,
            pos_bias=target_bias if is_target_stage else config.behavior_pos_bias,
            temperature=(
                config.target_temperature
                if is_target_stage
                else config.behavior_temperature
            ),
            epsilon=(
                config.target_epsilon if is_target_stage else config.behavior_epsilon
            ),
        )
        J[row] = probabilities[np.arange(bag.n), bag.actions]
    return J


def make_positive_uci_bag(
    *,
    n: int,
    seed: int,
    config: RidgePolicyConfig,
) -> LoggedBag:
    """Generate an observed small-n malignant-context bandit bag.

    The final item is a conservative hypothetical positive test point with
    action 0 and loss B=1.  Historical actions are sampled adaptively from the
    deterministic ridge learner along the observed ordering.
    """

    if n < 2:
        raise ValueError("n must be at least two")
    dataset = load_breast_cancer()
    labels = 1 - dataset.target
    train, remainder = train_test_split(
        np.arange(len(labels)), train_size=0.6, random_state=seed, stratify=labels
    )
    calibration, _ = train_test_split(
        remainder, test_size=0.5, random_state=seed + 1, stratify=labels[remainder]
    )
    scaler = StandardScaler().fit(dataset.data[train])
    candidate_indices = calibration[labels[calibration] == 1]
    candidate_X = scaler.transform(dataset.data[candidate_indices]).astype(np.float32)
    if len(candidate_X) < n:
        raise ValueError(f"only {len(candidate_X)} positive calibration rows available")

    rng = np.random.default_rng(seed + 10_000)
    chosen = rng.choice(len(candidate_X), size=n, replace=False)
    X = np.asarray(candidate_X[chosen], dtype=np.float64)
    source_indices = np.asarray(candidate_indices[chosen], dtype=np.int64)
    actions = np.empty(n, dtype=np.int64)
    rewards = np.empty(n, dtype=np.float64)

    for position in range(n - 1):
        probabilities = ridge_action_probabilities(
            X[position],
            X[:position],
            actions[:position],
            rewards[:position],
            config=config,
            pos_bias=config.behavior_pos_bias,
            temperature=config.behavior_temperature,
            epsilon=config.behavior_epsilon,
        )[0]
        actions[position] = int(rng.choice(2, p=probabilities))
        rewards[position] = float(actions[position] == 1)

    actions[-1] = 0
    rewards[-1] = 0.0
    losses = (actions == 0).astype(np.float64)
    return LoggedBag(
        X=X,
        actions=actions,
        rewards=rewards,
        losses=losses,
        source_indices=source_indices,
    )


def _log_range(values: Sequence[float]) -> float:
    array = np.asarray(values, dtype=np.float64)
    if np.any(array <= 0.0):
        return math.inf
    return float(np.max(np.log(array)) - np.min(np.log(array)))


def _effective_sample_size(weights: Sequence[float]) -> float:
    normalized = normalize_weights(weights)
    return float(1.0 / np.sum(normalized**2))


def _git_commit() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def evaluate_case(
    bag: LoggedBag,
    *,
    seed: int,
    target_bias: float,
    config: RidgePolicyConfig,
    finite_k: int,
    finite_tol: float,
    strict_tol: float,
    sinkhorn_floor: float,
    ordered_crosscheck_max_n: int,
    fixed_enumeration_max_n: int,
) -> tuple[dict[str, object], list[dict[str, object]], dict[str, np.ndarray]]:
    """Evaluate all four weight layers for one seed/n/lambda case."""

    timings: dict[str, float] = {}

    started = time.perf_counter()
    J = build_fixed_policy_matrix(bag, target_bias=target_bias, config=config)
    timings["build_j_seconds"] = time.perf_counter() - started

    started = time.perf_counter()
    p_fixed = exact_fixed_subset_dp(J)
    timings["fixed_subset_dp_seconds"] = time.perf_counter() - started

    fixed_enum_dp_error = np.nan
    timings["fixed_enumeration_seconds"] = np.nan
    if bag.n <= fixed_enumeration_max_n:
        started = time.perf_counter()
        p_fixed_enum = exact_fixed_enumeration(J)
        timings["fixed_enumeration_seconds"] = time.perf_counter() - started
        fixed_enum_dp_error = float(np.max(np.abs(p_fixed_enum - p_fixed)))

    callback = lambda prefix, item: transition_probability(
        bag,
        prefix,
        item,
        target_bias=target_bias,
        config=config,
    )
    started = time.perf_counter()
    p_adaptive = exact_adaptive_subset_dp(bag.n, callback)
    timings["adaptive_subset_dp_seconds"] = time.perf_counter() - started

    adaptive_ordered_error = np.nan
    if bag.n <= ordered_crosscheck_max_n:
        started = time.perf_counter()
        p_adaptive_ordered = exact_adaptive_ordered_enumeration(
            bag.n, lambda prefix, item: callback(prefix, item)
        )
        timings["adaptive_ordered_seconds"] = time.perf_counter() - started
        adaptive_ordered_error = float(np.max(np.abs(p_adaptive - p_adaptive_ordered)))

    row_masses = np.ones(bag.n, dtype=np.float64)
    started = time.perf_counter()
    strict = sinkhorn_log_domain(
        J,
        row_masses=row_masses,
        target_row=-1,
        max_iter=100_000,
        tol=strict_tol,
        eps=sinkhorn_floor,
    )
    timings["sinkhorn_strict_seconds"] = time.perf_counter() - started
    p_sinkhorn = normalize_weights(strict.p)

    started = time.perf_counter()
    finite = sinkhorn_log_domain(
        J,
        row_masses=row_masses,
        target_row=-1,
        max_iter=finite_k,
        tol=finite_tol,
        eps=sinkhorn_floor,
    )
    timings["sinkhorn_finite_seconds"] = time.perf_counter() - started
    p_K = normalize_weights(finite.p)

    layers = {
        "adaptive": p_adaptive,
        "fixed": p_fixed,
        "sinkhorn": p_sinkhorn,
        "K": p_K,
    }
    pairs = [
        ("adaptive", "fixed"),
        ("fixed", "sinkhorn"),
        ("sinkhorn", "K"),
        ("adaptive", "K"),
    ]
    row: dict[str, object] = {
        "seed": seed,
        "n": bag.n,
        "lambda": target_bias,
        "adaptive_scope": "deterministic_permutation_invariant_ridge_learner",
        "fixed_enum_dp_max_abs": fixed_enum_dp_error,
        "adaptive_ordered_dp_max_abs": adaptive_ordered_error,
        "delta_J_target": _log_range(J[-1]),
        "sinkhorn_strict_iterations": strict.iterations,
        "sinkhorn_strict_row_residual": strict.row_residual,
        "sinkhorn_strict_col_residual": strict.col_residual,
        "sinkhorn_strict_converged": strict.converged,
        "sinkhorn_finite_iterations": finite.iterations,
        "sinkhorn_finite_row_residual": finite.row_residual,
        "sinkhorn_finite_col_residual": finite.col_residual,
        "sinkhorn_finite_converged": finite.converged,
        "sinkhorn_floor": sinkhorn_floor,
        "sinkhorn_n_clipped": strict.n_clipped,
        **timings,
    }

    for name, weights in layers.items():
        row[f"risk_{name}"] = weighted_risk(weights, bag.losses)
        row[f"ess_{name}"] = _effective_sample_size(weights)
        row[f"max_weight_{name}"] = float(np.max(weights))
        row[f"delta_{name}"] = _log_range(weights)

    for left, right in pairs:
        perturbation = risk_perturbation_terms(
            layers[left],
            layers[right],
            bag.losses,
            loss_bound=1.0,
        )
        prefix = f"{left}_to_{right}"
        row[f"tv_{prefix}"] = perturbation.total_variation
        row[f"risk_error_{prefix}"] = perturbation.absolute_difference
        row[f"risk_bound_{prefix}"] = perturbation.bound
        row[f"risk_bound_holds_{prefix}"] = perturbation.holds

    row["epsilon_combined_upper"] = (
        float(row["tv_adaptive_to_fixed"])
        + float(row["tv_fixed_to_sinkhorn"])
        + float(row["tv_sinkhorn_to_K"])
    )
    row["tv_triangle_holds"] = bool(
        float(row["tv_adaptive_to_K"]) <= float(row["epsilon_combined_upper"]) + 1e-12
    )

    weight_rows: list[dict[str, object]] = []
    for item in range(bag.n):
        weight_rows.append(
            {
                "seed": seed,
                "n": bag.n,
                "lambda": target_bias,
                "item": item,
                "source_index": int(bag.source_indices[item]),
                "action": int(bag.actions[item]),
                "loss": float(bag.losses[item]),
                "p_adaptive": float(p_adaptive[item]),
                "p_fixed": float(p_fixed[item]),
                "p_sinkhorn": float(p_sinkhorn[item]),
                "p_K": float(p_K[item]),
            }
        )
    arrays = {"J": J, **{f"p_{name}": value for name, value in layers.items()}}
    return row, weight_rows, arrays


def add_downstream_metrics(
    case_rows: list[dict[str, object]],
    arrays_by_lambda: dict[float, dict[str, np.ndarray]],
    losses: np.ndarray,
    *,
    lambdas: Sequence[float],
    alpha: float,
    n_boot: int,
    bootstrap_seed: int,
    risk_target: float,
) -> dict[str, object]:
    """Add per-layer bootstrap UCBs and selected-lambda comparisons."""

    layer_names = ("adaptive", "fixed", "sinkhorn", "K")
    results = {}
    for layer in layer_names:
        matrix = np.stack([arrays_by_lambda[value][f"p_{layer}"] for value in lambdas])
        results[layer] = gaussian_multiplier_max_ucb_single(
            matrix,
            losses,
            n_boot=n_boot,
            alpha=alpha,
            seed=bootstrap_seed,
        )

    selected: dict[str, float] = {}
    for layer, result in results.items():
        feasible = np.asarray(result.ucb) <= risk_target
        selected_index = (
            int(np.flatnonzero(feasible)[0]) if np.any(feasible) else len(lambdas) - 1
        )
        selected[layer] = float(lambdas[selected_index])
        for index, row in enumerate(case_rows):
            row[f"bootstrap_q_star_{layer}"] = result.q_star
            row[f"bootstrap_se_{layer}"] = float(result.standard_error[index])
            row[f"ucb_{layer}"] = float(result.ucb[index])
            row[f"feasible_{layer}"] = bool(feasible[index])
            row[f"selected_lambda_{layer}"] = selected[layer]

    for row in case_rows:
        q_star = float(row["bootstrap_q_star_adaptive"])
        approximation_scale = float(row["tv_adaptive_to_K"])
        row["approximation_over_q_star"] = (
            approximation_scale / q_star if q_star > 0.0 else np.inf
        )
        row["selected_mismatch_fixed"] = selected["fixed"] != selected["adaptive"]
        row["selected_mismatch_sinkhorn"] = selected["sinkhorn"] != selected["adaptive"]
        row["selected_mismatch_K"] = selected["K"] != selected["adaptive"]

    return {
        "selected_lambda_adaptive": selected["adaptive"],
        "selected_lambda_fixed": selected["fixed"],
        "selected_lambda_sinkhorn": selected["sinkhorn"],
        "selected_lambda_K": selected["K"],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Exact-vs-Sinkhorn decomposition on small UCI bags."
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--n-values", type=int, nargs="+", default=[4, 5, 6, 7, 8])
    parser.add_argument(
        "--lambdas", type=float, nargs="+", default=[0.0, 1.0, 2.0, 4.0, 8.0]
    )
    parser.add_argument("--ridge", type=float, default=1.0)
    parser.add_argument("--behavior-epsilon", type=float, default=0.1)
    parser.add_argument("--behavior-temperature", type=float, default=1.0)
    parser.add_argument("--finite-k", type=int, default=1000)
    parser.add_argument("--finite-tol", type=float, default=1e-10)
    # 1e-12 is still two orders tighter than the finite-K diagnostic
    # tolerance while avoiding false non-convergence from the final primal
    # summation rounding at machine precision.
    parser.add_argument("--strict-tol", type=float, default=1e-12)
    parser.add_argument("--sinkhorn-floor", type=float, default=1e-300)
    parser.add_argument("--ordered-crosscheck-max-n", type=int, default=6)
    parser.add_argument(
        "--fixed-enumeration-max-n",
        type=int,
        default=8,
        help=(
            "Run factorial fixed-policy enumeration only through this n; "
            "larger bags still use the exact O(n 2^n) subset DP."
        ),
    )
    parser.add_argument("--risk-target", type=float, default=0.04)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--n-boot", type=int, default=1000)
    return parser.parse_args()


def _validate_args(args: argparse.Namespace) -> None:
    if any(n < 2 or n > 10 for n in args.n_values):
        raise ValueError("n-values must be between 2 and 10 for exact subset DP")
    if len(set(args.n_values)) != len(args.n_values):
        raise ValueError("n-values must be unique")
    if len(set(args.lambdas)) != len(args.lambdas):
        raise ValueError("lambdas must be unique")
    if args.finite_k < 1 or args.n_boot < 1:
        raise ValueError("finite-k and n-boot must be positive")
    if args.fixed_enumeration_max_n < 0:
        raise ValueError("fixed-enumeration-max-n must be nonnegative")


def main() -> int:
    args = parse_args()
    _validate_args(args)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler()],
    )

    config = RidgePolicyConfig(
        ridge=args.ridge,
        behavior_epsilon=args.behavior_epsilon,
        behavior_temperature=args.behavior_temperature,
    )
    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(),
        "python": sys.version,
        "command": sys.argv,
        "arguments": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "ridge_policy": asdict(config),
        "dataset": "sklearn UCI Wisconsin Diagnostic Breast Cancer",
        "adaptive_scope": (
            "deterministic permutation-invariant ridge outcome learner; "
            "this isolates adaptive-to-fixed error and is not the main MLP learner"
        ),
    }
    (args.out_dir / "config.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8"
    )

    summary_rows: list[dict[str, object]] = []
    weight_rows: list[dict[str, object]] = []
    selection_rows: list[dict[str, object]] = []

    for seed in args.seeds:
        for n in args.n_values:
            LOGGER.info("seed=%d n=%d: constructing UCI bag", seed, n)
            bag = make_positive_uci_bag(n=n, seed=seed, config=config)
            rows_for_bag: list[dict[str, object]] = []
            arrays_by_lambda: dict[float, dict[str, np.ndarray]] = {}
            for target_bias in args.lambdas:
                LOGGER.info(
                    "seed=%d n=%d lambda=%.6g: evaluating layers",
                    seed,
                    n,
                    target_bias,
                )
                row, long_rows, arrays = evaluate_case(
                    bag,
                    seed=seed,
                    target_bias=target_bias,
                    config=config,
                    finite_k=args.finite_k,
                    finite_tol=args.finite_tol,
                    strict_tol=args.strict_tol,
                    sinkhorn_floor=args.sinkhorn_floor,
                    ordered_crosscheck_max_n=args.ordered_crosscheck_max_n,
                    fixed_enumeration_max_n=args.fixed_enumeration_max_n,
                )
                rows_for_bag.append(row)
                weight_rows.extend(long_rows)
                arrays_by_lambda[float(target_bias)] = arrays

            selection = add_downstream_metrics(
                rows_for_bag,
                arrays_by_lambda,
                bag.losses,
                lambdas=args.lambdas,
                alpha=args.alpha,
                n_boot=args.n_boot,
                bootstrap_seed=seed * 10_000 + n,
                risk_target=args.risk_target,
            )
            selection_rows.append({"seed": seed, "n": n, **selection})
            summary_rows.extend(rows_for_bag)

            pd.DataFrame(summary_rows).to_csv(args.out_dir / "summary.csv", index=False)
            pd.DataFrame(weight_rows).to_csv(args.out_dir / "weights.csv", index=False)
            pd.DataFrame(selection_rows).to_csv(
                args.out_dir / "selections.csv", index=False
            )

    LOGGER.info(
        "completed %d cases; outputs written to %s",
        len(summary_rows),
        args.out_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
