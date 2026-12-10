"""Calibrate and evaluate claim filters on record-disjoint Medical QA holdouts."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import binom

from inputs import load_data


ALPHAS = np.arange(1, 21) / 200.0
METHODS = ("gCRC", "Monotonized CRC", "LTT", "RCL-HP")
N_CAL = 3363


def jitter(scores, rng):
    return [
        np.minimum(1 - rng.uniform(0, 1e-10, size=s.shape), s + rng.uniform(0, 1e-8, size=s.shape))
        for s in scores
    ]


def make_split(rng, size):
    indices = np.arange(size)
    rng.shuffle(indices)
    return indices[:N_CAL], indices[N_CAL:]


def grid(scores):
    values = np.unique(np.concatenate(scores))[::-1] + 1e-10
    values = values[::max(len(values) // 200, 1)]
    if values[0] < 1:
        values = np.r_[1., values]
    return np.r_[1 + 1e-10, values]


def claim_metrics(scores, labels, thresholds):
    """Calculate per-answer FDP (score >= cutoff) and supported recall (score > cutoff)."""
    size = len(thresholds)
    lengths = np.array([len(y) for y in labels], dtype=int)
    answer = np.repeat(np.arange(len(labels)), lengths)
    values = np.concatenate(scores)
    supported = np.concatenate(labels)

    def counts(first_threshold, mask):
        # A claim stays selected at every threshold after its first match.
        indices = answer[mask] * (size + 1) + first_threshold[mask]
        histogram = np.bincount(indices, minlength=len(labels) * (size + 1))
        return histogram.reshape(len(labels), size + 1)[:, :size].cumsum(axis=1)

    first = np.searchsorted(-thresholds, -values, side="left")
    kept = counts(first, slice(None))
    unsupported = counts(first, ~supported)
    loss = np.divide(unsupported, kept, out=np.zeros(kept.shape), where=kept > 0)
    first_strict = np.searchsorted(-thresholds, -values, side="right")
    true_kept = counts(first_strict, supported)
    n_supported = np.bincount(answer[supported], minlength=len(labels))[:, None]
    recall = np.divide(true_kept, n_supported, out=np.zeros(kept.shape), where=n_supported > 0)
    return loss, recall


def prefix(mask):
    failed = np.flatnonzero(~mask)
    return max(0, int(failed[0]) - 1) if len(failed) else len(mask) - 1


def augmented_crc(loss):
    return np.array([np.r_[column, 1.].mean() for column in loss.T])


def hb_pvalue(mean_loss, n, alpha):
    # Match the public LTT implementation's Bentkus fallback at zero loss.
    clipped = np.minimum(mean_loss, alpha)
    bentkus = np.e * binom.cdf(np.ceil(n * mean_loss), n, alpha)
    with np.errstate(invalid="ignore", divide="ignore"):
        kl = clipped * np.log(clipped / alpha) + (1 - clipped) * np.log((1 - clipped) / (1 - alpha))
    return np.fmin(bentkus, np.exp(-n * kl))


def bootstrap_bound(loss, mean, trial, n_draws):
    centered = loss - mean
    covariance = centered.T @ centered / len(loss) ** 2
    eigenvalues, vectors = np.linalg.eigh((covariance + covariance.T) / 2)
    if eigenvalues[0] < -max(1e-14, 1e-8 * eigenvalues[-1]):
        raise ValueError("Estimated covariance is not positive semidefinite")
    factor = vectors * np.sqrt(np.maximum(eigenvalues, 0))
    rng = np.random.default_rng([2026101504, 0, trial])
    draws = rng.standard_normal((n_draws, len(mean))) @ factor.T
    draws[:, 0] = 0
    margin = np.quantile(draws.max(axis=1), .8, method="higher")
    upper = np.minimum(1., mean + margin)
    upper[0] = 0.
    return upper


def initialize(directory):
    global LABELS, INITIAL, STEADY
    scores, LABELS = load_data(directory)
    INITIAL = jitter(scores, np.random.default_rng(0))
    rng = np.random.default_rng(1)
    # Preserve the original score tie-breaking state after 25 shuffles.
    for _ in range(25):
        make_split(rng, len(scores))
    STEADY = jitter(scores, rng)


def calibrate(cal, trial, draws):
    labels = [LABELS[i] for i in cal]
    scores = [STEADY[i] for i in cal]
    thresholds = grid(scores)
    loss, _ = claim_metrics(scores, labels, thresholds)
    means = np.array([column.mean() for column in loss.T])
    crc = augmented_crc(loss)
    monotone = augmented_crc(np.maximum.accumulate(loss, axis=1))
    upper = bootstrap_bound(loss, means, trial, draws)

    choices = {}
    for alpha in ALPHAS:
        choices[alpha, "gCRC"] = thresholds[prefix(crc <= alpha)]
        choices[alpha, "LTT"] = thresholds[prefix(hb_pvalue(means, len(cal), alpha) <= .2)]
        choices[alpha, "Monotonized CRC"] = thresholds[prefix(monotone <= alpha)]
        choices[alpha, "RCL-HP"] = thresholds[np.flatnonzero(upper <= alpha)[-1]]

    # The first Monotonized CRC block uses the upstream initial score jitter.
    scores = [INITIAL[i] for i in cal]
    thresholds = grid(scores)
    loss, _ = claim_metrics(scores, labels, thresholds)
    monotone = augmented_crc(np.maximum.accumulate(loss, axis=1))
    choices[ALPHAS[0], "Monotonized CRC"] = thresholds[prefix(monotone <= ALPHAS[0])]
    return choices


def run_trial(job):
    trial, cal, test, draws = job
    choices = calibrate(cal, trial, draws)
    initial_key = (ALPHAS[0], "Monotonized CRC")
    labels = [LABELS[i] for i in test]
    results = []
    for variant, scores in (("steady", STEADY), ("initial", INITIAL)):
        keys = [key for key in choices if (key == initial_key) == (variant == "initial")]
        selected = np.array([choices[key] for key in keys])
        thresholds = np.unique(selected)[::-1]
        loss, recall = claim_metrics([scores[i] for i in test], labels, thresholds)
        for (alpha, method), column in zip(keys, np.searchsorted(-thresholds, -selected)):
            risk = float(loss[:, column].mean())
            results.append(dict(trial=trial, alpha=alpha, method=method,
                                threshold=thresholds[column], risk=risk,
                                recall=float(recall[:, column].mean()), satisfied=int(risk <= alpha)))
    return results


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Directory populated by inputs.py")
    parser.add_argument("--output", type=Path, required=True, help="Destination for the two result tables")
    parser.add_argument("--trials", type=int, default=1000, help="Number of repeated splits")
    parser.add_argument("--draws", type=int, default=2000, help="Gaussian draws per split")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if min(args.trials, args.draws, args.workers) < 1:
        parser.error("Trials, draws, and workers must be positive")

    rng = np.random.default_rng(1)
    jobs = ((trial, *make_split(rng, 4805), args.draws) for trial in range(args.trials))
    if args.workers == 1:
        initialize(args.data)
        rows = [row for job in jobs for row in run_trial(job)]
    else:
        with ProcessPoolExecutor(args.workers, initializer=initialize, initargs=(args.data,)) as pool:
            rows = [row for batch in pool.map(run_trial, jobs, chunksize=2) for row in batch]

    rows.sort(key=lambda row: (row["trial"], row["alpha"], METHODS.index(row["method"])))
    summary = []
    for alpha in ALPHAS:
        for method in METHODS:
            group = [row for row in rows if row["alpha"] == alpha and row["method"] == method]
            summary.append(dict(alpha=alpha, method=method, trials=len(group),
                                mean_risk=np.mean([r["risk"] for r in group]),
                                mean_recall=np.mean([r["recall"] for r in group]),
                                satisfaction_rate=np.mean([r["satisfied"] for r in group])))
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "trials.csv", rows)
    write_csv(args.output / "summary.csv", summary)
    print(f"Wrote {len(rows)} trial results and {len(summary)} summary rows to {args.output}")


if __name__ == "__main__":
    main()
