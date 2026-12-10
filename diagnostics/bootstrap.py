"""Run the controlled bootstrap experiments and write the diagnostic curves."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import expansion, variance


def expansion_summary(draws):
    sizes = draws["n_real"]
    reference = draws["Vlimit"]
    values = {
        "scaled_remainder": (sizes + 1) * (draws["remainder"] ** 2).sum(axis=-1),
        "relative_covariance_error": np.linalg.norm(
            draws["bracket"] - reference, axis=(-2, -1)
        )
        / np.linalg.norm(reference),
        "score_mse": draws["score_mse"].sum(axis=-1),
    }
    rows = []
    for metric, observations in values.items():
        mean = observations.mean(axis=0)
        se = observations.std(axis=0, ddof=1) / np.sqrt(len(observations))
        rows.extend(
            dict(
                t=int(t),
                metric=metric,
                mean=m,
                mcse=s,
                ci_low=max(0, m - 1.96 * s),
                ci_high=m + 1.96 * s,
            )
            for t, m, s in zip(sizes, mean, se)
        )
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=["variance", "expansion"])
    parser.add_argument("--histories", type=int, default=3000)
    parser.add_argument("--max-t", type=int, help="Largest checkpoint to include")
    parser.add_argument(
        "--seed", type=int, help="Override the experiment's random seed"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.histories < 2:
        parser.error("--histories must be at least two to estimate sampling variance")
    variance_run = args.experiment == "variance"
    if variance_run:
        grid = list(range(100, 2501, 100))
        seed = 202609212122500
        pool = 212
    else:
        grid = sorted(set(range(100, 2001, 100)) | {100 * 4**i for i in range(8)})
        seed = 202609222001007
        pool = 200
    if args.seed is not None:
        seed = args.seed
    if args.max_t is not None:
        if args.max_t not in grid:
            parser.error("--max-t must be a checkpoint in the experiment grid")
        grid = [size for size in grid if size <= args.max_t]
    design = np.loadtxt(
        Path(__file__).with_name("designs") / f"policies_{pool}.csv",
        skiprows=1,
        delimiter=",",
    )
    args.output.mkdir(parents=True, exist_ok=True)
    if variance_run:
        estimates = variance.simulate(grid, args.histories, design, seed)
        curve, candidates = variance.summarize(estimates)
        curve.to_csv(args.output / "variance.csv", index=False)
        candidates.to_csv(args.output / "variance_by_candidate.csv", index=False)
    else:
        estimates = expansion.simulate(grid, args.histories, design, seed)
        expansion_summary(estimates).to_csv(args.output / "expansion.csv", index=False)


if __name__ == "__main__":
    main()
