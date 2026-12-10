"""Compare paired point estimates for the deployed RCL-E policy across seed trajectories."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Directory of breast RCL-E seed trajectories.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--reference",
        choices=["sampled", "expected"],
        default="sampled",
        help="Held-out action-sampled or action-averaged FNR, shared by both estimates.",
    )
    args = parser.parse_args()
    reference_column = "soft_FNR" if args.reference == "expected" else "sampled_FNR"
    paths = sorted(args.input.rglob("seed_*_all_rounds.csv"))
    if not paths:
        parser.error("No seed trajectories found.")
    rows = []
    seeds = set()
    for p in paths:
        seed = int(p.name.split("_")[1])
        if seed in seeds:
            parser.error(f"Duplicate seed {seed}. Supply one method's trajectories.")
        seeds.add(seed)
        summary_path = p.with_name(p.name.replace("_all_rounds.csv", "_final.csv"))
        if pd.read_csv(summary_path)["controller"].item() != "none":
            parser.error("This comparison requires RCL-E trajectories.")
        df = pd.read_csv(p)
        for _, row in df.loc[df["round"] > 1].iterrows():
            for estimator, column in (
                ("Sinkhorn", "fnr_estimated"),
                ("SNIPS", "snips_fnr_estimated"),
            ):
                error = row[column] - row[reference_column]
                rows.append(
                    (int(row["round"]), estimator, row[column], error, abs(error))
                )
    if not rows:
        parser.error("Calibration starts at round 2. Supply longer trajectories.")
    values = pd.DataFrame(
        rows, columns=["round", "estimator", "estimate", "error", "abs_error"]
    )
    counts = values.groupby(["round", "estimator"]).size()
    if (
        not (counts == len(seeds)).all()
        or not np.isfinite(values[["estimate", "error"]]).all().all()
    ):
        parser.error("All seeds must have finite estimates and cover the same rounds.")
    stats = values.groupby(["round", "estimator"]).agg(
        seeds=("estimate", "size"),
        estimate_mean=("estimate", "mean"),
        estimate_variance=("estimate", "var"),
        mean_signed_error=("error", "mean"),
        mean_absolute_error=("abs_error", "mean"),
        absolute_error_sd=("abs_error", "std"),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    stats.to_csv(args.output)


if __name__ == "__main__":
    main()
