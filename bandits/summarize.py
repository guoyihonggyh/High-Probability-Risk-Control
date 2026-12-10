"""Aggregate one method's independent seed trajectories by original round."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["breast", "stock"])
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="One method's directory, including seed subfolders.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--breast-metric", choices=["sampled", "expected"], default="sampled"
    )
    args = parser.parse_args()
    paths = sorted(args.input.rglob("seed_*_all_rounds.csv"))
    if not paths:
        parser.error("No per-seed round CSVs found.")
    if args.dataset == "stock":
        risk, reward, target = "test_expected_risk", "test_expected_reward", 0.1
    elif args.breast_metric == "expected":
        risk, reward, target = "soft_FNR", "expected_reward", 0.04
    else:
        risk, reward, target = "sampled_FNR", "sampled_ACC", 0.04
    seeds, trajectories, rounds = set(), [], None
    for path in paths:
        seed = int(path.name.split("_")[1])
        if seed in seeds:
            parser.error(
                f"Duplicate seed {seed}. Aggregate a single dataset and method."
            )
        seeds.add(seed)
        columns = {"round", risk, reward, "risk_upper_bound"}
        df = pd.read_csv(path, usecols=lambda key: key in columns).rename(
            columns={risk: "risk", reward: "reward"}
        )
        if list(df["round"]) != list(range(1, len(df) + 1)) or len(df) == 0:
            parser.error(f"Expected consecutive rounds starting at 1 in {path.name}.")
        if rounds is not None and len(df) != rounds:
            parser.error("All seeds must cover the same rounds.")
        if not np.isfinite(df[["risk", "reward"]].to_numpy()).all():
            parser.error(f"Non-finite held-out risk or reward in {path.name}.")
        rounds = len(df)
        df["satisfied"] = df["risk"] <= target
        if "risk_upper_bound" in df:
            df["bound_covers_risk"] = (df["risk"] <= df["risk_upper_bound"]).where(
                df["risk_upper_bound"].notna()
            )
        trajectories.append(df)
    by_round = pd.concat(trajectories).groupby("round")
    stats = by_round.agg(
        seeds=("risk", "size"),
        risk_mean=("risk", "mean"),
        risk_sd=("risk", "std"),
        reward_mean=("reward", "mean"),
        reward_sd=("reward", "std"),
        satisfaction_rate=("satisfied", "mean"),
    )
    if "bound_covers_risk" in by_round.obj:
        stats["bound_seeds"] = by_round["bound_covers_risk"].count()
        stats["bound_coverage"] = by_round["bound_covers_risk"].mean()
    for metric in ("risk", "reward"):
        radius = 1.96 * stats[f"{metric}_sd"] / np.sqrt(stats["seeds"])
        stats[f"{metric}_ci_low"] = stats[f"{metric}_mean"] - radius
        stats[f"{metric}_ci_high"] = stats[f"{metric}_mean"] + radius
    args.output.parent.mkdir(parents=True, exist_ok=True)
    stats.to_csv(args.output)


if __name__ == "__main__":
    main()
