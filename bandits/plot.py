"""Plot risk, reward, and risk-target satisfaction from per-method round summaries."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--series",
        nargs=2,
        action="append",
        metavar=("METHOD", "CSV"),
        required=True,
        help="A display label and a CSV from summarize.py. Repeat for each method.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--risk-target", type=float, required=True)
    parser.add_argument("--from-round", type=int, default=1)
    args = parser.parse_args()
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), constrained_layout=True)
    for label, path in args.series:
        df = pd.read_csv(path)
        df = df[df["round"] >= args.from_round]
        if df.empty:
            parser.error(f"No rounds at or after {args.from_round} in {path}")
        x = df["round"].to_numpy()
        for ax, metric in zip(axes, ("risk", "reward")):
            (line,) = ax.plot(x, df[f"{metric}_mean"], marker=".", label=label)
            ax.fill_between(
                x,
                df[f"{metric}_ci_low"].to_numpy(),
                df[f"{metric}_ci_high"].to_numpy(),
                color=line.get_color(),
                alpha=0.15,
            )
        axes[-1].plot(x, df["satisfaction_rate"], marker=".", label=label)
    axes[0].axhline(args.risk_target, color="black", linestyle="--", linewidth=1)
    for ax, title in zip(
        axes, ("Mean risk", "Mean reward", "Fraction meeting risk target")
    ):
        ax.set_xlabel("Collection round")
        ax.set_ylabel(title)
    axes[-1].set_ylim(-0.02, 1.02)
    axes[0].legend(frameon=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
