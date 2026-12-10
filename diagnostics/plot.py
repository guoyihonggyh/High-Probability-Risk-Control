"""Plot the CSV curves written by diagnostics.bootstrap."""

import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd


def plot_curve(data, column, label, destination, *, log_scale=False):
    fig, ax = plt.subplots(figsize=(5.4, 3.4), layout="constrained")
    ax.plot(data["t"], data[column], color="#256096", marker=".", linewidth=1.4)
    ax.fill_between(
        data["t"], data["ci_low"], data["ci_high"], color="#256096", alpha=0.16
    )
    ax.set(xlabel="Calibration observations", ylabel=label)
    if log_scale:
        ax.set_xscale("log")
        ax.set_yscale("log")
    else:
        ax.axhline(1, color="#555555", linestyle="--", linewidth=1)
    fig.savefig(destination)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="variance.csv or expansion.csv")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(args.csv)
    if "mean_variance_ratio" in data:
        plot_curve(
            data,
            "mean_variance_ratio",
            "Bootstrap / sampling variance",
            args.output / "variance.pdf",
        )
    else:
        for metric, label in {
            "scaled_remainder": "Scaled squared remainder",
            "relative_covariance_error": "Relative covariance error (Frobenius norm)",
            "score_mse": "Mean squared score error",
        }.items():
            plot_curve(
                data.loc[data["metric"] == metric],
                "mean",
                label,
                args.output / f"{metric}.pdf",
                log_scale=True,
            )


if __name__ == "__main__":
    main()
