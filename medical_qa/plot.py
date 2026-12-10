"""Plot the three Medical QA panels from the calibration summary."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


STYLES = {
    "gCRC": ("#d62728", "o"),
    "LTT": ("#2ca02c", "^"),
    "Monotonized CRC": ("#ff7f0e", "s"),
    "RCL-HP": ("#1f77b4", "D"),
}
PANELS = (
    ("risk", "mean_risk", "Held-out Risk (FDP)"),
    ("recall", "mean_recall", "Recall"),
    ("satisfaction", "satisfaction_rate", "Held-out Risk Satisfaction"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.summary.open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    args.output.mkdir(parents=True, exist_ok=True)
    for filename, metric, label in PANELS:
        fig, ax = plt.subplots(figsize=(4.2, 2.84))
        for method, (color, marker) in STYLES.items():
            selected = sorted((r for r in rows if r["method"] == method), key=lambda r: float(r["alpha"]))
            ax.plot([float(r["alpha"]) for r in selected], [float(r[metric]) for r in selected],
                    color=color, marker=marker, lw=1.35, ms=3.1, label=method)
        ax.set(xlabel=r"Target Risk $\alpha$", ylabel=label, xlim=(0, .1035))
        if filename == "risk":
            ax.set_ylim(0, .104)
            ax.plot([0, .1035], [0, .1035], "--", color="#555555", lw=1, label=r"Target Risk $\alpha$")
        else:
            ax.set_ylim(-.02, 1.05)
        if filename == "satisfaction":
            ax.axhline(.8, linestyle="--", color="#555555", lw=1)
            ax.text(.1, .815, "Reference = 0.8", ha="right", va="bottom", fontsize=7)
        ax.grid(alpha=.3)
        ax.legend(loc="lower right", fontsize=7)
        fig.tight_layout()
        fig.savefig(args.output / f"medical_qa_{filename}.pdf")
        plt.close(fig)


if __name__ == "__main__":
    main()
