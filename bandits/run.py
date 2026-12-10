"""Run one sequential breast cancer or ETF experiment."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
BREAST = {
    "rcl-hp": "bootstrap",
    "rcl-e": "none",
    "cpc": "tail_safe",
    "suffix-2": "suffix-2",
    "suffix-3": "suffix-3",
    "ocrc": "ocrc",
    "rolling": "rolling",
    "unweighted": "unweighted",
}


STOCK_EXTRA = ("ucb-hoeffding", "ucb-bernstein", "ltt")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("breast", "stock"))
    parser.add_argument("--method", choices=(*BREAST, *STOCK_EXTRA), default="rcl-hp")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Destination for this dataset and method.",
    )
    parser.add_argument(
        "--data-dir", type=Path, help="Directory containing the stock matrices."
    )
    parser.add_argument(
        "--rounds", type=int, help="Stop after this many rounds for a short run."
    )
    parser.add_argument(
        "--delta",
        type=float,
        default=0.1,
        help="Failure probability for high-probability calibration.",
    )
    parser.add_argument(
        "--legacy-ocrc",
        action="store_true",
        help="Use the archival breast O-CRC provisional-action convention.",
    )
    parser.add_argument(
        "--ltt-test",
        choices=("clt", "hb", "hb-original"),
        help="Stock LTT p-value (default: clt).",
    )
    parser.add_argument(
        "--ltt-correction",
        choices=("fixed-sequence", "bonferroni"),
        help="Stock LTT testing order (default: fixed-sequence).",
    )
    args = parser.parse_args()
    if args.dataset == "breast" and args.method in STOCK_EXTRA:
        parser.error(f"{args.method} is available only for the stock dataset.")
    if args.method != "ltt" and (args.ltt_test or args.ltt_correction):
        parser.error("--ltt-test and --ltt-correction require --method ltt.")
    if args.legacy_ocrc and (args.dataset != "breast" or args.method != "ocrc"):
        parser.error("--legacy-ocrc is available only for breast --method ocrc.")
    if args.dataset == "stock" and args.method.startswith("suffix-"):
        parser.error("Frozen suffix ablations are available for breast only.")
    if args.dataset == "stock" and args.data_dir is None:
        parser.error("stock requires --data-dir")
    if args.dataset == "breast" and args.data_dir is not None:
        parser.error("--data-dir applies only to stock")
    if args.dataset == "breast":
        command = [
            sys.executable,
            str(HERE / "breast" / "opo_medical.py"),
            "--ucb",
            BREAST[args.method],
        ]
    else:
        command = [
            sys.executable,
            str(HERE / "stock" / "experiment.py"),
            "--method",
            args.method,
            "--data-dir",
            str(args.data_dir),
        ]
    command.extend(
        [
            "--out_dir",
            str(args.output),
            "--seed",
            str(args.seed),
            "--ucb_alpha",
            str(args.delta),
        ]
    )
    if args.ltt_test:
        command.extend(["--ltt-test", args.ltt_test])
    if args.ltt_correction:
        command.extend(["--ltt-correction", args.ltt_correction])
    if args.legacy_ocrc:
        command.append("--legacy-ocrc")
    if args.rounds is not None:
        command.extend(["--rounds", str(args.rounds)])
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, (str(HERE.parent), env.get("PYTHONPATH")))
    )
    for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        env.setdefault(variable, "1")
    subprocess.run(command, env=env, check=True)


if __name__ == "__main__":
    main()
