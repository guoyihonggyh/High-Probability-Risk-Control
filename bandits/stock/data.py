"""Prepare and validate the aligned daily ETF context, reward, and risk matrices."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SYMBOLS = ["SPY", "QQQ", "IWM", "TLT", "GLD", "EEM"]
FEATURES = [
    "ret_5d",
    "ret_20d",
    "ret_60d",
    "vol_20d",
    "vol_60d",
    "ma_ratio_20",
    "ma_ratio_60",
    "volume_z_20",
]
CONTEXT_COLUMNS = [f"{symbol}_{feature}" for symbol in SYMBOLS for feature in FEATURES]


def prepare_matrices(prices):
    """Build features at close t and outcomes from the close at t+1."""
    blocks, returns = [], {}
    for symbol in SYMBOLS:
        close = prices[symbol]["Close"]
        volume = prices[symbol]["Volume"]
        daily_return = close.pct_change(fill_method=None)
        features = {
            f"{symbol}_ret_{k}d": close.pct_change(k, fill_method=None)
            for k in (5, 20, 60)
        }
        for k in (20, 60):
            features[f"{symbol}_vol_{k}d"] = daily_return.rolling(k).std()
            features[f"{symbol}_ma_ratio_{k}"] = close / close.rolling(k).mean() - 1
        features[f"{symbol}_volume_z_20"] = (volume - volume.rolling(20).mean()) / (
            volume.rolling(20).std() + 1e-8
        )
        blocks.append(pd.DataFrame(features))
        returns[symbol] = daily_return.shift(-1)
    combined = pd.concat(
        [*blocks, pd.DataFrame(returns)], axis=1, join="inner"
    ).dropna()
    if combined.empty:
        raise ValueError(
            "No complete observations. Supply aligned daily prices covering at least 62 trading days."
        )
    context = combined[CONTEXT_COLUMNS].copy()
    rewards = combined[SYMBOLS].copy()
    downside = np.maximum(0.0, -rewards.to_numpy())
    risk = np.zeros_like(downside)
    rows = np.flatnonzero(downside.max(axis=1) > 0)
    risk[rows, downside[rows].argmax(axis=1)] = 1.0
    risks = pd.DataFrame(risk, index=context.index, columns=SYMBOLS)
    return context, rewards, risks


def load_matrices(directory):
    frames = [
        pd.read_csv(directory / f"{name}.csv", index_col="Date")
        for name in ("context", "reward_matrix", "risk_matrix")
    ]
    context, reward, risk = frames
    if (
        context.empty
        or not context.index.is_unique
        or not context.index.is_monotonic_increasing
    ):
        raise ValueError("Dates must be nonempty, unique, and increasing.")
    if not all(context.index.equals(frame.index) for frame in frames):
        raise ValueError("CSV dates and their order must match across all three files.")
    for frame, columns in zip(frames, (CONTEXT_COLUMNS, SYMBOLS, SYMBOLS)):
        if list(frame.columns) != columns:
            raise ValueError(f"Expected columns in this order: {columns}")
    arrays = [frame.to_numpy(dtype=np.float64) for frame in frames]
    if not all(np.isfinite(array).all() for array in arrays):
        raise ValueError("Input matrices must contain finite numeric values.")
    if not np.isin(arrays[2], (0, 1)).all() or (arrays[2].sum(axis=1) > 1).any():
        raise ValueError("Every day must have at most one risky ETF, encoded as 1.")
    return arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start", default="2015-01-01")
    parser.add_argument("--end", default="2025-12-31", help="Exclusive end date.")
    parser.add_argument(
        "--prices-dir",
        type=Path,
        help="Read SYMBOL.csv with Date, Close (adjusted), and Volume for each ETF.",
    )
    args = parser.parse_args()
    if pd.Timestamp(args.start) >= pd.Timestamp(args.end):
        parser.error("--start must be earlier than the exclusive --end date.")
    if args.prices_dir:
        prices = {
            s: pd.read_csv(
                args.prices_dir / f"{s}.csv", parse_dates=["Date"], index_col="Date"
            )
            for s in SYMBOLS
        }
        for symbol, frame in prices.items():
            if "Adj Close" in frame:
                frame["Close"] = frame["Adj Close"]
            missing = {"Close", "Volume"} - set(frame.columns)
            if missing:
                parser.error(
                    f"{symbol}.csv is missing required columns: {sorted(missing)}"
                )
            if not frame.index.is_unique:
                parser.error(f"{symbol}.csv contains duplicate dates.")
        prices = {
            s: f.loc[(f.index >= args.start) & (f.index < args.end)].sort_index()
            for s, f in prices.items()
        }
    else:
        import yfinance as yf

        # Serial downloads avoid lock contention in yfinance's shared SQLite cache.
        prices = yf.download(
            SYMBOLS,
            start=args.start,
            end=args.end,
            auto_adjust=True,
            progress=False,
            group_by="ticker",
            threads=False,
            timeout=20,
        )
        available = set(prices.columns.get_level_values(0))
        missing = [
            s
            for s in SYMBOLS
            if s not in available
            or prices[s].reindex(columns=["Close", "Volume"]).dropna().empty
        ]
        if missing:
            parser.error(
                f"Yahoo returned no complete daily prices for {', '.join(missing)}. "
                "Check the date range and network access, or pass --prices-dir DIR "
                "with one dated CSV per ticker containing adjusted close and volume."
            )
    frames = prepare_matrices(prices)
    args.output.mkdir(parents=True, exist_ok=True)
    for frame, name in zip(frames, ("context", "reward_matrix", "risk_matrix")):
        frame.to_csv(args.output / f"{name}.csv", index_label="Date")
    load_matrices(args.output)
    print(f"Wrote {len(frames[0])} dates and {len(SYMBOLS)} actions to {args.output}")


if __name__ == "__main__":
    main()
