import argparse
import csv
import sys
from functools import cache
from itertools import chain, permutations
from math import isfinite
from pathlib import Path
from random import sample
from tempfile import NamedTemporaryFile

import ccxt

from arbitrage_strategy import DEFAULT_HISTORY_BARS, DEFAULT_SPREAD_MA, DEFAULT_TIMEFRAME, analyze_pair
from market_data import binance_spot, history_bounds, load_closes
from selected_pairs import construct_selected_pairs


def random_pairs(symbols):
    size = len(symbols)
    for index in sample(range(size * (size - 1)), size):
        first, second = divmod(index, size - 1)
        if second >= first:
            second += 1
        yield symbols[first], symbols[second]


def scan_pairs(exchange, mode, timeframe, history_bars, adf_bars):
    markets = exchange.load_markets()
    symbols = [symbol for symbol, market in markets.items() if market["spot"] and market["active"]]
    if mode == "selected":
        symbols = construct_selected_pairs(symbols)
    if len(symbols) < 2:
        raise ValueError("the scan needs at least two active spot instruments")
    bounds = history_bounds(exchange, timeframe, history_bars)
    pairs = random_pairs(symbols) if mode == "random" else permutations(symbols, 2)

    @cache
    def closes(symbol):
        return load_closes(exchange, symbol, timeframe, bounds)

    for first, second in pairs:
        try:
            analysis = analyze_pair(closes(first), closes(second), adf_bars=adf_bars)
        except ValueError as error:
            print(f"Skipped {first} + {second}: {error}", file=sys.stderr)
            continue
        result = analysis.signal
        yield {
            "Sec1": first,
            "Sec2": second,
            "Candle open (UTC)": analysis.timestamp.isoformat(),
            "Aligned closes": len(analysis.data),
            "ADF score": analysis.adf_score if isfinite(analysis.adf_score) else None,
            "Cointegration": result["Cointegration"],
            "Std crossed": result["Std crossed"],
            "Std2 crossed": result["Std2 crossed"],
            "Signal Now": result["Signal"],
        }


def write_scores(rows, output):
    rows = iter(rows)
    first = next(rows, None)
    if first is None:
        raise ValueError("no pairs had enough usable data")

    stream = NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=output.parent, delete=False
    )
    temporary = Path(stream.name)
    try:
        with stream:
            writer = csv.DictWriter(stream, fieldnames=list(first))
            writer.writeheader()
            for count, row in enumerate(chain((first,), rows), start=1):
                writer.writerow(row)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    return count


def main(argv=None):
    parser = argparse.ArgumentParser(description="Scan Binance spot pairs and write results to CSV.")
    parser.add_argument("--mode", choices=["selected", "random", "all"], default="selected")
    parser.add_argument("--timeframe", default=DEFAULT_TIMEFRAME)
    parser.add_argument("--history-bars", type=int, default=DEFAULT_HISTORY_BARS)
    parser.add_argument("--adf-bars", type=int, help="ADF window (defaults to --history-bars)")
    parser.add_argument("--output", type=Path, default=Path("scoring_table.csv"))
    args = parser.parse_args(argv)
    adf_bars = args.history_bars if args.adf_bars is None else args.adf_bars
    if args.history_bars < DEFAULT_SPREAD_MA:
        parser.error(f"--history-bars must be at least {DEFAULT_SPREAD_MA}")
    if not 4 <= adf_bars <= args.history_bars:
        parser.error("--adf-bars must be between 4 and --history-bars")
    try:
        rows = scan_pairs(binance_spot(), args.mode, args.timeframe, args.history_bars, adf_bars)
        count = write_scores(rows, args.output)
    except (ccxt.BaseError, OSError, ValueError) as error:
        parser.exit(1, f"Scan failed: {error}\n")
    print(f"Saved {count} pairs to {args.output}")


if __name__ == "__main__":
    main()
