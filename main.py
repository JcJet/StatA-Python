import argparse
from math import isfinite
from pprint import pprint

import ccxt

from arbitrage_strategy import (
    DEFAULT_HISTORY_BARS,
    DEFAULT_PAIR,
    DEFAULT_SPREAD_MA,
    DEFAULT_STATIONARITY,
    DEFAULT_TIMEFRAME,
    analyze_market_pair,
    strategy_chart,
)
from market_data import binance_spot


def main(argv=None):
    parser = argparse.ArgumentParser(description="Analyze a pair of Binance spot instruments.")
    parser.add_argument("first", nargs="?", default=DEFAULT_PAIR[0])
    parser.add_argument("second", nargs="?", default=DEFAULT_PAIR[1])
    parser.add_argument("--timeframe", default=DEFAULT_TIMEFRAME)
    parser.add_argument("--history-bars", type=int, default=DEFAULT_HISTORY_BARS)
    parser.add_argument("--adf-bars", type=int, help="ADF window (defaults to --history-bars)")
    parser.add_argument("--spread-ma", type=int, default=DEFAULT_SPREAD_MA)
    parser.add_argument("--minimum-stationarity", type=float, default=DEFAULT_STATIONARITY)
    parser.add_argument("--chart", action="store_true", help="open a Plotly chart in the browser")
    args = parser.parse_args(argv)
    adf_bars = args.history_bars if args.adf_bars is None else args.adf_bars
    if not 4 <= adf_bars <= args.history_bars:
        parser.error("--adf-bars must be between 4 and --history-bars")
    if not 2 <= args.spread_ma <= args.history_bars:
        parser.error("--spread-ma must be between 2 and --history-bars")
    if not 0 <= args.minimum_stationarity <= 1:
        parser.error("--minimum-stationarity must be between 0 and 1")

    try:
        analysis = analyze_market_pair(
            binance_spot(), args.first, args.second, args.timeframe, args.history_bars,
            adf_bars=adf_bars, spread_ma=args.spread_ma,
            minimum_stationarity=args.minimum_stationarity,
        )
    except (ccxt.BaseError, ValueError) as error:
        parser.exit(1, f"Analysis failed: {error}\n")

    print(f"{args.first} + {args.second}")
    print(f"Last common candle (UTC open): {analysis.timestamp.isoformat()}")
    print(f"Aligned closes: {len(analysis.data)}")
    print(f"Hedge ratio: {analysis.hedge_ratio:.6g}")
    score = analysis.adf_score
    print(f"ADF score: {score:.6g}" if isfinite(score) else "ADF score: unavailable")
    pprint(analysis.signal, sort_dicts=False)
    if args.chart:
        strategy_chart(analysis, args.first, args.second, adf_bars=adf_bars).show(renderer="browser")


if __name__ == "__main__":
    main()
