import csv
import io
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import Search
import main
from arbitrage_strategy import analyze_pair, evaluate_signal, strategy_chart
from market_data import history_bounds, load_closes

HOUR = 3_600_000


def candle(timestamp, close):
    return [timestamp, close, close, close, close, 1]


class SpotExchange:
    id = "test"
    has = {"fetchOHLCV": True}
    timeframes = ("1h", "1M")
    markets = {
        "ETC/USDT": {"spot": True, "active": True},
        "ETH/USDT": {"spot": True, "active": True},
        "BTC/USDT": {"spot": True, "active": False},
    }

    def __init__(self):
        self.requests = []
        noise = np.random.default_rng(42).normal(size=(2, 82))
        trend = np.arange(82)
        self.closes = {
            "ETC/USDT": 100 + trend + noise[0],
            "ETH/USDT": 200 + 2 * trend + noise[1],
        }

    def load_markets(self):
        return self.markets

    def milliseconds(self):
        return 81 * HOUR + 30_000

    def parse_timeframe(self, timeframe):
        return HOUR // 1000

    def fetch_ohlcv(self, symbol, timeframe, *, since):
        self.requests.append((symbol, since))
        return [
            candle(i * HOUR, self.closes[symbol][i])
            for i in range(82)
            if i * HOUR >= since
        ][:30]


class StatATests(unittest.TestCase):
    def test_pagination_deduplicates_and_excludes_the_open_candle(self):
        exchange = SpotExchange()
        with patch.object(exchange, "fetch_ohlcv", side_effect=[
            [candle(HOUR, 10), candle(2 * HOUR, 20), candle(2 * HOUR, 21)],
            [candle(2 * HOUR, 20), candle(3 * HOUR, 30), candle(4 * HOUR, 40)],
        ]) as fetch:
            closes = load_closes(exchange, "ETC/USDT", "1h", (HOUR, 3 * HOUR))
        self.assertEqual(list(closes), [10, 21, 30])
        self.assertEqual([call.kwargs["since"] for call in fetch.call_args_list], [HOUR, 2 * HOUR + 1])

    def test_monthly_bounds_follow_calendar_months(self):
        exchange = SpotExchange()
        with patch.object(exchange, "milliseconds", return_value=1_710_460_800_000):
            start, end = history_bounds(exchange, "1M", 2)
        self.assertEqual(pd.to_datetime(start, unit="ms", utc=True).date().isoformat(), "2024-01-01")
        self.assertEqual(pd.to_datetime(end, unit="ms", utc=True).date().isoformat(), "2024-02-01")

    def test_pair_uses_common_closes_and_an_ols_slope_with_intercept(self):
        first = pd.Series([1, 2, 3, 4], index=[0, 1, 2, 3])
        second = pd.Series([13, 16, 19, 100], index=[1, 2, 3, 4])
        analysis = analyze_pair(first, second, adf_bars=4, spread_ma=2)
        self.assertEqual(list(analysis.data.index), [1, 2, 3])
        self.assertAlmostEqual(analysis.hedge_ratio, 3)
        np.testing.assert_allclose(analysis.data["spread"], [-7, -7, -7])
        self.assertTrue(np.isnan(analysis.adf_score))
        self.assertFalse(analysis.signal["Signal"])

    def test_entry_still_requires_stationarity_and_more_than_two_deviations(self):
        for spread, score, position in [
            (1.5, 0.99, (None, None)), (2, 0.99, (None, None)),
            (2.1, 0.94, (None, None)), (2.1, 0.95, (-2, 2)), (-2.1, 0.95, (2, -2)),
        ]:
            with self.subTest(spread=spread, score=score):
                result = evaluate_signal(spread, 0, 1, score, 0.95)
                self.assertEqual(result["Position"], position)
                self.assertEqual(result["Signal"], position != (None, None))
                self.assertTrue(result["Std crossed"])

    def test_constant_spread_has_no_adf_score_or_signal(self):
        first = pd.Series(np.arange(20, dtype=float))
        analysis = analyze_pair(first, 2 * first + 7, adf_bars=12, spread_ma=5)
        self.assertTrue(np.isnan(analysis.adf_score))
        self.assertFalse(analysis.signal["Signal"])

    def test_constant_first_price_cannot_be_used_to_fit_a_hedge_ratio(self):
        first = pd.Series([0.1] * 100)
        second = pd.Series(np.arange(100, dtype=float))
        with self.assertRaisesRegex(ValueError, "constant closing price"):
            analyze_pair(first, second)

    def test_single_pair_cli_and_plotly_chart(self):
        exchange = SpotExchange()
        stdout = io.StringIO()
        with patch.object(main, "binance_spot", return_value=exchange), redirect_stdout(stdout):
            main.main(["--history-bars", "60", "--adf-bars", "40"])
        self.assertIn("Aligned closes: 60", stdout.getvalue())
        self.assertIn("1970-01-04T08:00:00+00:00", stdout.getvalue())

        first = pd.Series(np.arange(20, dtype=float))
        second = 2 * first + np.random.default_rng(21).normal(size=len(first))
        analysis = analyze_pair(first, second, adf_bars=12, spread_ma=5)
        figure = strategy_chart(analysis, "ETC/USDT", "ETH/USDT", adf_bars=12)
        self.assertEqual(len(figure.data), 10)
        self.assertIn("Spread MA", figure.to_html(include_plotlyjs=False))

    def test_scan_writes_both_directions_and_reuses_history(self):
        exchange = SpotExchange()
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "scores.csv"
            with patch.object(Search, "binance_spot", return_value=exchange), redirect_stdout(io.StringIO()):
                Search.main(["--history-bars", "60", "--adf-bars", "40", "--output", str(output)])
            with output.open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
        self.assertEqual(
            {(row["Sec1"], row["Sec2"]) for row in rows},
            {("ETC/USDT", "ETH/USDT"), ("ETH/USDT", "ETC/USDT")},
        )
        self.assertEqual(Counter(symbol for symbol, _ in exchange.requests), {"ETC/USDT": 3, "ETH/USDT": 3})
        self.assertTrue(all(row["ADF score"] for row in rows))

    def test_failed_scan_preserves_existing_csv(self):
        def interrupted():
            yield {"Sec1": "ETC/USDT"}
            raise RuntimeError("interrupted scan")

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "scores.csv"
            output.write_text("previous scan", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "interrupted scan"):
                Search.write_scores(interrupted(), output)
            self.assertEqual(output.read_text(encoding="utf-8"), "previous scan")
            self.assertEqual(list(Path(directory).iterdir()), [output])
