from dataclasses import dataclass

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller

from market_data import binance_spot, history_bounds, load_closes

DEFAULT_PAIR = ("ETC/USDT", "ETH/USDT")
DEFAULT_TIMEFRAME = "1h"
DEFAULT_HISTORY_BARS = 1000
DEFAULT_ADF_BARS = 1000
DEFAULT_SPREAD_MA = 50
DEFAULT_STATIONARITY = 0.95


@dataclass(frozen=True)
class PairAnalysis:
    data: pd.DataFrame
    hedge_ratio: float
    deviation: float
    adf_score: float
    signal: dict

    @property
    def timestamp(self):
        return self.data.index[-1]


def stationarity_score(values):
    if np.ptp(values) == 0:
        return np.nan
    return 1 - adfuller(values, result_object=True).pvalue


def evaluate_signal(spread, mean, deviation, adf_score, minimum_stationarity):
    distance = spread - mean
    beyond_one = bool(abs(distance) > deviation)
    beyond_two = bool(abs(distance) > 2 * deviation)
    stationary = bool(adf_score >= minimum_stationarity)
    signal = stationary and beyond_two
    position = (None, None)
    if signal:
        position = (-2, 2) if distance > 0 else (2, -2)

    return {
        "Signal": signal,
        "Position": position,
        "Cointegration": stationary,
        "Std crossed": beyond_one,
        "Std2 crossed": beyond_two,
    }


def analyze_pair(
    first, second, *, adf_bars=DEFAULT_ADF_BARS, spread_ma=DEFAULT_SPREAD_MA,
    minimum_stationarity=DEFAULT_STATIONARITY,
):
    if adf_bars < 4:
        raise ValueError("the ADF window needs at least four bars")
    if spread_ma < 2:
        raise ValueError("the spread moving average needs at least two bars")
    if not 0 <= minimum_stationarity <= 1:
        raise ValueError("minimum stationarity must be between 0 and 1")

    data = pd.concat([first.rename("price1"), second.rename("price2")], axis=1, join="inner")
    data = data.loc[np.isfinite(data).all(axis=1)].sort_index()
    if len(data) < spread_ma:
        raise ValueError(f"need at least {spread_ma} aligned closes, got {len(data)}")

    # OLS slope with an intercept, as in the original one-feature regression.
    price1 = data["price1"]
    x = price1 - price1.mean()
    y = data["price2"] - data["price2"].mean()
    if price1.min() == price1.max():
        raise ValueError("the first instrument has a constant closing price")
    hedge_ratio = float(x.dot(y) / x.dot(x))
    data["spread"] = hedge_ratio * price1 - data["price2"]
    spread = data["spread"]
    data["spread_ma"] = spread.rolling(spread_ma).mean()
    deviation = float(spread.std())

    adf_score = np.nan
    if len(spread) >= adf_bars:
        adf_score = stationarity_score(spread.iloc[-adf_bars:].to_numpy())
    signal = evaluate_signal(
        spread.iloc[-1], data["spread_ma"].iloc[-1], deviation, adf_score, minimum_stationarity
    )
    return PairAnalysis(data, hedge_ratio, deviation, adf_score, signal)


def analyze_market_pair(exchange, first, second, timeframe, history_bars, **settings):
    if first == second:
        raise ValueError("choose two different instruments")
    exchange.load_markets()
    bounds = history_bounds(exchange, timeframe, history_bars)
    for symbol in (first, second):
        if symbol not in exchange.markets:
            raise ValueError(f"unknown symbol on {exchange.id}: {symbol}")
    return analyze_pair(
        load_closes(exchange, first, timeframe, bounds),
        load_closes(exchange, second, timeframe, bounds),
        **settings,
    )


def strategy_chart(
    analysis, first, second, *, adf_bars=DEFAULT_ADF_BARS, adf_ma=50,
    bottom_zone=0.25, top_zone=0.75, original_prices=True, secondary_axis=True,
):
    from plotly.subplots import make_subplots

    data = analysis.data
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True,
        specs=[[{"secondary_y": True}], [{"secondary_y": True}]],
    )
    price1 = data["price1"] if original_prices else data["price1"] * analysis.hedge_ratio
    fig.add_scatter(x=data.index, y=price1, name=first, row=1, col=1)
    fig.add_scatter(
        x=data.index, y=data["price2"], name=second, row=1, col=1, secondary_y=secondary_axis
    )
    fig.add_scatter(x=data.index, y=data["spread"], name="Spread", row=2, col=1)
    mean = data["spread_ma"]
    fig.add_scatter(x=data.index, y=mean, name="Spread MA", row=2, col=1)
    for factor, color in [(1, "orange"), (2, "red")]:
        for sign in (-1, 1):
            fig.add_scatter(
                x=data.index, y=mean + sign * factor * analysis.deviation, name=f"{sign * factor:+}σ",
                line={"color": color, "dash": "dot"}, row=2, col=1,
            )
    low, high = data["spread"].min(), data["spread"].max()
    for zone in (bottom_zone, top_zone):
        fig.add_hline(y=low + (high - low) * zone, row=2, col=1, line_dash="dash")
    adf = data["spread"].rolling(adf_bars).apply(stationarity_score, raw=True)
    fig.add_scatter(
        x=data.index, y=adf, name="1 − ADF p-value", visible="legendonly",
        row=2, col=1, secondary_y=True,
    )
    fig.add_scatter(
        x=data.index, y=adf.rolling(adf_ma).mean(), name="ADF score MA", visible="legendonly",
        row=2, col=1, secondary_y=True,
    )
    fig.update_layout(title=f"{first} + {second}")
    return fig


def test_arbitrage(
    SEC1=DEFAULT_PAIR[0],
    SEC2=DEFAULT_PAIR[1],
    EXCHANGE=None,
    TIMEFRAME=DEFAULT_TIMEFRAME,
    HISTORY_BARS=DEFAULT_HISTORY_BARS,
    TESTING_BARS=24 * 7,
    MINIMUM_COINTEGRATION=DEFAULT_STATIONARITY,
    SPREAD_MA_PERIOD=DEFAULT_SPREAD_MA,
    SPREAD_TOP_ZONE=0.75,
    SPREAD_BOTTOM_ZONE=0.25,
    ADF_LAST_CANDLES=DEFAULT_ADF_BARS,
    ADF_MA_PERIOD=50,
    DISPLAY_ORIGINAL_PRICES=True,
    DISPLAY_ON_SECONDARY_AXIS=True,
    DISPLAY_CHART="always",
    MIDDLE_ZONE=0.05,
):
    """Run the original single-pair API. TESTING_BARS and MIDDLE_ZONE were unused."""
    exchange = binance_spot() if EXCHANGE is None else EXCHANGE
    analysis = analyze_market_pair(
        exchange, SEC1, SEC2, TIMEFRAME, HISTORY_BARS, adf_bars=ADF_LAST_CANDLES,
        spread_ma=SPREAD_MA_PERIOD, minimum_stationarity=MINIMUM_COINTEGRATION,
    )
    result = analysis.signal
    if (
        DISPLAY_CHART == "always"
        or (DISPLAY_CHART == "signal" and result["Std crossed"])
        or (DISPLAY_CHART == "cointegration" and result["Cointegration"])
    ):
        strategy_chart(
            analysis, SEC1, SEC2, adf_bars=ADF_LAST_CANDLES, adf_ma=ADF_MA_PERIOD,
            bottom_zone=SPREAD_BOTTOM_ZONE, top_zone=SPREAD_TOP_ZONE,
            original_prices=DISPLAY_ORIGINAL_PRICES, secondary_axis=DISPLAY_ON_SECONDARY_AXIS,
        ).show(renderer="browser")
    return result
