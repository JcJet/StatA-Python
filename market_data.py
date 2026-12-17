import ccxt
import pandas as pd


def binance_spot():
    return ccxt.binance({
        "enableRateLimit": True,
        "options": {"fetchMarkets": {"types": ["spot"]}},
    })


def history_bounds(exchange, timeframe, bars):
    """Return the inclusive bounds for the opening times of closed candles."""
    if bars < 1:
        raise ValueError("history bars must be positive")
    if exchange.has.get("fetchOHLCV") is not True:
        raise ValueError(f"{exchange.id} does not provide native OHLCV data")
    if timeframe not in exchange.timeframes:
        raise ValueError(f"unsupported timeframe on {exchange.id}: {timeframe}")

    now = exchange.milliseconds()
    if timeframe == "1M":
        month = pd.Timestamp(now, unit="ms", tz="UTC").normalize().replace(day=1)
        first_open = month - pd.DateOffset(months=bars)
        last_open = month - pd.DateOffset(months=1)
        return first_open.value // 10**6, last_open.value // 10**6

    duration = exchange.parse_timeframe(timeframe) * 1000
    return now - (bars + 1) * duration + 1, now - duration


def load_closes(exchange, symbol, timeframe, bounds):
    """Fetch one close per timestamp, advancing past each page."""
    since, last_open = bounds
    closes = {}
    while since <= last_open:
        candles = exchange.fetch_ohlcv(symbol, timeframe, since=since)
        if not candles:
            break
        for timestamp, _, _, _, close, _ in candles:
            if since <= timestamp <= last_open:
                closes[timestamp] = close

        latest = max(candle[0] for candle in candles)
        if latest < since:
            break
        since = latest + 1

    index = pd.to_datetime(list(closes), unit="ms", utc=True)
    return pd.Series(list(closes.values()), index=index, dtype=float).sort_index()
