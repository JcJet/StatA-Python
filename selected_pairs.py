SELECTED_COINS = frozenset({
    "ADA", "BCH", "BSV", "BTC", "EOS", "ETC", "ETH", "LEO", "LINK",
    "LTC", "NEO", "QTUM", "TRX", "USDT", "XLM", "XMR", "XRP",
})


def construct_selected_pairs(exchange_pairs):
    selected = []
    for pair in exchange_pairs:
        base, _, quote = pair.partition("/")
        if base != quote and base in SELECTED_COINS and quote in SELECTED_COINS:
            selected.append(pair)
    return selected
