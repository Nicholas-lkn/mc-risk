"""Download daily BTC-USD and ETH-USD closes from Coinbase into data/crypto_prices.csv.

Usage: uv run python scripts/download_crypto.py

Source: the public Coinbase Exchange candles endpoint. It needs no key and
quotes actual trades in US dollars. The current UTC day is still trading, so
the last row is always yesterday (UTC).
"""

from __future__ import annotations

import datetime as dt
import json
import time
import urllib.request
from pathlib import Path

import pandas as pd

from mc_risk.risk.crypto import CRYPTO, candles_to_closes, check_daily

OUT = Path(__file__).resolve().parents[1] / "data" / "crypto_prices.csv"
URL = "https://api.exchange.coinbase.com/products/{}-USD/candles?granularity=86400&start={}&end={}"
START = dt.date(2020, 1, 1)
PAGE_DAYS = 300  # Coinbase returns at most 300 candles per request


def fetch(coin: str, start: dt.date, end: dt.date) -> pd.Series:
    candles: list[list[float]] = []
    while start <= end:
        stop = min(start + dt.timedelta(days=PAGE_DAYS - 1), end)
        url = URL.format(coin, f"{start}T00:00:00Z", f"{stop}T00:00:00Z")
        request = urllib.request.Request(url, headers={"User-Agent": "python-client"})
        with urllib.request.urlopen(request, timeout=30) as response:
            candles += json.load(response)
        start = stop + dt.timedelta(days=1)
        time.sleep(0.2)  # stay well under the public rate limit
    return candles_to_closes(candles)


def main() -> None:
    end = dt.datetime.now(dt.UTC).date() - dt.timedelta(days=1)
    prices = pd.DataFrame({coin: fetch(coin, START, end) for coin in CRYPTO})
    prices = check_daily(prices.loc[str(START) : str(end)])
    if prices.index[-1].date() != end:
        raise SystemExit(f"last complete day is {prices.index[-1].date()}, expected {end}; rerun")
    OUT.parent.mkdir(exist_ok=True)
    prices.to_csv(OUT, index_label="Date")
    print(f"wrote {OUT} {prices.shape}, {prices.index[0].date()} to {end}")


if __name__ == "__main__":
    main()
