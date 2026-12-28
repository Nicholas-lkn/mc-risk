"""BTC and ETH prices: loading, gap checks, 24/7 calendar handling and synthetic data.

Crypto trades every day, so a year has 365 return days rather than about 252.
A price dated D is the last trade before 24:00 UTC on D. That is 19:00 or 20:00
in New York, three to four hours after the stock market closes on the same date.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from mc_risk.risk.data import FX, clean_prices

CRYPTO = ["BTC", "ETH"]
CRYPTO_WEIGHTS = {"BTC": 0.5, "ETH": 0.5}
CRYPTO_DAYS = 365
EQUITY_DAYS = 252


def candles_to_closes(candles: list[list[float]]) -> pd.Series:
    """Daily closes from Coinbase candles ``[time, low, high, open, close, volume]``.

    Coinbase returns the newest candle first and pages may overlap by a day.
    """
    times = pd.to_datetime([int(c[0]) for c in candles], unit="s")
    closes = pd.Series([float(c[4]) for c in candles], index=times).sort_index()
    return closes[~closes.index.duplicated()]


def check_daily(prices: pd.DataFrame) -> pd.DataFrame:
    """Return ``prices`` unchanged, or raise if a calendar day is missing or a price is bad.

    There are no market holidays, so a gap is a data fault. Filling it would
    create a false zero return followed by a two-day return.
    """
    if prices.empty:
        raise ValueError("no crypto prices")
    if prices.index.has_duplicates or not prices.index.is_monotonic_increasing:
        raise ValueError("crypto dates must be unique and increasing")
    missing = pd.date_range(prices.index[0], prices.index[-1], freq="D").difference(prices.index)
    if len(missing):
        raise ValueError(f"{len(missing)} missing crypto days, first {missing[0].date()}")
    if not (np.isfinite(prices.to_numpy()) & (prices.to_numpy() > 0)).all():
        raise ValueError("crypto prices must be positive and finite")
    return prices


def load_crypto_prices(path: str | Path) -> pd.DataFrame:
    """Read the cached CSV of daily USD closes and check that it is complete."""
    prices = pd.read_csv(path, index_col=0, parse_dates=True).sort_index()
    prices.index.name = "Date"
    absent = [c for c in CRYPTO if c not in prices.columns]
    if absent:
        raise ValueError(f"price file {path} has no data for: {absent}")
    return check_daily(prices[CRYPTO].astype(float))


def annualised_vol(returns: np.ndarray, periods_per_year: int) -> float:
    """Sample volatility scaled by the square root of the return days in a year."""
    return float(np.std(np.asarray(returns), ddof=1) * np.sqrt(periods_per_year))


def align_to_trading_days(crypto: pd.DataFrame, trading_days: pd.DatetimeIndex) -> pd.DataFrame:
    """Crypto prices on stock trading days only.

    Prices are sampled, never returns, so the return from Friday to Monday
    compounds the whole weekend. Dropping weekend *returns* would lose that risk.
    """
    absent = trading_days.difference(crypto.index)
    if len(absent):
        raise ValueError(f"no crypto price on {len(absent)} trading days, first {absent[0].date()}")
    return crypto.loc[trading_days]


def aligned_crypto_cad_returns(crypto: pd.DataFrame, stock_prices: pd.DataFrame) -> pd.DataFrame:
    """Crypto returns in CAD on the same dates as ``cad_returns(stock_prices)``."""
    clean = clean_prices(stock_prices)
    return align_to_trading_days(crypto, clean.index).mul(clean[FX], axis=0).pct_change().dropna()


def synthetic_crypto_prices(
    seed: int = 0, start: str = "2020-01-01", n_days: int = 2552
) -> pd.DataFrame:
    """Made-up BTC and ETH prices for tests and offline runs, one row per calendar day.

    Both coins share a GARCH(1,1) factor with Student-t shocks. These are not
    market data and must not be read as such.
    """
    rng = np.random.default_rng(seed)
    shocks = rng.standard_t(4, size=n_days) / np.sqrt(2.0)
    factor = np.empty(n_days)
    var = 0.03**2
    for i in range(n_days):
        factor[i] = np.sqrt(var) * shocks[i]
        var = 2.7e-5 + 0.08 * factor[i] ** 2 + 0.89 * var
    noise = 0.02 * rng.standard_t(4, size=n_days) / np.sqrt(2.0)
    log_returns = {"BTC": factor, "ETH": 1.15 * factor + noise}
    start_price = {"BTC": 7000.0, "ETH": 130.0}
    return pd.DataFrame(
        {c: start_price[c] * np.exp(np.cumsum(log_returns[c])) for c in CRYPTO},
        index=pd.date_range(start, periods=n_days, freq="D", name="Date"),
    )
