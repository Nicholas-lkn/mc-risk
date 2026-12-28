import numpy as np
import pandas as pd
import pytest

from mc_risk.risk import (
    CRYPTO,
    CRYPTO_WEIGHTS,
    align_to_trading_days,
    aligned_crypto_cad_returns,
    annualised_vol,
    cad_returns,
    christoffersen_independence,
    gaussian_mc_var,
    gaussian_var_closed_form,
    load_crypto_prices,
    rolling_backtest,
    synthetic_crypto_prices,
    synthetic_prices,
)
from mc_risk.risk.crypto import candles_to_closes, check_daily

W = np.array([CRYPTO_WEIGHTS[c] for c in CRYPTO])


def test_candles_are_sorted_and_overlaps_removed():
    day = 86_400
    # [time, low, high, open, close, volume], newest first, with day 1 on both pages
    pages = [[day, 1, 9, 2, 5.0, 10], [0, 1, 9, 2, 4.0, 10], [2 * day, 1, 9, 2, 6.0, 10]]
    closes = candles_to_closes(pages + [pages[0]])
    assert list(closes) == [4.0, 5.0, 6.0]
    assert closes.index[0] == pd.Timestamp("1970-01-01")


def test_loader_round_trip_and_gap_detection(tmp_path):
    prices = synthetic_crypto_prices(n_days=30)
    path = tmp_path / "crypto.csv"
    prices.to_csv(path)
    pd.testing.assert_frame_equal(load_crypto_prices(path), prices, check_freq=False)
    prices.drop(prices.index[10]).to_csv(path)
    with pytest.raises(ValueError, match="1 missing crypto days, first 2020-01-11"):
        load_crypto_prices(path)
    prices[["BTC"]].to_csv(path)
    with pytest.raises(ValueError, match="ETH"):
        load_crypto_prices(path)


@pytest.mark.parametrize("bad", [0.0, -1.0, np.nan])
def test_bad_prices_are_rejected(bad):
    prices = synthetic_crypto_prices(n_days=10)
    prices.iloc[3, 0] = bad
    with pytest.raises(ValueError, match="positive and finite"):
        check_daily(prices)


def test_annualisation_uses_the_calendar_of_the_asset():
    # Daily volatility is 1% exactly for a symmetric +/-1% series (ddof=1 correction aside).
    r = np.tile([0.01, -0.01], 5000)
    assert annualised_vol(r, 365) == pytest.approx(0.01 * np.sqrt(365), rel=1e-3)
    assert annualised_vol(r, 365) / annualised_vol(r, 252) == pytest.approx(np.sqrt(365 / 252))


def test_alignment_puts_weekend_moves_into_monday():
    days = pd.date_range("2024-01-05", "2024-01-08", freq="D")  # Friday to Monday
    crypto = pd.DataFrame({"BTC": [100.0, 90.0, 80.0, 88.0], "ETH": [10.0, 10.0, 10.0, 11.0]}, days)
    aligned = align_to_trading_days(crypto, days[[0, 3]])
    monday = aligned.pct_change().iloc[-1]
    assert monday["BTC"] == pytest.approx(-0.12)  # 0.9 * (8/9) * 1.1 - 1
    assert monday["ETH"] == pytest.approx(0.10)
    with pytest.raises(ValueError, match="no crypto price"):
        align_to_trading_days(crypto, days.shift(2))


def test_aligned_cad_returns_share_the_stock_calendar():
    stocks = synthetic_prices(seed=0, n_days=200)
    crypto = synthetic_crypto_prices(n_days=400)
    aligned = aligned_crypto_cad_returns(crypto, stocks)
    assert aligned.index.equals(cad_returns(stocks).index)
    d0, d1 = stocks.index[0], aligned.index[0]
    fx = stocks["CAD=X"]
    expected = crypto.loc[d1, "ETH"] * fx[d1] / (crypto.loc[d0, "ETH"] * fx[d0]) - 1
    assert aligned["ETH"].iloc[0] == pytest.approx(expected)


def test_existing_var_engine_matches_closed_form_on_crypto():
    x = synthetic_crypto_prices().pct_change().dropna().to_numpy()[-500:]
    mc = gaussian_mc_var(x, W, n_sims=400_000, seed=1)
    var, cvar = gaussian_var_closed_form(x, W)
    assert mc.var == pytest.approx(var, rel=0.02)
    assert mc.cvar == pytest.approx(cvar, rel=0.02)


def test_crypto_backtest_covers_weekends():
    r = synthetic_crypto_prices(n_days=400).pct_change().dropna()
    bt = rolling_backtest(r, W, "historical", window=250)
    assert len(bt) == len(r) - 250
    assert set(bt.index.day_of_week) == set(range(7))


def test_christoffersen_matches_hand_calculation():
    # Transitions of 0,0,0,0,1,1,1,0: n00=3, n01=1, n10=1, n11=2.
    # LR = 2 [3 ln(3/4) + ln(1/4) + ln(1/3) + 2 ln(2/3) - 4 ln(4/7) - 3 ln(3/7)] = 1.24295
    lr, p = christoffersen_independence(np.array([0, 0, 0, 0, 1, 1, 1, 0]))
    assert lr == pytest.approx(1.24295, abs=1e-5)
    assert p == pytest.approx(0.26491, abs=1e-4)
    # n00=4, n01=2, n10=2, n11=1: a breach is equally likely after either state, so LR = 0.
    lr, p = christoffersen_independence(np.array([0, 0, 1, 1, 0, 0, 0, 1, 0, 0]))
    assert lr == pytest.approx(0.0, abs=1e-9) and p == pytest.approx(1.0)
