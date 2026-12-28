"""Streamlit page: BTC/ETH market risk and DeFi loan liquidation risk.

Streamlit adds this page to the sidebar when streamlit_app.py is run.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from mc_risk.defi import (
    AAVE_V3_WETH,
    Loan,
    bad_debt_after_liquidation,
    fit_gbm,
    fit_merton,
    max_ltv_within_budget,
    simulate_liquidation_risk,
)
from mc_risk.risk import (
    CRYPTO,
    CRYPTO_DAYS,
    CRYPTO_WEIGHTS,
    annualised_vol,
    gaussian_mc_var,
    historical_var,
    load_crypto_prices,
    rolling_backtest,
    student_t_mc_var,
    summarise_backtest,
    synthetic_crypto_prices,
)

CRYPTO_FILE = Path("data") / "crypto_prices.csv"
BLUE, RED = "#1f5fa8", "#c0392b"
MARKET = AAVE_V3_WETH
WEIGHTS = np.array([CRYPTO_WEIGHTS[c] for c in CRYPTO])
LTV_GRID = [i / 100 for i in range(30, round(MARKET.max_ltv * 100) + 1)]
JUMP_CAPS = {"Merton, rare jumps": 12, "Merton, best fit": None}  # jumps per year


@st.cache_data
def _prices() -> tuple[pd.DataFrame, str]:
    if CRYPTO_FILE.exists():
        return load_crypto_prices(CRYPTO_FILE), "real"
    return synthetic_crypto_prices(seed=0), "synthetic"


@st.cache_data
def _backtest(method: str, alpha: float, window: int) -> pd.DataFrame:
    returns = _prices()[0].pct_change().dropna()
    return rolling_backtest(returns, WEIGHTS, method, alpha, window, 5000, seed=0)


@st.cache_data
def _fit(model_name: str):
    log_returns = np.log(_prices()[0]["ETH"]).diff().dropna().to_numpy()
    if model_name == "GBM":
        return fit_gbm(log_returns)
    return fit_merton(log_returns, max_lam=JUMP_CAPS[model_name])


@st.cache_data
def _liquidation(
    model_name: str, days: int, delay: int, slippage: float, n_paths: int
) -> pd.DataFrame:
    return simulate_liquidation_risk(
        _fit(model_name),
        LTV_GRID,
        [days],
        MARKET,
        delay_steps=delay,
        slippage=slippage,
        n_paths=n_paths,
        seed=0,
    )


def market_risk(prices: pd.DataFrame) -> None:
    returns = prices.pct_change().dropna()
    c1, c2, c3 = st.columns(3)
    alpha = c1.selectbox("Confidence", [0.99, 0.975, 0.95])
    window = c2.selectbox("Window (days)", [500, 250, 750])
    method = c3.selectbox("Backtest method", ["historical", "gaussian-mc", "student-t-mc"])
    vol = annualised_vol(returns.to_numpy() @ WEIGHTS, CRYPTO_DAYS)
    st.caption(
        "Portfolio: "
        + ", ".join(f"{c} {CRYPTO_WEIGHTS[c]:.0%}" for c in CRYPTO)
        + f". Data to {prices.index[-1].date()}. Volatility {vol:.1%} a year, using "
        f"{CRYPTO_DAYS} return days because crypto trades every day."
    )
    x = returns.to_numpy()[-window:]
    results = [
        historical_var(x, WEIGHTS, alpha),
        gaussian_mc_var(x, WEIGHTS, alpha, seed=0),
        student_t_mc_var(x, WEIGHTS, alpha, seed=0),
    ]
    st.subheader(f"1-day VaR and CVaR at {alpha:.1%}")
    st.dataframe(
        pd.DataFrame(
            {
                "Method": [r.method for r in results],
                "VaR": [f"{r.var:.2%}" for r in results],
                "CVaR": [f"{r.cvar:.2%}" for r in results],
            }
        ),
        hide_index=True,
    )

    st.subheader("Rolling backtest")
    bt = _backtest(method, alpha, window)
    s = summarise_backtest(bt, alpha)
    b1, b2, b3 = st.columns(3)
    b1.metric(
        "Breaches",
        f"{s['exceedances']} / {s['days']}",
        f"expected {s['expected']:.1f}",
        delta_color="off",
    )
    b2.metric("Kupiec p-value (number of breaches)", f"{s['kupiec_p']:.3f}")
    b3.metric("Christoffersen p-value (clustering)", f"{s['independence_p']:.3f}")
    st.caption(
        "A p-value below 0.05 rejects the model. A higher one means it was not rejected, which is "
        "not proof that it is correct."
    )
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.bar(bt.index, -bt["loss"] * 100, width=1.0, color="#c7ccd4", label="Daily return")
    ax.plot(bt.index, -bt["var"] * 100, color=BLUE, lw=1.3, label=f"-VaR {alpha:.1%}")
    hits = bt[bt["exceed"]]
    ax.scatter(hits.index, -hits["loss"] * 100, color=RED, s=18, zorder=3, label="Breaches")
    ax.set_ylabel("Return (%)")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, ncol=3)
    st.pyplot(fig)
    plt.close(fig)


def liquidation_risk(prices: pd.DataFrame) -> None:
    st.caption(
        f"ETH collateral, USDC debt. Protocol settings: {MARKET.source}, read {MARKET.as_of}. "
        f"Maximum LTV {MARKET.max_ltv:.0%}, liquidation threshold "
        f"{MARKET.liquidation_threshold:.0%}, liquidation bonus {MARKET.liquidation_bonus:.0%}."
    )
    left, right = st.columns([1, 2])
    with left:
        ltv = st.slider("Starting LTV (%)", 30, round(MARKET.max_ltv * 100), 60) / 100
        days = st.selectbox("Horizon (days)", [30, 7, 1])
        name = st.selectbox("ETH price model", [*JUMP_CAPS, "GBM"])
        delay = st.slider("Delay before liquidation (hours)", 0, 24, 1)
        slippage = st.slider("Slippage (%)", 0.0, 10.0, 1.0, step=0.5) / 100
        budget = st.slider("Accepted chance of liquidation (%)", 1, 20, 5) / 100
        n_paths = st.select_slider(
            "Paths", options=[20_000, 50_000, 100_000], format_func="{:,}".format
        )

    results = _liquidation(name, days, delay, slippage, n_paths)
    row = results[results["ltv"] == ltv].iloc[0]
    price = float(prices["ETH"].iloc[-1])
    loan = Loan(1.0, ltv * price)
    trigger = loan.liquidation_price(MARKET)
    nobody_acts = slippage >= MARKET.max_profitable_slippage
    limit = max_ltv_within_budget(results, days, budget)
    with right:
        m1, m2, m3 = st.columns(3)
        m1.metric("Health factor", f"{loan.health_factor(price, MARKET):.2f}")
        m2.metric(
            "Liquidation starts at ETH",
            f"{trigger:,.0f} USD",
            f"{trigger / price - 1:+.1%}",
            delta_color="off",
        )
        if nobody_acts:
            m3.metric("Highest LTV within limit", "n/a")
        else:
            m3.metric("Highest LTV within limit", f"{limit:.0%}" if limit else "below 30%")
        m4, m5, m6 = st.columns(3)
        m4.metric("Chance of falling below 1", f"{row['p_liquidatable']:.2%}")
        m5.metric("Chance of liquidation", f"{row['p_liquidated']:.2%}")
        m6.metric("Expected bad debt", f"{row['bad_debt'] * 1e4:.2f} bp")
        if nobody_acts:
            st.warning(
                f"Slippage is above {MARKET.max_profitable_slippage:.2%}, so liquidators would "
                "lose money and nobody acts. A zero chance of liquidation is not safety here: "
                "look at the bad debt."
            )
        st.caption(
            f"{int(row['n_bad_debt']):,} of {n_paths:,} paths had bad debt; its 95% margin is "
            f"±{1.96 * row['bad_debt_se'] * 1e4:.2f} bp of the loan. A zero means none was seen, "
            "not that it cannot happen."
        )
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
        x = results["ltv"] * 100
        axes[0].plot(x, results["p_liquidatable"] * 100, color=RED, label="Health factor below 1")
        axes[0].plot(x, results["p_liquidated"] * 100, color=BLUE, label="Liquidated")
        axes[0].set_ylabel("Probability (%)")
        axes[0].legend(frameon=False, fontsize=8)
        axes[1].plot(x, results["bad_debt"] * 1e4, color=BLUE)
        axes[1].set_ylabel("Expected bad debt (bp of loan)")
        for ax in axes:
            ax.axvline(ltv * 100, color="#6b7280", lw=1, ls="--")
            ax.set_xlabel("Starting LTV (%)")
            ax.grid(alpha=0.25)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Crash test")
    drop = st.slider("Instant fall in ETH (%)", 0, 80, 30) / 100
    after = ltv / (1 - drop)
    lost = float(bad_debt_after_liquidation(after, MARKET))
    st.write(
        f"LTV goes from {ltv:.0%} to {after:.1%}. Bad debt is **{lost:.1%} of the loan**. This "
        "needs no price model."
    )
    st.caption(
        "Simulation on historical data, not a live strategy. Volatility is constant, delay and "
        "slippage are assumptions, one liquidation closes the whole loan, and bad debt depends "
        "heavily on the jump model."
    )


st.set_page_config(page_title="mc-risk: crypto and DeFi", layout="wide")
st.title("Crypto and DeFi risk")
crypto_prices, source = _prices()
if source == "synthetic":
    st.warning(
        "data/crypto_prices.csv not found: showing SYNTHETIC data. Run "
        "`uv run python scripts/download_crypto.py` for real prices."
    )
loan_tab, market_tab = st.tabs(["Loan liquidation", "Market risk"])
with loan_tab:
    liquidation_risk(crypto_prices)
with market_tab:
    market_risk(crypto_prices)
