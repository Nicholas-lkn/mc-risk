"""Build docs/crypto_defi.md: crypto market risk results and checks.

Usage: uv run python scripts/download_data.py      (stock prices, needs the data extra)
       uv run python scripts/download_crypto.py    (BTC and ETH prices)
       uv run python scripts/validate_crypto.py

Every number in the report is computed here. The script exits with a non-zero
status if a check fails. It does not touch docs/validation.md.
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from mc_risk.risk import (
    CRYPTO,
    CRYPTO_DAYS,
    CRYPTO_WEIGHTS,
    DEFAULT_WEIGHTS,
    EQUITY_DAYS,
    PORTFOLIO,
    aligned_crypto_cad_returns,
    annualised_vol,
    cad_returns,
    christoffersen_independence,
    fit_student_t_dof,
    gaussian_mc_var,
    gaussian_var_closed_form,
    historical_var,
    load_crypto_prices,
    load_prices,
    rolling_backtest,
    student_t_mc_var,
    student_t_var_closed_form,
    summarise_backtest,
)
from validate import BLUE, GREEN, ORANGE, PRICE_FILE, Report, savefig

ROOT = Path(__file__).resolve().parents[1]
CRYPTO_FILE = ROOT / "data" / "crypto_prices.csv"
WINDOW = 500
ALPHA = 0.99
CLUSTER_DAYS = 10
METHODS = {
    "historical": "Historical simulation",
    "gaussian-mc": "Gaussian Monte Carlo",
    "student-t-mc": "Student-t Monte Carlo",
}
W_CRYPTO = np.array([CRYPTO_WEIGHTS[c] for c in CRYPTO])
W_STOCK = np.array([DEFAULT_WEIGHTS[t] for t in PORTFOLIO])


def load_all() -> dict[str, tuple[pd.DataFrame, np.ndarray, int]]:
    """Return {label: (returns, weights, return days per year)}, all ending on the same date."""
    for path in (CRYPTO_FILE, PRICE_FILE):
        if not path.exists():
            raise SystemExit(f"{path} not found: run the download scripts first")
    crypto, stock_prices = load_crypto_prices(CRYPTO_FILE), load_prices(PRICE_FILE)
    stocks = cad_returns(stock_prices)[PORTFOLIO]
    end = min(crypto.index[-1], stocks.index[-1])
    stock_prices = stock_prices.loc[:end]
    return {
        "BTC/ETH, every day, USD": (
            crypto.loc[:end].pct_change().dropna(),
            W_CRYPTO,
            CRYPTO_DAYS,
        ),
        "BTC/ETH, stock days, CAD": (
            aligned_crypto_cad_returns(crypto, stock_prices),
            W_CRYPTO,
            EQUITY_DAYS,
        ),
        "Stocks, CAD": (stocks.loc[:end], W_STOCK, EQUITY_DAYS),
    }


def run_backtest(args: tuple) -> pd.DataFrame:
    returns, weights, method = args
    return rolling_backtest(returns, weights, method, ALPHA, WINDOW, n_sims=20_000, seed=0)


def recent_breach_share(exceed: np.ndarray, days: int = CLUSTER_DAYS) -> tuple[float, float]:
    """Share of breaches with another in the previous ``days`` days, and the share if independent.

    The second number is 1 - (1 - breach rate)^days. It is descriptive, not a test.
    """
    hits = np.flatnonzero(exceed)
    if hits.size == 0:
        return float("nan"), float("nan")
    share = np.append(False, np.diff(hits) <= days).mean()
    return float(share), float(1 - (1 - hits.size / exceed.size) ** days)


def independence_rejection_rate(n: int, p01: float, p11: float, reps: int, seed: int) -> float:
    """Share of simulated Markov breach series that the independence test rejects at 5%."""
    rng = np.random.default_rng(seed)
    u = rng.random((n, reps))
    state = u[0] < p01 / (1 + p01 - p11)  # stationary breach probability
    paths = np.empty((n, reps), dtype=bool)
    paths[0] = state
    for i in range(1, n):
        state = u[i] < np.where(state, p11, p01)
        paths[i] = state
    return float(np.mean([christoffersen_independence(paths[:, j])[1] < 0.05 for j in range(reps)]))


def market_risk(rep: Report) -> None:
    data = load_all()
    crypto = data["BTC/ETH, every day, USD"][0]
    rep.add("## 1. Crypto market risk")
    rep.add()
    rep.add(
        f"Data: BTC-USD and ETH-USD daily closes from the public Coinbase Exchange API, "
        f"{len(crypto):,} return days from {crypto.index[0].date()} to {crypto.index[-1].date()} "
        "with no missing days. Stock prices are the Yahoo Finance series used by the main report, "
        "downloaded again and cut at the same end date. Neither file is committed."
    )
    rep.add()
    rep.add(
        "Portfolio: "
        + ", ".join(f"{c} {CRYPTO_WEIGHTS[c]:.0%}" for c in CRYPTO)
        + ", constant weights (daily rebalancing). The stock portfolio is the one in the main "
        "report. All VaR and CVaR figures are 1-day, 99%, as a share of portfolio value."
    )
    rep.add()
    rep.add(
        "Three return series are used. The first is crypto on its own 24/7 calendar. The second "
        "samples crypto prices on stock trading days and converts them to CAD, so a weekend move "
        "is part of Monday's return and the test days match the stock series exactly."
    )
    rep.add()
    rows = []
    for label, (r, w, days) in data.items():
        port = r.to_numpy() @ w
        rows.append(
            [
                label,
                f"{len(r):,}",
                days,
                f"{annualised_vol(port, days):.1%}",
                f"{port.min():.1%} on {r.index[port.argmin()].date()}",
            ]
        )
    rep.table(
        ["Series", "Return days", "Days per year", "Annualized volatility", "Worst day"], rows
    )
    port = crypto.to_numpy() @ W_CRYPTO
    wrong, right = annualised_vol(port, EQUITY_DAYS), annualised_vol(port, CRYPTO_DAYS)
    rep.add(
        f"Annualizing the 24/7 series with {EQUITY_DAYS} days instead of {CRYPTO_DAYS} would give "
        f"{wrong:.1%} instead of {right:.1%}. "
        f"The BTC and ETH daily returns have a correlation of "
        f"{np.corrcoef(crypto.to_numpy(), rowvar=False)[0, 1]:.2f}."
    )
    rep.add()

    rep.add(f"### 1.1 VaR and CVaR on the latest {WINDOW} return days")
    rep.add()
    rows, checks = [], []
    for label, (r, w, _) in data.items():
        x = r.to_numpy()[-WINDOW:]
        nu = fit_student_t_dof(x)
        gauss = gaussian_mc_var(x, w, ALPHA, n_sims=400_000, seed=0)
        student = student_t_mc_var(x, w, ALPHA, n_sims=400_000, seed=0, dof=nu)
        for res in (historical_var(x, w, ALPHA), gauss, student):
            dof = f"{nu:.2f}" if res is student else ""
            name = METHODS[res.method]
            rows.append([label, name, f"{res.var:.2%}", f"{res.cvar:.2%}", dof])
        for res, exact in (
            (gauss, gaussian_var_closed_form(x, w, ALPHA)),
            (student, student_t_var_closed_form(x, w, nu, ALPHA)),
        ):
            for name, mc, cf in (("VaR", res.var, exact[0]), ("CVaR", res.cvar, exact[1])):
                ok = abs(mc / cf - 1) < 0.02
                checks.append(
                    [
                        f"{label}: {METHODS[res.method]} {name}",
                        f"{mc:.3%}",
                        f"{cf:.3%}",
                        f"{mc / cf - 1:+.2%}",
                        rep.verdict(ok),
                    ]
                )
    rep.table(["Series", "Method", "VaR", "CVaR", "Fitted degrees of freedom"], rows)
    rep.add(
        "Both simulated models have an exact answer for a linear portfolio. The tolerance is 2% "
        "relative with 400,000 scenarios."
    )
    rep.add()
    rep.table(["Quantity", "Monte Carlo", "Closed form", "Relative error", ""], checks)

    rep.add("### 1.2 Rolling backtest")
    rep.add()
    rep.add(
        f"Each forecast uses only the previous {WINDOW} return days. Kupiec tests how many "
        "breaches there are. Christoffersen independence tests whether a breach is more likely "
        "the day after another breach. Conditional coverage combines the two. A model is marked "
        "rejected if any of the three p-values is below 0.05."
    )
    rep.add()
    jobs = [(label, method) for label in data for method in METHODS]
    with ProcessPoolExecutor(max_workers=3) as pool:
        frames = pool.map(run_backtest, [(*data[label][:2], m) for label, m in jobs])
        backtests = dict(zip(jobs, frames, strict=True))
    rows, cluster_rows = [], []
    for (label, method), bt in backtests.items():
        s = summarise_backtest(bt, ALPHA)
        p_values = [s["kupiec_p"], s["independence_p"], s["cond_coverage_p"]]
        rows.append(
            [
                label,
                METHODS[method],
                f"{s['exceedances']} of {s['days']:,}",
                f"{s['expected']:.1f}",
                *(f"{p:.3f}" if p >= 0.001 else "<0.001" for p in p_values),
                f"{s['mean_exceed_ratio']:.2f}",
                "rejected" if min(p_values) < 0.05 else "not rejected",
            ]
        )
        e = bt["exceed"].to_numpy()
        share, by_chance = recent_breach_share(e)
        pairs = int((e[1:] & e[:-1]).sum())
        cluster_rows.append([label, METHODS[method], pairs, f"{share:.0%}", f"{by_chance:.0%}"])
    rep.table(
        [
            "Series",
            "Method",
            "Breaches",
            "Expected",
            "Kupiec p",
            "Independence p",
            "Cond. coverage p",
            "Mean loss / VaR on breach",
            "At 5%",
        ],
        rows,
    )
    starts = {label: backtests[label, "historical"].index[0].date() for label in data}
    rep.add(
        "Test periods start on "
        + ", ".join(f"{d} ({label})" for label, d in starts.items())
        + f". {WINDOW} return days is about {WINDOW / CRYPTO_DAYS:.1f} years of 24/7 data and "
        f"{WINDOW / EQUITY_DAYS:.1f} years of stock data, so the like-for-like comparison is "
        "between the second and third series."
    )
    rep.add()
    plot_backtests(rep, backtests)

    rep.add("### 1.3 Do breaches cluster?")
    rep.add()
    rep.add(
        "The Christoffersen test only looks one day back. This table adds the number of "
        f"back-to-back breaches, and the share of breaches that had another within the previous "
        f"{CLUSTER_DAYS} return days, next to the share expected if breaches were independent. "
        "The shares are descriptive and are not a formal test."
    )
    rep.add()
    rep.table(
        [
            "Series",
            "Method",
            "Back-to-back breaches",
            f"Breach in previous {CLUSTER_DAYS} days",
            "If independent",
        ],
        cluster_rows,
    )
    n = len(backtests["BTC/ETH, every day, USD", "historical"])
    reps = 5_000
    p11 = 0.10
    p01 = 0.01 * (1 - p11) / 0.99  # keeps the overall breach rate at 1%
    size = independence_rejection_rate(n, 0.01, 0.01, reps, seed=1)
    power = independence_rejection_rate(n, p01, p11, reps, seed=2)
    rep.add(
        f"How reliable is the test with this much data? Over {reps:,} simulated series of {n:,} "
        f"days with a 1% breach rate, it rejects {size:.1%} of truly independent series (the "
        f"nominal rate is 5%). When a breach raises the next day's probability to {p11:.0%}, it "
        f"detects this in {power:.0%} of series."
    )
    rep.add()
    rep.add(
        "Limitations: the models weight all days in the window equally, with no volatility "
        "filtering; one Student-t degrees-of-freedom value covers both coins; few breaches are "
        "expected, so a model that is not rejected has not been shown to be correct; prices come "
        "from one exchange; liquidity, custody and exchange-default risk are not modelled. A "
        "crypto day closes at 24:00 UTC, three to four hours after the New York close, so aligned "
        "returns are not perfectly simultaneous."
    )
    rep.add()


def plot_backtests(rep: Report, backtests: dict) -> None:
    labels = ["BTC/ETH, every day, USD", "Stocks, CAD"]
    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True, sharey=True)
    for ax, label in zip(axes, labels, strict=True):
        base = backtests[label, "historical"]
        ax.bar(base.index, -base["loss"] * 100, width=1.0, color="#c7ccd4", label="Daily return")
        for method, colour in zip(METHODS, (BLUE, ORANGE, GREEN), strict=True):
            bt = backtests[label, method]
            name = f"{METHODS[method]} ({int(bt['exceed'].sum())} breaches)"
            ax.plot(bt.index, -bt["var"] * 100, color=colour, lw=1.1, label=name)
        ax.set_title(label, loc="left", fontsize=10)
        ax.set_ylabel("Return (%)")
        ax.legend(frameon=False, ncol=2, fontsize=7, loc="lower left")
    fig.suptitle(f"Rolling 1-day 99% VaR, {WINDOW}-day window (lines are -VaR)", fontsize=11)
    savefig(fig, "crypto_var_backtest.png")
    rep.add("![Crypto and stock VaR backtests](img/crypto_var_backtest.png)")
    rep.add()


def main() -> int:
    rep = Report()
    rep.add("# Crypto and DeFi risk report")
    rep.add()
    rep.add(
        "Generated by `scripts/validate_crypto.py`. Do not edit by hand. This is a simulation "
        "study on historical data, not a live strategy or investment advice."
    )
    rep.add()
    market_risk(rep)
    rep.lines.insert(4, f"**Result: {rep.passed} checks passed, {rep.failed} failed.**\n")
    out = ROOT / "docs" / "crypto_defi.md"
    out.write_text("\n".join(rep.lines).rstrip() + "\n")
    print(f"wrote {out}: {rep.passed} passed, {rep.failed} failed")
    return 1 if rep.failed else 0


if __name__ == "__main__":
    sys.exit(main())
