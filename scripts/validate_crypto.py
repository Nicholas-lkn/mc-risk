"""Build docs/crypto_defi.md: crypto market risk and DeFi liquidation risk.

Usage: uv run python scripts/download_data.py      (stock prices, needs the data extra)
       uv run python scripts/download_crypto.py    (BTC and ETH prices)
       uv run python scripts/validate_crypto.py

Every number in the report and in the README crypto block is computed here. The
script exits with a non-zero status if a check fails. It does not touch
docs/validation.md or the README block that validate.py writes.
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from mc_risk.analytic import prob_hit_lower_barrier, prob_hit_lower_barrier_discrete
from mc_risk.defi import (
    AAVE_V3_WETH,
    GbmModel,
    Loan,
    MertonModel,
    bad_debt_after_liquidation,
    fit_gbm,
    fit_merton,
    historical_breach_frequency,
    max_ltv_within_budget,
    merton_log_likelihood,
    simulate_liquidation_risk,
)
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
HORIZONS = (1, 7, 30)
LTV_GRID = [round(0.30 + 0.01 * i, 2) for i in range(52)]  # 30% to the 81% Aave maximum
LTV_TABLE = [0.40, 0.50, 0.60, 0.70, 0.75, 0.81]
BASE = {"delay_steps": 1, "slippage": 0.01}  # one hour, 1%
BASE_LTV = 0.75
RARE_JUMPS = 12  # cap on jumps per year in the crash-oriented fit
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
    rep.readme.append("1-day 99% VaR backtest, each on its own trading calendar:\n")
    block = Report()
    block.table(
        ["Portfolio", "Method", "Breaches", "Expected", "Kupiec p", "At 5%"],
        [[*r[:5], r[-1]] for r in rows if r[0] != "BTC/ETH, stock days, CAD"],
    )
    rep.readme += block.lines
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


def probability(p: float, n_paths: int) -> str:
    """Percentage, or a 95% upper bound (3 / n) when the event never happened."""
    if p == 0:
        return f"none seen (<{3 / n_paths:.3%})"
    return f"{p:.2%}" if p >= 5e-5 else "<0.01%"


def basis_points(mean: float, se: float, n_events: int) -> str:
    if n_events == 0:
        return "none seen"
    if mean * 1e4 < 0.005:
        return f"<0.01 ({n_events:,})"
    return f"{mean * 1e4:.2f} ± {1.96 * se * 1e4:.2f} ({n_events:,})"


def run_simulation(args: tuple) -> pd.DataFrame:
    model, ltvs, horizons, options = args
    return simulate_liquidation_risk(model, ltvs, horizons, **options)


def best_log_likelihood(x: np.ndarray, m: MertonModel) -> float:
    """Log-likelihood at the fitted jump settings, maximized again over the daily mean."""
    means = np.linspace(x.mean() - x.std() / 5, x.mean() + x.std() / 5, 81)
    return max(merton_log_likelihood(x, a, m.sigma, m.lam, m.mu_j, m.delta) for a in means)


def lending_risk(rep: Report) -> None:
    eth = load_all()["BTC/ETH, every day, USD"][0]["ETH"]
    closes = load_crypto_prices(CRYPTO_FILE).loc[: eth.index[-1], "ETH"]
    x = np.log(closes).diff().dropna().to_numpy()
    mkt, price = AAVE_V3_WETH, float(closes.iloc[-1])
    rep.add("## 2. DeFi lending: liquidation risk")
    rep.add()
    rep.add(
        f"Loan: ETH collateral, USDC debt, USDC taken as exactly 1 USD. Protocol settings: "
        f"{mkt.source}, read on {mkt.as_of}. Maximum LTV {mkt.max_ltv:.0%}, liquidation "
        f"threshold {mkt.liquidation_threshold:.0%}, liquidation bonus "
        f"{mkt.liquidation_bonus:.0%}, of which the protocol keeps {mkt.protocol_fee:.0%}."
    )
    rep.add()
    loan = Loan(10.0, BASE_LTV * 10 * price)
    trigger = loan.liquidation_price(mkt)
    underwater = loan.debt / loan.collateral / mkt.bad_debt_ltv
    rep.add(
        f"### 2.1 Worked example at an ETH price of {price:,.2f} USD ({closes.index[-1].date()})"
    )
    rep.add()
    rep.table(
        ["Quantity", "Value"],
        [
            ["Collateral", f"{loan.collateral:.0f} ETH = {loan.collateral * price:,.0f} USD"],
            ["Debt", f"{loan.debt:,.0f} USDC"],
            ["Loan-to-value (LTV)", f"{loan.ltv(price):.0%}"],
            ["Health factor", f"{loan.health_factor(price, mkt):.2f}"],
            ["Price where liquidation starts", f"{trigger:,.2f} ({trigger / price - 1:+.1%})"],
            [
                "ETH price where bad debt starts",
                f"{underwater:,.2f} ({underwater / price - 1:+.1%})",
            ],
            ["Further fall between the two", f"{underwater / trigger - 1:+.1%}"],
            ["Slippage at which liquidators lose money", f"{mkt.max_profitable_slippage:.2%}"],
        ],
    )

    rep.add("### 2.2 Price models fitted to daily ETH returns")
    rep.add()
    gbm, merton, rare = fit_gbm(x), fit_merton(x), fit_merton(x, max_lam=RARE_JUMPS)
    models = {"GBM": gbm, "Merton, best fit": merton, "Merton, rare jumps": rare}
    gbm_ll = float(stats.norm.logpdf(x, x.mean(), gbm.sigma / np.sqrt(CRYPTO_DAYS)).sum())
    rows = [["GBM", f"{gbm.sigma:.1%}", f"{gbm.sigma:.1%}", "", "", "", f"{gbm_ll:,.1f}"]]
    for name in list(models)[1:]:
        m = models[name]
        ll = best_log_likelihood(x, m)
        cells = [f"{m.sigma:.1%}", f"{m.lam:.0f}", f"{m.mu_j:+.2%}", f"{m.delta:.1%}", f"{ll:,.1f}"]
        rows.append([name, f"{m.total_vol:.1%}", *cells])
    rep.table(
        [
            "Model",
            "Total volatility",
            "Diffusion volatility",
            "Jumps per year",
            "Mean log jump",
            "Jump volatility",
            "Log-likelihood",
        ],
        rows,
    )
    worst = float(eth.min())
    halves = [fit_merton(part) for part in np.array_split(x, 2)]
    rep.add(
        f"The best-fitting Merton model has about {merton.lam:.0f} jumps a year. These are not "
        "crashes. They are a way to make ordinary days fat-tailed. Its jumps are too small to "
        f"explain the worst day in the sample ({worst:.1%} on {eth.idxmin().date()}). The "
        f"rare-jump version is capped at {RARE_JUMPS} jumps a year, a judgement call. It fits "
        "typical days worse, as its log-likelihood shows, but produces crash-sized moves. The "
        f"fit is also unstable: the first and second halves of the sample give "
        f"{halves[0].lam:.0f} and {halves[1].lam:.0f} jumps a year, and "
        f"total volatility of {halves[0].total_vol:.0%} and {halves[1].total_vol:.0%}."
    )
    rep.add()
    rep.add(
        "All simulations use hourly steps and assume the expected ETH price does not change (zero "
        "growth rate). Hourly moves are inferred from daily data, not observed."
    )
    rep.add()

    n_check, n_grid = 400_000, 100_000
    check_ltvs = [0.60, 0.70, 0.75, 0.81]
    sim = {**BASE, "n_paths": n_check, "seed": 21}
    grid = {**BASE, "n_paths": n_grid, "seed": 22}
    options = {"n_paths": n_check, "seed": 23}
    delays, slips = [0, 1, 6, 24], [0.0, 0.01, 0.03, 0.05, 0.10]
    pure = GbmModel(gbm.sigma)
    jobs = {"check": (pure, check_ltvs, HORIZONS, sim)}
    jobs |= {("grid", name): (m, LTV_GRID, HORIZONS, grid) for name, m in models.items()}
    for d in delays:
        jobs["delay", d] = (rare, [BASE_LTV], [30], {**options, **BASE, "delay_steps": d})
    for s in slips:
        jobs["slip", s] = (rare, [BASE_LTV], [30], {**options, **BASE, "slippage": s})
    daily = {"steps_per_day": 1, "delay_steps": 0, "slippage": 0.0, "n_paths": n_check, "seed": 24}
    for name, m in models.items():
        jobs["daily", name] = (m, LTV_TABLE, HORIZONS, daily)
    with ProcessPoolExecutor(max_workers=4) as pool:
        out = dict(zip(jobs, pool.map(run_simulation, jobs.values()), strict=True))

    rep.add("### 2.3 Check: GBM liquidation probability against a known answer")
    rep.add()
    n_cells = len(out["check"])
    rep.add(
        "Liquidation starts when ETH first falls to LTV / threshold times its starting price. For "
        "GBM this first-passage probability has a closed form if the price is watched "
        "continuously. The simulation checks once an hour, so it misses dips between checks. The "
        "Broadie-Glasserman-Kou (BGK) shift corrects for that approximately, and numerical "
        "integration gives the hourly answer without that approximation. The check is an exact "
        f"binomial test against the last one, {n_check:,} paths, with a 1% level shared across "
        f"{n_cells} cells. The cells share paths, so they are not independent checks."
    )
    rep.add()
    rows = []
    for r in out["check"].itertuples():
        args = (
            1.0,
            r.ltv / mkt.liquidation_threshold,
            0.0,
            gbm.sigma,
            r.horizon_days / CRYPTO_DAYS,
        )
        steps = 24 * r.horizon_days
        exact = prob_hit_lower_barrier_discrete(*args, steps)
        hits = round(r.p_liquidatable * n_check)
        p_value = stats.binomtest(hits, n_check, exact).pvalue
        rows.append(
            [
                f"{r.ltv:.0%}",
                r.horizon_days,
                f"{prob_hit_lower_barrier(*args):.3%}",
                f"{prob_hit_lower_barrier(*args, n_monitor=steps):.3%}",
                f"{exact:.3%}",
                f"{r.p_liquidatable:.3%}",
                f"{r.p_liquidatable_se:.3%}",
                f"{p_value:.3f}",
                rep.verdict(p_value > 0.01 / n_cells),
            ]
        )
    rep.table(
        [
            "LTV",
            "Days",
            "Continuous formula",
            "BGK corrected",
            "Exact hourly",
            "Simulation",
            "Std error",
            "p-value",
            "",
        ],
        rows,
    )

    rep.add("### 2.4 Results by starting LTV")
    rep.add()
    rep.add(
        f"Base case: {BASE['delay_steps']} hour between a loan becoming unsafe and its "
        f"liquidation, {BASE['slippage']:.0%} slippage. Both are assumptions, not measurements. "
        f"{n_grid:,} paths per model. The probability is the chance that the loan is liquidated "
        "within the horizon."
    )
    rep.add()
    rows, debt_rows = [], []
    for ltv in LTV_TABLE:
        row, debt = [f"{ltv:.0%}"], [f"{ltv:.0%}"]
        for name in models:
            g = out["grid", name]
            for h in HORIZONS:
                cell = g[(g["ltv"] == ltv) & (g["horizon_days"] == h)].iloc[0]
                row.append(probability(cell["p_liquidated"], n_grid))
                if name != "GBM":
                    n_bad = int(cell["n_bad_debt"])
                    debt.append(basis_points(cell["bad_debt"], cell["bad_debt_se"], n_bad))
        rows.append(row)
        debt_rows.append(debt)
    short = {"GBM": "GBM", "Merton, best fit": "Best fit", "Merton, rare jumps": "Rare jumps"}
    rep.table(["LTV"] + [f"{short[m]} {h}d" for m in models for h in HORIZONS], rows)
    gbm_events = int(out["grid", "GBM"]["n_bad_debt"].sum())
    rep.add(
        "Expected bad debt in basis points of the amount lent (1 basis point is 0.01%), with a 95% "
        "margin and the number of paths that had any. GBM is left out: it produced "
        f"{gbm_events or 'no'} bad-debt events at any LTV or horizon, because without jumps ETH "
        "almost never falls far enough within the delay."
    )
    rep.add()
    names = list(models)[1:]
    rep.table(["LTV"] + [f"{short[m]} {h}d" for m in names for h in HORIZONS], debt_rows)
    rep.add(
        "A higher LTV always raises the chance of liquidation, but it does not always raise "
        "expected bad debt. A loan that starts close to the threshold is often liquidated by a "
        "small dip and is closed before a crash arrives. A slightly safer loan stays open and can "
        "be caught by the crash. Bad debt per loan is therefore not enough on its own to choose a "
        "limit."
    )
    rep.add()
    plot_lending(rep, out, models)

    rep.add("### 2.5 Choosing a starting LTV")
    rep.add()
    rep.add(
        "Highest starting LTV, in steps of 1%, whose liquidation probability stays within the "
        "borrower's limit. The upper end of a 95% interval is used."
    )
    rep.add()
    rows = []
    for budget in (0.01, 0.05, 0.10):
        for h in HORIZONS:
            limits = [max_ltv_within_budget(out["grid", m], h, budget) for m in models]
            rows.append([f"{budget:.0%}", h, *(f"{v:.0%}" if v else "below 30%" for v in limits)])
    rep.table(["Accepted probability", "Days", *models], rows)

    readme_lending(rep, out, models)

    rep.add(f"### 2.6 Effect of delay and slippage ({BASE_LTV:.0%} LTV, 30 days, rare jumps)")
    rep.add()
    rows = []
    for key, r in out.items():
        if key[0] in ("delay", "slip"):
            r = r.iloc[0]
            label = f"Delay {key[1]} h" if key[0] == "delay" else f"Slippage {key[1]:.0%}"
            debt = basis_points(r["bad_debt"], r["bad_debt_se"], int(r["n_bad_debt"]))
            rows.append([label, f"{r['p_liquidatable']:.1%}", f"{r['p_liquidated']:.1%}", debt])
    rep.table(
        ["Changed input", "Becomes liquidatable", "Is liquidated", "Expected bad debt (bp)"], rows
    )
    rep.add(
        f"Slippage acts like a switch in this model. Below {mkt.max_profitable_slippage:.2%} the "
        "liquidator absorbs it out of the bonus and the protocol's result does not change. Above "
        "it, liquidating loses money, nobody acts, and the loan stays exposed until the horizon. "
        "Loans still unsafe then are valued at the slipped price."
    )
    rep.add()

    rep.add("### 2.7 Crash test and history")
    rep.add()
    rep.add(
        "Bad debt as a share of the loan if ETH falls instantly, before anyone can liquidate. This "
        "needs no probability model."
    )
    rep.add()
    drops = [-0.20, -0.30, -0.40, worst]
    heads = [f"{d:.0%}" for d in drops[:3]] + [f"{worst:.1%} (worst day in sample)"]
    rows = []
    for ltv in LTV_TABLE:
        shares = [float(bad_debt_after_liquidation(ltv / (1 + d), mkt)) for d in drops]
        rows.append([f"{ltv:.0%}", *(f"{v:.1%}" for v in shares)])
    rep.table(["LTV", *heads], rows)
    rep.add(
        "Share of past start dates from which the loan would have become liquidatable, next to "
        "each model. Everything in this table is checked once a day at the close, so it is lower "
        "than the hourly results."
    )
    rep.add()
    rows = []
    for r in out["daily", "GBM"].itertuples():
        past = historical_breach_frequency(
            closes.to_numpy(), r.ltv, r.horizon_days, mkt.liquidation_threshold
        )
        sims = [out["daily", m].loc[r.Index, "p_liquidatable"] for m in models]
        cells = [probability(v, n_check) for v in sims]
        rows.append([f"{r.ltv:.0%}", r.horizon_days, f"{past:.2%}", *cells])
    rep.table(["LTV", "Days", "History", *models], rows)
    rep.add(
        f"The history covers {len(closes):,} daily closes. Its windows overlap, so it holds only "
        f"about {len(closes) // 30} separate 30-day periods, and ETH rose from "
        f"{closes.iloc[0]:,.0f} to {closes.iloc[-1]:,.0f} USD over the sample while the models "
        "assume no growth. The comparison is a sanity check, not a test."
    )
    rep.add()
    rep.add(
        "Limitations: volatility is constant, but real volatility clusters, so risk is overstated "
        "in calm periods and understated in stressed ones; one liquidation closes the whole loan, "
        "while Aave V3 usually limits a liquidation to 50% of the debt unless the health factor "
        "is at or below 0.95 or the position is small; slippage is a fixed number and does not "
        "grow with the size of the sale or with other liquidations; interest, gas costs, oracle "
        "errors and USDC losing its peg are ignored; the borrower never adds collateral or "
        "repays; results are for one loan, not a portfolio of loans that fail together."
    )
    rep.add()


def readme_lending(rep: Report, out: dict, models: dict) -> None:
    """Add the loan results to the README block."""
    rare = out["grid", "Merton, rare jumps"].set_index(["ltv", "horizon_days"])
    n_paths = 100_000
    block = Report()
    block.add(
        f"Chance that an ETH-backed loan is liquidated, and expected bad debt, by starting LTV "
        f"(Merton model with at most {RARE_JUMPS} jumps a year, {BASE['delay_steps']} hour delay, "
        f"{BASE['slippage']:.0%} slippage; 1 bp is 0.01% of the loan):"
    )
    block.add()
    rows = []
    for ltv in LTV_TABLE:
        last = rare.loc[(ltv, 30)]
        debt = basis_points(last["bad_debt"], last["bad_debt_se"], int(last["n_bad_debt"]))
        chances = [probability(rare.loc[(ltv, h), "p_liquidated"], n_paths) for h in HORIZONS]
        rows.append([f"{ltv:.0%}", *chances, debt.split(" (")[0]])
    block.table(
        ["Starting LTV", *(f"{h}-day chance" for h in HORIZONS), "30-day bad debt (bp)"], rows
    )
    limits = [max_ltv_within_budget(out["grid", m], 30, 0.05) for m in models]
    pairs = ", ".join(f"{v:.0%} ({m})" for m, v in zip(models, limits, strict=True) if v)
    crash = float(bad_debt_after_liquidation(BASE_LTV / 0.7, AAVE_V3_WETH))
    gbm_events = int(out["grid", "GBM"]["n_bad_debt"].sum())
    slip = {s: out["slip", s].iloc[0]["bad_debt"] * 1e4 for s in (0.01, 0.05)}
    block.add(
        f"- Highest starting LTV with at most a 5% chance of liquidation in 30 days: {pairs}."
    )
    block.add(
        f"- GBM produced {gbm_events or 'no'} bad-debt events. That is a property of a model "
        "without jumps, not evidence of safety."
    )
    block.add(
        f"- At {BASE_LTV:.0%} LTV, raising slippage from 1% to 5% moves 30-day bad debt from "
        f"{slip[0.01]:.0f} to {slip[0.05]:.0f} bp, because above "
        f"{AAVE_V3_WETH.max_profitable_slippage:.2%} liquidators lose money and stop acting."
    )
    block.add(
        f"- An instant 30% fall in ETH leaves {crash:.1%} of a {BASE_LTV:.0%} LTV loan unpaid. "
        "This needs no price model."
    )
    rep.readme += block.lines


def write_readme_block(rep: Report) -> None:
    """Replace the block between the CRYPTO markers in README.md."""
    readme = ROOT / "README.md"
    start, end = "<!-- CRYPTO:START -->", "<!-- CRYPTO:END -->"
    head, rest = readme.read_text().split(start, 1)
    tail = rest.split(end, 1)[1]
    intro = (
        f"Generated by `scripts/validate_crypto.py`: **{rep.passed} checks passed, {rep.failed} "
        "failed**. Full tables in [docs/crypto_defi.md](docs/crypto_defi.md).\n"
    )
    body = "\n".join([intro, *rep.readme]).rstrip()
    readme.write_text(f"{head}{start}\n{body}\n{end}{tail}")


def plot_lending(rep: Report, out: dict, models: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4))
    rare = out["grid", "Merton, rare jumps"]
    for h, colour in zip(HORIZONS, (GREEN, ORANGE, BLUE), strict=True):
        r = rare[rare["horizon_days"] == h]
        label = f"{h} day" + ("s" if h > 1 else "")
        axes[0].plot(r["ltv"] * 100, r["p_liquidated"] * 100, color=colour, label=label)
    axes[0].set_title("Chance of liquidation (rare-jump model)", loc="left", fontsize=10)
    axes[0].set_ylabel("Probability (%)")
    for name, colour in zip(models, (GREEN, ORANGE, BLUE), strict=True):
        g = out["grid", name]
        r = g[g["horizon_days"] == 30]
        axes[1].plot(r["ltv"] * 100, r["bad_debt"] * 1e4, color=colour, label=name)
    axes[1].set_title("Expected bad debt over 30 days", loc="left", fontsize=10)
    axes[1].set_ylabel("Basis points of the loan")
    for ax in axes:
        ax.set_xlabel("Starting LTV (%)")
        ax.legend(frameon=False, fontsize=8)
    savefig(fig, "defi_ltv_sweep.png")
    rep.add("![Liquidation risk by starting LTV](img/defi_ltv_sweep.png)")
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
    lending_risk(rep)
    rep.lines.insert(4, f"**Result: {rep.passed} checks passed, {rep.failed} failed.**\n")
    out = ROOT / "docs" / "crypto_defi.md"
    out.write_text("\n".join(rep.lines).rstrip() + "\n")
    write_readme_block(rep)
    print(f"wrote {out}: {rep.passed} passed, {rep.failed} failed")
    return 1 if rep.failed else 0


if __name__ == "__main__":
    sys.exit(main())
