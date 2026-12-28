import math

import numpy as np
import pytest
from scipy import stats

from mc_risk.analytic import prob_hit_lower_barrier, prob_hit_lower_barrier_discrete
from mc_risk.defi import (
    AAVE_V3_WETH,
    GbmModel,
    LendingMarket,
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
from mc_risk.defi.lending import _loan_outcomes

# Round numbers so the examples can be worked by hand.
EASY = LendingMarket(
    max_ltv=0.75, liquidation_threshold=0.80, liquidation_bonus=0.10, protocol_fee=0.0
)


def outcome(prices, ltv, delay=0, slippage=0.0, market=EASY):
    able, closed, bad = _loan_outcomes(np.array([prices]), ltv, market, delay, slippage)
    return bool(able[0]), bool(closed[0]), float(bad[0])


# ------------------------------------------------------------------ closed form
def test_first_passage_without_log_drift_is_twice_the_normal_tail():
    sigma, t = 0.8, 30 / 365
    expected = 2 * stats.norm.cdf(math.log(0.9) / (sigma * math.sqrt(t)))
    assert prob_hit_lower_barrier(1, 0.9, 0.5 * sigma**2, sigma, t) == pytest.approx(expected)


def test_first_passage_limits():
    assert prob_hit_lower_barrier(1, 1.0, 0, 0.8, 0.1) == 1.0
    assert prob_hit_lower_barrier(1, 0.5, 0, 0.8, 1e-4) == pytest.approx(0.0, abs=1e-12)
    # As t grows with nu < 0 the barrier is hit for certain.
    assert prob_hit_lower_barrier(1, 0.5, 0, 0.8, 500) == pytest.approx(1.0, abs=1e-6)
    continuous = prob_hit_lower_barrier(1, 0.9, 0, 0.8, 7 / 365)
    hourly = prob_hit_lower_barrier(1, 0.9, 0, 0.8, 7 / 365, n_monitor=168)
    daily = prob_hit_lower_barrier(1, 0.9, 0, 0.8, 7 / 365, n_monitor=7)
    assert daily < hourly < continuous


def test_discrete_probability_with_one_and_two_checks():
    sigma, t = 0.8, 2 / 365
    b, sd = math.log(0.95), sigma * math.sqrt(1 / 365)
    mean = -0.5 * sigma**2 / 365
    one = prob_hit_lower_barrier_discrete(1, 0.95, 0, sigma, 1 / 365, 1)
    assert one == pytest.approx(stats.norm.cdf((b - mean) / sd), abs=1e-4)
    # Two checks: P(X1 > b, X1 + X2 > b) is a bivariate normal probability.
    cov = sd**2 * np.array([[1.0, 1.0], [1.0, 2.0]])
    survive = stats.multivariate_normal(-np.array([mean, 2 * mean]), cov).cdf([-b, -b])
    two = prob_hit_lower_barrier_discrete(1, 0.95, 0, sigma, t, 2)
    assert two == pytest.approx(1 - survive, abs=1e-4)


def test_bgk_correction_is_close_to_the_exact_discrete_probability():
    args = (1, 0.75 / 0.84, 0, 0.8, 7 / 365)
    exact = prob_hit_lower_barrier_discrete(*args, 168)
    assert prob_hit_lower_barrier(*args, n_monitor=168) == pytest.approx(exact, rel=0.005)
    assert abs(prob_hit_lower_barrier(*args) - exact) > 0.015  # no correction


@pytest.mark.parametrize("model", [GbmModel(0.8), MertonModel(0.8, 0.0, -0.1, 0.1)])
def test_simulated_liquidation_probability_matches_exact_discrete_value(model):
    """GBM, and Merton with the jumps switched off, against numerical integration.

    Reference and sample size note: the first version used 100,000 paths, the BGK
    approximation and a 1% level per cell. It failed at LTV 0.6 over 7 days. With
    4,000,000 independent paths the simulation agreed with the exact value in every
    cell (within 1.5 standard errors) while BGK was measurably low. The reference is
    now exact, and the 1% level is shared across the nine cells.
    """
    n = 200_000
    res = simulate_liquidation_risk(model, [0.6, 0.75, 0.81], [1, 7, 30], n_paths=n, seed=11)
    for row in res.itertuples():
        barrier = row.ltv / AAVE_V3_WETH.liquidation_threshold
        days = row.horizon_days
        ref = prob_hit_lower_barrier_discrete(1, barrier, 0, 0.8, days / 365, 24 * days)
        hits = round(row.p_liquidatable * n)
        assert stats.binomtest(hits, n, ref).pvalue > 0.01 / len(res), (row.ltv, days)


def test_uncorrected_formula_is_measurably_wrong():
    n = 100_000
    res = simulate_liquidation_risk(GbmModel(0.8), [0.8], [7], n_paths=n, seed=12).iloc[0]
    ref = prob_hit_lower_barrier(1, 0.8 / 0.84, 0, 0.8, 7 / 365)
    assert (ref - res["p_liquidatable"]) / res["p_liquidatable_se"] > 10


# ------------------------------------------------------------- loan arithmetic
def test_loan_example_by_hand():
    loan = Loan(collateral=10, debt=12_000)  # 10 ETH at 2,000 USD
    assert loan.ltv(2000) == pytest.approx(0.60)
    assert loan.health_factor(2000, EASY) == pytest.approx(16_000 / 12_000)
    assert loan.liquidation_price(EASY) == pytest.approx(1500)
    assert loan.health_factor(1500, EASY) == pytest.approx(1.0)


def test_bad_debt_by_hand():
    # Collateral 105, debt 100: a liquidator owed a 10% bonus repays 105 / 1.1 = 95.45.
    assert bad_debt_after_liquidation(100 / 105, EASY) == pytest.approx(1 - 105 / 110)
    assert bad_debt_after_liquidation(0.90, EASY) == 0.0  # 111.1 covers 110
    assert bad_debt_after_liquidation(EASY.bad_debt_ltv, EASY) == pytest.approx(0.0, abs=1e-12)


def test_break_even_slippage_uses_the_net_bonus():
    assert AAVE_V3_WETH.net_bonus == pytest.approx(0.04)
    s = AAVE_V3_WETH.max_profitable_slippage
    assert (1 + AAVE_V3_WETH.net_bonus) * (1 - s) == pytest.approx(1.0)


# ------------------------------------------------ liquidation timing (LTV 0.72: trigger at 0.90)
def test_liquidation_without_delay_uses_the_trigger_price():
    assert outcome([1.0, 0.95, 0.89, 0.50], 0.72) == (True, True, 0.0)
    assert outcome([1.0, 0.95, 0.91, 0.92], 0.72) == (False, False, 0.0)


def test_delay_lets_the_price_fall_further():
    # Unsafe at step 1, executed one step later at 0.60: LTV is 1.2, so 1 - 1/(1.2 * 1.1) is lost.
    able, closed, bad = outcome([1.0, 0.89, 0.60, 0.60], 0.72, delay=1)
    assert able and closed and bad == pytest.approx(1 - 1 / 1.32)


def test_recovery_during_the_delay_avoids_liquidation():
    assert outcome([1.0, 0.89, 0.95, 0.95], 0.72, delay=1) == (True, False, 0.0)


def test_a_riskier_loan_can_leave_less_bad_debt():
    # A small dip closes the 0.76 loan (trigger 0.95) before the crash. The 0.72 loan
    # (trigger 0.90) survives the dip and is caught by the crash.
    prices = [1.0, 0.93, 0.60]
    assert outcome(prices, 0.76) == (True, True, 0.0)
    assert outcome(prices, 0.72)[2] == pytest.approx(1 - 1 / 1.32)


def test_steps_after_the_horizon_only_execute_and_never_trigger():
    # With delay 1 the last price is past the horizon.
    assert outcome([1.0, 0.95, 0.95, 0.10], 0.72, delay=1) == (False, False, 0.0)
    able, closed, bad = outcome([1.0, 0.95, 0.89, 0.60], 0.72, delay=1)
    assert able and closed and bad == pytest.approx(1 - 1 / 1.32)


def test_unprofitable_slippage_leaves_the_loan_open():
    slip = 0.10  # above 1 - 1/1.1, so liquidators stay away
    able, closed, bad = outcome([1.0, 0.89, 0.60], 0.72, slippage=slip)
    assert able and not closed and bad == pytest.approx(1 - 0.60 * 0.9 / 0.72)
    assert outcome([1.0, 0.60, 0.95], 0.72, slippage=slip) == (True, False, 0.0)  # recovered


# ------------------------------------------------------------------ simulation
def test_risk_rises_with_ltv_and_horizon_and_is_reproducible():
    model = MertonModel(0.6, 12, -0.05, 0.15)
    args = (model, [0.5, 0.65, 0.8], [1, 7, 30])
    a = simulate_liquidation_risk(*args, n_paths=20_000, seed=3)
    assert a.equals(simulate_liquidation_risk(*args, n_paths=20_000, seed=3))
    p = a.pivot(index="ltv", columns="horizon_days", values="p_liquidatable").to_numpy()
    assert (np.diff(p, axis=0) >= 0).all() and (np.diff(p, axis=1) >= 0).all()
    assert (a["p_liquidated"] <= a["p_liquidatable"]).all()


def test_invalid_inputs_are_rejected():
    with pytest.raises(ValueError, match="liquidation threshold"):
        simulate_liquidation_risk(GbmModel(0.8), [0.9])
    with pytest.raises(ValueError, match="delay"):
        simulate_liquidation_risk(GbmModel(0.8), [0.5], delay_steps=-1)
    with pytest.raises(ValueError, match="max_ltv"):
        LendingMarket(0.9, 0.8, 0.05, 0.1)


def test_ltv_limit_respects_the_budget():
    res = simulate_liquidation_risk(GbmModel(0.8), [0.4, 0.5, 0.6, 0.7], [30], n_paths=20_000)
    limit = max_ltv_within_budget(res, 30, 0.05)
    row = res[res["ltv"] == limit].iloc[0]
    assert row["p_liquidated"] <= 0.05
    assert max_ltv_within_budget(res, 30, 0.0) is None


def test_historical_frequency_by_hand():
    # LTV 0.72 and threshold 0.80 trigger on a fall below 90% of the starting price.
    closes = np.array([100.0, 95.0, 85.0, 100.0])
    # Two-day windows: 100 -> 85 triggers, 95 -> 85 triggers.
    assert historical_breach_frequency(closes, 0.72, 2, 0.80) == 1.0
    # One-day windows: 0.95 no, 0.895 yes, 1.18 no.
    assert historical_breach_frequency(closes, 0.72, 1, 0.80) == pytest.approx(1 / 3)


# ----------------------------------------------------------------- calibration
def test_merton_likelihood_reduces_to_normal_without_jumps():
    x = np.random.default_rng(0).normal(0.001, 0.04, 500)
    ll = merton_log_likelihood(x, 0.001, 0.04 * math.sqrt(365), 1e-12, 0.0, 0.1)
    assert ll == pytest.approx(stats.norm.logpdf(x, 0.001, 0.04).sum(), rel=1e-8)


def test_merton_fit_recovers_known_parameters():
    true = MertonModel(sigma=0.5, lam=20, mu_j=-0.05, delta=0.10)
    path = true.paths(10_000 / 365, 10_000, 1, np.random.default_rng(5))[0]
    x = np.diff(np.log(path))
    fit = fit_merton(x)
    assert fit.sigma == pytest.approx(0.5, rel=0.03)
    assert fit.lam == pytest.approx(20, rel=0.2)
    assert fit.mu_j == pytest.approx(-0.05, abs=0.02)
    assert fit.delta == pytest.approx(0.10, rel=0.10)
    assert fit.total_vol == pytest.approx(fit_gbm(x).sigma, rel=0.03)
    assert fit_merton(x, max_lam=5).lam <= 5.0001
