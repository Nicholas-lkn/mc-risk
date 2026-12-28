"""Liquidation risk of an overcollateralized loan: ETH collateral, USDC debt.

USDC is taken to be worth exactly 1 USD. Fractions are used throughout, so an
LTV of 0.75 means 75%.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from mc_risk.defi.calibration import PriceModel

DAYS_PER_YEAR = 365


@dataclass(frozen=True)
class LendingMarket:
    """Risk settings a lending protocol applies to one collateral asset.

    Attributes:
        max_ltv: largest debt / collateral value allowed when borrowing.
        liquidation_threshold: debt / collateral value above which the loan can be liquidated.
        liquidation_bonus: extra collateral a liquidator is given per dollar of debt repaid.
        protocol_fee: share of that bonus kept by the protocol.
    """

    max_ltv: float
    liquidation_threshold: float
    liquidation_bonus: float
    protocol_fee: float
    source: str = ""
    as_of: str = ""

    def __post_init__(self) -> None:
        if not 0 < self.max_ltv <= self.liquidation_threshold < 1:
            raise ValueError("need 0 < max_ltv <= liquidation_threshold < 1")
        if self.liquidation_bonus < 0 or not 0 <= self.protocol_fee <= 1:
            raise ValueError("need liquidation_bonus >= 0 and 0 <= protocol_fee <= 1")

    @property
    def net_bonus(self) -> float:
        """Bonus left for the liquidator after the protocol's share."""
        return self.liquidation_bonus * (1 - self.protocol_fee)

    @property
    def max_profitable_slippage(self) -> float:
        """Slippage at which a liquidator breaks even: (1 + net bonus)(1 - slippage) = 1."""
        return 1 - 1 / (1 + self.net_bonus)

    @property
    def bad_debt_ltv(self) -> float:
        """LTV above which seized collateral no longer covers the debt plus the bonus."""
        return 1 / (1 + self.liquidation_bonus)


AAVE_V3_WETH = LendingMarket(
    max_ltv=0.81,
    liquidation_threshold=0.84,
    liquidation_bonus=0.05,
    protocol_fee=0.20,
    source=(
        "Aave V3 Ethereum Core, WETH reserve, Pool.getConfiguration at "
        "0x87870Bca3F3fD6335C3F4ce8392D69350B4fA4E2, block 26725891"
    ),
    as_of="2026-12-28 UTC",
)


@dataclass(frozen=True)
class Loan:
    """A loan of ``debt`` USDC against ``collateral`` ETH."""

    collateral: float
    debt: float

    def ltv(self, price: float) -> float:
        """Debt divided by collateral value. Rises when ETH falls."""
        return self.debt / (self.collateral * price)

    def health_factor(self, price: float, market: LendingMarket) -> float:
        """Collateral value times the threshold, over debt. Below 1 the loan can be liquidated."""
        return self.collateral * price * market.liquidation_threshold / self.debt

    def liquidation_price(self, market: LendingMarket) -> float:
        """ETH price at which the health factor is exactly 1."""
        return self.debt / (self.collateral * market.liquidation_threshold)


def bad_debt_after_liquidation(ltv: np.ndarray, market: LendingMarket) -> np.ndarray:
    """Unpaid share of the debt after one full liquidation at the given LTV.

    A liquidator repaying R receives collateral worth R (1 + bonus). Collateral
    is limited, so R is at most collateral value / (1 + bonus).
    """
    return np.maximum(1 - 1 / (np.asarray(ltv) * (1 + market.liquidation_bonus)), 0.0)


def _loan_outcomes(
    prices: np.ndarray, ltv0: float, market: LendingMarket, delay: int, slippage: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-path (ever liquidatable, liquidated, bad debt as a share of the loan).

    ``prices`` are relative to the starting price and include ``delay`` extra
    steps after the horizon. A loan first seen below a health factor of 1 at step
    i is liquidated at step i + delay, at that step's price, provided it is still
    below 1. If it has recovered, the wait starts again at the next step below 1.
    """
    n_paths = prices.shape[0]
    horizon = prices.shape[1] - 1 - delay
    unsafe = prices < ltv0 / market.liquidation_threshold
    liquidatable = unsafe[:, : horizon + 1].any(axis=1)
    bad_debt = np.zeros(n_paths)
    if slippage >= market.max_profitable_slippage:
        # Nobody liquidates at a loss. Loans still unsafe at the horizon are valued as if
        # their collateral were sold then, at the slipped price.
        value = prices[:, horizon] * (1 - slippage) / ltv0
        stuck = unsafe[:, horizon]
        bad_debt[stuck] = np.maximum(1 - value[stuck], 0.0)
        return liquidatable, np.zeros(n_paths, dtype=bool), bad_debt
    executed = unsafe[:, : horizon + 1] & unsafe[:, delay:]
    liquidated = executed.any(axis=1)
    step = executed.argmax(axis=1)[liquidated] + delay
    sale_price = prices[liquidated, step]
    bad_debt[liquidated] = bad_debt_after_liquidation(ltv0 / sale_price, market)
    return liquidatable, liquidated, bad_debt


def simulate_liquidation_risk(
    model: PriceModel,
    ltvs: Sequence[float],
    horizons_days: Sequence[int] = (1, 7, 30),
    market: LendingMarket = AAVE_V3_WETH,
    *,
    delay_steps: int = 1,
    slippage: float = 0.01,
    steps_per_day: int = 24,
    n_paths: int = 100_000,
    seed: int = 0,
    batch: int = 10_000,
) -> pd.DataFrame:
    """Liquidation probability and expected bad debt for each starting LTV and horizon.

    Every LTV and horizon reads the same simulated paths, so differences between
    rows are not blurred by independent sampling noise. The rows are therefore
    correlated with each other.

    Returns:
        One row per (ltv, horizon_days). Probabilities and bad debt are
        fractions; bad debt is a share of the amount lent. ``*_se`` columns are
        standard errors and ``n_bad_debt`` counts paths with any bad debt.
    """
    if not all(0 < x < market.liquidation_threshold for x in ltvs):
        raise ValueError("every starting LTV must be positive and below the liquidation threshold")
    if delay_steps < 0 or not 0 <= slippage < 1:
        raise ValueError("need delay_steps >= 0 and 0 <= slippage < 1")
    rng = np.random.default_rng(seed)
    n_steps = max(horizons_days) * steps_per_day + delay_steps
    keys = [(ltv, h) for ltv in ltvs for h in horizons_days]
    # Running sums per key: liquidatable, liquidated, paths with bad debt, bad debt, its square.
    sums = {key: np.zeros(5) for key in keys}
    done = 0
    while done < n_paths:
        size = min(batch, n_paths - done)
        paths = model.paths(n_steps / steps_per_day / DAYS_PER_YEAR, n_steps, size, rng)
        for ltv, h in keys:
            window = paths[:, : h * steps_per_day + delay_steps + 1]
            able, closed, bad = _loan_outcomes(window, ltv, market, delay_steps, slippage)
            sums[ltv, h] += (able.sum(), closed.sum(), (bad > 0).sum(), bad.sum(), (bad**2).sum())
        done += size
    rows = []
    for (ltv, h), total in sums.items():
        p_able, p_closed, _, mean_bad, mean_sq = total / n_paths
        rows.append(
            {
                "ltv": ltv,
                "horizon_days": h,
                "p_liquidatable": p_able,
                "p_liquidatable_se": np.sqrt(p_able * (1 - p_able) / n_paths),
                "p_liquidated": p_closed,
                "p_liquidated_se": np.sqrt(p_closed * (1 - p_closed) / n_paths),
                "bad_debt": mean_bad,
                "bad_debt_se": np.sqrt(max(mean_sq - mean_bad**2, 0.0) / n_paths),
                "n_bad_debt": int(total[2]),
            }
        )
    return pd.DataFrame(rows)


def max_ltv_within_budget(results: pd.DataFrame, horizon_days: int, budget: float) -> float | None:
    """Largest simulated LTV whose liquidation probability stays within ``budget``.

    Uses the upper end of a 95% interval, so sampling noise cannot make a limit
    look safe. Returns None if no simulated LTV qualifies.
    """
    rows = results[results["horizon_days"] == horizon_days]
    upper = rows["p_liquidated"] + 1.96 * rows["p_liquidated_se"]
    ok = rows.loc[upper <= budget, "ltv"]
    return float(ok.max()) if len(ok) else None


def historical_breach_frequency(
    closes: np.ndarray, ltv: float, days: int, threshold: float
) -> float:
    """Share of past start dates from which a loan would have become liquidatable.

    Uses daily closes only and overlapping windows, so the sample is much
    smaller than the number of start dates suggests.
    """
    closes = np.asarray(closes, dtype=float)
    windows = np.lib.stride_tricks.sliding_window_view(closes, days + 1)
    return float((windows.min(axis=1) < windows[:, 0] * ltv / threshold).mean())
