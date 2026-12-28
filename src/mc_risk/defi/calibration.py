"""Fit GBM and Merton jump-diffusion price models to daily returns.

The fitted average return is thrown away. It cannot be estimated reliably from
a few years of data, so ``mu`` (the expected price growth rate) is an explicit
assumption that defaults to zero.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from scipy import optimize, special

from mc_risk.models import gbm_paths, merton_paths


class PriceModel(Protocol):
    def paths(self, t: float, n_steps: int, n_paths: int, rng: np.random.Generator) -> np.ndarray:
        """Prices relative to a starting price of 1, shape (n_paths, n_steps + 1)."""


@dataclass(frozen=True)
class GbmModel:
    """GBM with annualized volatility ``sigma``."""

    sigma: float
    mu: float = 0.0

    def paths(self, t: float, n_steps: int, n_paths: int, rng: np.random.Generator) -> np.ndarray:
        return gbm_paths(1.0, self.mu, self.sigma, t, n_steps, n_paths, seed=rng)


@dataclass(frozen=True)
class MertonModel:
    """Diffusion ``sigma`` plus ``lam`` jumps a year with log size N(mu_j, delta^2)."""

    sigma: float
    lam: float
    mu_j: float
    delta: float
    mu: float = 0.0

    @property
    def total_vol(self) -> float:
        """Annualized volatility from diffusion and jumps together."""
        return math.sqrt(self.sigma**2 + self.lam * (self.mu_j**2 + self.delta**2))

    def paths(self, t: float, n_steps: int, n_paths: int, rng: np.random.Generator) -> np.ndarray:
        return merton_paths(
            1.0,
            self.mu,
            self.sigma,
            self.lam,
            self.mu_j,
            self.delta,
            t,
            n_steps,
            n_paths,
            seed=rng,
        )


def fit_gbm(log_returns: np.ndarray, periods_per_year: int = 365) -> GbmModel:
    """Volatility from the sample standard deviation of log returns."""
    return GbmModel(float(np.std(log_returns, ddof=1) * math.sqrt(periods_per_year)))


def merton_log_likelihood(
    log_returns: np.ndarray,
    mean: float,
    sigma: float,
    lam: float,
    mu_j: float,
    delta: float,
    periods_per_year: int = 365,
    max_jumps: int = 15,
) -> float:
    """Log-likelihood of iid log returns that are a Poisson mixture of normals.

    ``mean`` is the per-period mean with no jump. Given n jumps in a period the
    return is N(mean + n mu_j, sigma^2 dt + n delta^2).
    """
    dt = 1.0 / periods_per_year
    n = np.arange(max_jumps + 1)
    log_weight = special.xlogy(n, lam * dt) - lam * dt - special.gammaln(n + 1)
    var = sigma**2 * dt + n * delta**2
    gap = np.asarray(log_returns)[:, None] - mean - n * mu_j
    log_density = -0.5 * (np.log(2 * np.pi * var) + gap**2 / var)
    return float(special.logsumexp(log_weight + log_density, axis=1).sum())


def fit_merton(
    log_returns: np.ndarray, periods_per_year: int = 365, max_lam: float | None = None
) -> MertonModel:
    """Maximum-likelihood jump diffusion, best of several starting points.

    Args:
        max_lam: upper limit on jumps per year. The default is one per period:
            beyond that, the data cannot tell a jump from ordinary volatility.
            A low limit forces jumps to be rare and large, which usually fits
            typical days worse but represents crashes better.
    """
    max_lam = float(periods_per_year if max_lam is None else max_lam)
    x = np.asarray(log_returns, dtype=float)
    ann = math.sqrt(periods_per_year)
    sd = float(x.std(ddof=1))
    bounds = [
        (-3 * sd, 3 * sd),
        (math.log(0.05 * sd * ann), math.log(2 * sd * ann)),
        (math.log(max_lam / 1000), math.log(max_lam)),
        (-10 * sd, 10 * sd),
        (math.log(0.1 * sd), math.log(10 * sd)),
    ]

    def objective(p: np.ndarray) -> float:
        mean, log_sigma, log_lam, mu_j, log_delta = p
        ll = merton_log_likelihood(
            x,
            mean,
            math.exp(log_sigma),
            math.exp(log_lam),
            mu_j,
            math.exp(log_delta),
            periods_per_year,
        )
        return -ll / x.size

    fits = []
    for lam0 in (max_lam / 50, max_lam / 10, max_lam / 3):
        for delta0 in (1.0, 3.0):
            start = [x.mean(), math.log(0.7 * sd * ann), math.log(lam0), 0.0, math.log(delta0 * sd)]
            fits.append(optimize.minimize(objective, start, method="L-BFGS-B", bounds=bounds))
    best = min(fits, key=lambda f: f.fun)
    _, log_sigma, log_lam, mu_j, log_delta = best.x
    return MertonModel(math.exp(log_sigma), math.exp(log_lam), float(mu_j), math.exp(log_delta))
