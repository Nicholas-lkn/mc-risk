"""Probability that a GBM price touches a lower barrier before a horizon."""

from __future__ import annotations

import math

import numpy as np
from scipy.signal import fftconvolve
from scipy.stats import norm

from mc_risk.analytic.barrier import bgk_adjusted_barrier


def prob_hit_lower_barrier(
    s0: float, barrier: float, mu: float, sigma: float, t: float, n_monitor: int | None = None
) -> float:
    """P(min S <= barrier over [0, t]) for dS = mu S dt + sigma S dW.

    With b = ln(barrier / s0) < 0 and nu = mu - sigma^2 / 2, the reflection
    principle gives

        N((b - nu t) / (sigma sqrt t)) + exp(2 nu b / sigma^2) N((b + nu t) / (sigma sqrt t)).

    Args:
        n_monitor: if given, the price is only checked at this many equally
            spaced times. The barrier is then moved down with the
            Broadie-Glasserman-Kou correction, which is an approximation.
    """
    if n_monitor is not None:
        barrier = bgk_adjusted_barrier(barrier, sigma, t, n_monitor)
    if s0 <= barrier:
        return 1.0
    b = math.log(barrier / s0)
    nu = mu - 0.5 * sigma**2
    vol = sigma * math.sqrt(t)
    reflected = math.exp(2 * nu * b / sigma**2) * norm.cdf((b + nu * t) / vol)
    return float(norm.cdf((b - nu * t) / vol) + reflected)


def prob_hit_lower_barrier_discrete(
    s0: float, barrier: float, mu: float, sigma: float, t: float, n_monitor: int, per_sd: int = 20
) -> float:
    """Same probability with the price checked at ``n_monitor`` times, by numerical integration.

    The density of the log price on paths that have not yet crossed is carried
    from one check to the next: spread it with the normal step density, then
    discard everything at or below the barrier. What has been lost by the end is
    the hitting probability. Unlike the Broadie-Glasserman-Kou shift this has no
    modelling error, only grid error, which shrinks as ``per_sd`` (grid points
    per one-step standard deviation) grows.
    """
    if s0 <= barrier:
        return 1.0
    step_sd = sigma * math.sqrt(t / n_monitor)
    step_mean = (mu - 0.5 * sigma**2) * t / n_monitor
    h = step_sd / per_sd
    low = math.log(barrier / s0)
    high = 10 * sigma * math.sqrt(t) + abs(step_mean) * n_monitor
    x = low + (np.arange(math.ceil((high - low) / h)) + 0.5) * h
    alive = norm.pdf(x, step_mean, step_sd)
    offsets = np.arange(-10 * per_sd, 10 * per_sd + 1) * h
    kernel = norm.pdf(offsets, step_mean, step_sd) * h
    for _ in range(n_monitor - 1):
        # "full" then trim: "same" would centre on the kernel if the grid were shorter than it.
        alive = fftconvolve(alive, kernel, "full")[10 * per_sd : 10 * per_sd + x.size]
    return float(min(max(1.0 - alive.sum() * h, 0.0), 1.0))
