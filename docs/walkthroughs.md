# Walkthroughs

Five short examples, each done in the app and then in Python. Seeds are fixed, so you should get
the same prices; only the runtimes will differ. The screenshots are of the app itself.

Set up once from the repository root:

```bash
uv sync --all-extras
uv run streamlit run src/mc_risk/app/streamlit_app.py   # opens http://localhost:8501
```

To run a Python example, save it to a file and use `uv run python example.py`.

1. [Price a European call and shrink the error](#1-price-a-european-call-and-shrink-the-error)
2. [Price a barrier option without falling for the formula](#2-price-a-barrier-option-without-falling-for-the-formula)
3. [Catch a confidence interval that is wrong](#3-catch-a-confidence-interval-that-is-wrong)
4. [Value early exercise](#4-value-early-exercise)
5. [Measure portfolio risk and test the model](#5-measure-portfolio-risk-and-test-the-model)

## 1. Price a European call and shrink the error

**In the app:** open the Pricer tab, keep the defaults (GBM, European call, 65,536 paths) and
change Method from `plain` to `sobol`.

![Pricer tab with a European call priced by Sobol sampling](img/app/european-sobol.png)

The green bar compares the estimate with the exact Black-Scholes price. The chart repeats the
pricing at growing path counts: the band is the 99% interval and the dashed line is the exact price.

**In Python:** the same option with all four sampling methods.

```python
from mc_risk import price_european, variance_reduction_factor
from mc_risk.analytic import bs_price

args = dict(s0=100, k=100, r=0.03, sigma=0.2, t=1.0, q=0.01, n_paths=2**16, seed=0)
exact = bs_price(100, 100, 0.03, 0.2, 1.0, "call", 0.01)
plain = price_european(**args, method="plain")

print(f"Black-Scholes  {exact:.4f}")
for method in ("plain", "antithetic", "control", "sobol"):
    res = price_european(**args, method=method)
    vrf = variance_reduction_factor(plain, res)
    print(f"{method:<13}  {res.price:.4f}  +/- {res.std_error:.5f}  {vrf:8,.1f}x less variance")
```

Output:

```text
Black-Scholes  8.8273
plain          8.8506  +/- 0.05332       1.0x less variance
antithetic     8.8135  +/- 0.04061       1.7x less variance
control        8.8227  +/- 0.02268       5.5x less variance
sobol          8.8266  +/- 0.00116   2,096.1x less variance
```

All four agree with the exact price. For the same number of paths, Sobol has about 2,000 times
less variance here, so its standard error is about 46 times smaller. More in
[note 2](notes/02_variance_reduction.md).

## 2. Price a barrier option without falling for the formula

A down-and-out call dies if the stock touches the barrier. The textbook formula assumes the barrier
is watched continuously, but real contracts usually check it on set dates.

**In the app:** set Payoff to `Down-and-out call`. The defaults are a barrier of 90 checked on
50 dates.

![Pricer tab with a down-and-out call](img/app/barrier.png)

**In Python:** compare the simulation with the continuous formula, and with the same formula after
the Broadie-Glasserman-Kou shift, which moves the barrier to allow for the gaps between dates.

```python
from mc_risk import price_down_and_out_call
from mc_risk.analytic import bgk_adjusted_barrier, down_and_out_call

s0, k, barrier, r, sigma, t, q = 100, 100, 90, 0.03, 0.2, 1.0, 0.01
for dates in (12, 50, 250):
    mc = price_down_and_out_call(
        s0, k, barrier, r, sigma, t, q=q, n_monitor=dates, n_paths=2**16, seed=0
    )
    continuous = down_and_out_call(s0, k, barrier, r, sigma, t, q)
    shift = bgk_adjusted_barrier(barrier, sigma, t, dates)
    shifted = down_and_out_call(s0, k, shift, r, sigma, t, q)
    print(
        f"{dates:>3} dates  MC {mc.price:.3f} +/- {mc.std_error:.3f}"
        f"  continuous {continuous:.3f} ({(mc.price - continuous) / mc.std_error:+.1f} SE)"
        f"  shifted {shifted:.3f} ({(mc.price - shifted) / mc.std_error:+.1f} SE)"
    )
```

Output:

```text
 12 dates  MC 8.060 +/- 0.053  continuous 7.228 (+15.6 SE)  shifted 8.037 (+0.4 SE)
 50 dates  MC 7.642 +/- 0.053  continuous 7.228 (+7.8 SE)  shifted 7.683 (-0.8 SE)
250 dates  MC 7.368 +/- 0.052  continuous 7.228 (+2.7 SE)  shifted 7.447 (-1.5 SE)
```

`SE` is the distance in standard errors. The continuous formula prices the option too low, because
it knocks out paths that dipped below the barrier between dates. It is 7.8 standard errors away at
50 dates. The shifted formula stays within 1.5 in every row. More in [note 3](notes/03_exotics.md).

## 3. Catch a confidence interval that is wrong

A confidence interval measures random error only. If the simulation itself is biased, the interval
can be tight and still miss the true price.

**In the app:** set Model to `Heston`, `kappa` to 1, `xi` to 1 and time steps to 4.

![Heston with 4 time steps: the estimate misses the reference](img/app/heston-bias.png)

More paths narrow the band around the wrong number, and the bar turns yellow. Now set time steps
to 200:

![Heston with 200 time steps: the estimate matches the reference](img/app/heston-fixed.png)

**In Python:**

```python
from mc_risk import price_european_heston
from mc_risk.analytic import heston_price

params = dict(v0=0.04, r=0.03, kappa=1.0, theta=0.04, xi=1.0, rho=-0.7, t=1.0, q=0.01)
exact = heston_price(100, 100, **params)
print(f"semi-analytic  {exact:.4f}")
for steps in (4, 16, 64, 200):
    res = price_european_heston(100, 100, **params, n_steps=steps, n_paths=2**16, seed=0)
    verdict = "inside" if res.contains(exact) else "OUTSIDE"
    print(f"{steps:>3} steps      {res.price:.4f}  +/- {res.std_error:.4f}  {verdict} the 99% CI")
```

Output:

```text
semi-analytic  6.6313
  4 steps      9.1196  +/- 0.0473  OUTSIDE the 99% CI
 16 steps      7.3761  +/- 0.0346  OUTSIDE the 99% CI
 64 steps      6.7316  +/- 0.0304  OUTSIDE the 99% CI
200 steps      6.6256  +/- 0.0301  inside the 99% CI
```

The fix is more time steps, not more paths. These settings are deliberately hard: the variance
often sits near zero, where the Euler scheme is least accurate. More in
[note 4](notes/04_heston_merton.md).

## 4. Value early exercise

**In the app:** set Model to `GBM` and Payoff to `American put`. The method is Longstaff-Schwartz,
which estimates at each date whether holding or exercising is worth more.

![Pricer tab with an American put](img/app/american-put.png)

**In Python:** compare it with a binomial tree limited to the same 50 exercise dates, and with the
European put, which can only be exercised at the end.

```python
from mc_risk import price_american_lsm
from mc_risk.analytic import bs_price, crr_price

s0, k, r, sigma, t, q = 100, 100, 0.03, 0.2, 1.0, 0.01
lsm = price_american_lsm(s0, k, r, sigma, t, "put", q=q, n_steps=50, n_paths=2**16, seed=0)
tree = crr_price(s0, k, r, sigma, t, n_steps=2000, q=q, exercise_every=40)
european = bs_price(s0, k, r, sigma, t, "put", q)
print(f"Longstaff-Schwartz  {lsm.price:.4f} +/- {lsm.std_error:.4f}")
print(f"CRR tree            {tree:.4f}")
print(f"European put        {european:.4f}  (early exercise is worth {tree - european:.4f})")
```

Output:

```text
Longstaff-Schwartz  7.0910 +/- 0.0317
CRR tree            7.0580
European put        6.8669  (early exercise is worth 0.1911)
```

The simulation is about one standard error from the tree. The app shows a slightly different tree
price (7.0574) because it uses 1,000 steps instead of 2,000.

## 5. Measure portfolio risk and test the model

**In the app:** open the Risk tab and set Backtest method to `gaussian-mc`.

![Risk tab with VaR, a rolling backtest and stress scenarios](img/app/risk.png)

> **This example uses synthetic data**, as the yellow bar says, so that it runs without a download.
> None of its numbers, including the COVID and 2022 replays, describe the real market. For real
> prices run `uv run python scripts/download_data.py` and restart the app. Results on real data
> are in the [validation report](validation.md).

VaR is the loss that should be exceeded on only 1% of days. CVaR is the average loss on those days.
The backtest checks the claim: each red dot is a day that lost more than the model's VaR.

**In Python:**

```python
import numpy as np

from mc_risk.risk import (
    DEFAULT_WEIGHTS,
    PORTFOLIO,
    cad_returns,
    gaussian_mc_var,
    historical_var,
    rolling_backtest,
    student_t_mc_var,
    summarise_backtest,
    synthetic_prices,
)

returns = cad_returns(synthetic_prices(seed=0))[PORTFOLIO]  # or load_prices("data/prices.csv")
w = np.array([DEFAULT_WEIGHTS[ticker] for ticker in PORTFOLIO])
latest = returns.to_numpy()[-500:]

for model, name in (
    (historical_var, "historical"),
    (gaussian_mc_var, "gaussian-mc"),
    (student_t_mc_var, "student-t-mc"),
):
    v = model(latest, w, 0.99)
    bt = summarise_backtest(rolling_backtest(returns, w, name, 0.99, 500, 5000, seed=0), 0.99)
    print(
        f"{name:<13} VaR {v.var:.2%}  CVaR {v.cvar:.2%}"
        f"  exceedances {bt['exceedances']} vs {bt['expected']:.1f} expected"
        f"  Kupiec p = {bt['kupiec_p']:.3f}"
    )
```

Output:

```text
historical    VaR 2.53%  CVaR 3.50%  exceedances 17 vs 12.5 expected  Kupiec p = 0.224
gaussian-mc   VaR 2.28%  CVaR 2.60%  exceedances 23 vs 12.5 expected  Kupiec p = 0.007
student-t-mc  VaR 2.40%  CVaR 2.88%  exceedances 19 vs 12.5 expected  Kupiec p = 0.086
```

A small Kupiec p-value means the model was exceeded too often or too rarely to be luck. The
Gaussian model is rejected (23 exceedances against 12.5 expected) because it underestimates extreme
days. Historical simulation and the Student-t model are not rejected at the 5% level. More in
[note 6](notes/06_portfolio_risk.md).
