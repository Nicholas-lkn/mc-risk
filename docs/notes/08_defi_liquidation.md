# Note 8: Liquidation risk of an ETH-backed loan

Results are in the generated [crypto and DeFi risk report](../crypto_defi.md). This note covers the
method only.

**The loan.** A borrower locks `C` ETH as collateral and borrows `D` USDC. With ETH price `P`:

    LTV            = D / (C P)                  rises when ETH falls
    health factor  = C P * LT / D = LT / LTV    below 1 the loan can be liquidated
    trigger price  = D / (C * LT)

- **Maximum LTV** limits borrowing at the start. It does not cause liquidation.
- **Liquidation threshold (LT)** is the LTV at which liquidation is allowed. It sits above the
  maximum LTV so that a new loan is not liquidated by a tiny move.
- **Liquidation bonus (b)** is extra collateral for the liquidator, who repays `R` dollars of debt
  and receives collateral worth `R (1 + b)`. The protocol keeps a share of the bonus.

**Bad debt.** The collateral can repay at most `C P / (1 + b)`, so

    bad debt = max(D - C P / (1 + b), 0),   which is positive once LTV > 1 / (1 + b)

The gap between LT and `1 / (1 + b)` is the protocol's safety buffer. Bad debt needs the price to
cross the whole buffer before anyone can act.

**Delay and slippage.** Liquidation happens a fixed time after the trigger, at the later price, and
only if the loan is still unsafe. A liquidator sells the ETH at a price lowered by slippage `s` and
earns `(1 + b_net)(1 - s) - 1` per dollar. If that is not positive, nobody liquidates.

**Known answer.** Under GBM the loan is triggered when a Brownian motion with drift
`nu = mu - sigma^2 / 2` first reaches `a = ln(LTV / LT) < 0`. By the reflection principle:

    P(hit by T) = N((a - nu T) / (sigma sqrt T)) + exp(2 nu a / sigma^2) N((a + nu T) / (sigma sqrt T))

This assumes constant monitoring. A simulation that looks once an hour misses dips between looks,
so its probability is lower. The Broadie-Glasserman-Kou shift moves the barrier to allow for this.
It is an approximation, and with enough paths its error is visible at short horizons. The main
reference is therefore numerical integration of the surviving price density from one hourly check
to the next, which has grid error only.

**Which jump model?** Maximum likelihood picks the jump settings that best explain *all* days, and
most days are not crashes. On daily ETH data it chooses many small jumps. That is a good
description of fat-tailed days and a poor description of a crash. The report shows a second fit
with a low cap on the number of jumps. The cap is a judgement, so the report also includes a crash
test that uses no probability model.

**When it fails.** Volatility is constant here, but in reality it clusters. Slippage and delay are
fixed inputs, but in a crash both get worse at the same time as the price falls. The bad-debt
figures should be read as a comparison between settings, not as a forecast.
