# Note 7: Crypto market risk

Results are in the generated [crypto and DeFi risk report](../crypto_defi.md). This note covers the
method only.

**Source.** Daily closes come from the public Coinbase Exchange API. It is free, needs no key,
covers the full period and quotes real US dollar trades. A stablecoin pair such as BTC-USDT would
mix the risk of the stablecoin into the price. The cached file is not committed.

**A 24/7 calendar.** If daily returns are independent, variance adds up over days, so volatility
grows with the square root of the number of return days:

    annualized volatility = daily volatility * sqrt(return days per year)

Crypto has 365 return days a year and stocks have about 252. The 252 factor understates annual
crypto volatility by a factor of `sqrt(252 / 365)`. One-day VaR needs no annualization, but "one
day" and "a 500-day window" still mean different things on the two calendars.

**Mixing calendars.** To put crypto next to stocks, sample crypto *prices* on stock trading days
and then compute returns. The Friday-to-Monday return then compounds the full weekend. Removing
weekend *returns* would delete real losses. Filling stock prices over the weekend would add false
zero returns and lower the measured stock volatility.

**Missing days.** There are no crypto holidays, so a missing day is a data fault. The loader stops
instead of filling it.

**Do breaches cluster?** Kupiec only counts breaches. Christoffersen's independence test compares
the chance of a breach after a quiet day (`pi_01`) with the chance after a breach (`pi_11`):

    LR_ind = 2 [ ln L(pi_01, pi_11) - ln L(pi) ],   approximately chi^2(1) if pi_01 = pi_11

**When it fails.** At 99% confidence breaches are rare and back-to-back breaches are rarer, so the
chi-square approximation is rough. The report measures the actual false-rejection rate and the
detection rate by simulation. The test also looks back one day only: two breaches three days apart
do not count as clustering. The report adds a descriptive ten-day measure for that reason.
