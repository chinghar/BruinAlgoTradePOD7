# Japan + Europe test of the earnings oscillator: rules approved 2026-12-31 (step 0 only authorized so far)

> **Closed 2026-12-31: step 0 failed** (net Sharpe -0.10, alpha t -0.49). The international test must not be run under these rules.

## Step 0. Fix the US signal first (blocks everything else)
The US signal mixed unadjusted actuals with split-adjusted forecasts, which leaks future splits (see `RESULTS.md`).
1. Pull `ibes.statsumu_epsus` (unadjusted consensus) and rebuild the surprise: unadjusted minus unadjusted.
2. Drop an event if the stock split between the consensus date and the announcement.
3. Rerun plain drift (C1) and spring + inertia with the rules otherwise unchanged. Refit the two weights on 1998-2012 only,
   because the current weights (q 0.00237, v 0.00081) were fitted on the leaky signal.
4. Continue only if corrected spring + inertia has, on US 2013-2024, net Sharpe >= 0.5 at 10 bps and alpha t >= 2. Otherwise stop: no international test.

## Step 1. Strategy (frozen after step 0)
score = Bq * rank(earnings surprise / price) + Bv * rank(announcement-window return)
- Restoring force = surprise not yet priced in; inertia = the announcement move carrying on. Surprises stay live for 13 weeks.
- Weekly, last close of the week. Long top fifth, short bottom fifth, sqrt(market value) weights, $1 per leg.
- Ranks, quintiles and the market average are computed separately in Japan and in Europe. The portfolio is 50% each.

## Step 2. Markets and data
- Japan. Europe: Germany, Sweden, Norway, Italy, Spain, Denmark, Finland, UK, Netherlands, France, Switzerland, Poland.
- Not included: China, India, Korea, Taiwan, Brazil, Thailand (possible short-selling limits), Canada (not in this database).
- Period: 2005-2025, all of it as test. Nothing is fitted or chosen on it.
- Stocks: common shares, most-traded listing per company, market value >= $500M and 60-day median trading >= $1M a day, as of the last month-end.
- A region trades in a week only with at least 20 stocks per leg; otherwise it holds nothing.
- Surprise: `actu_epsint` minus `statsumu_epsint`, both unadjusted, quarterly only, same currency as each other, converted to the
  price currency. Drop events with a split between consensus and announcement.
- Timing: announcement times are not trusted. Every announcement is treated as after the close, plus one full business day.
- Returns: total return in USD. Bankruptcy or liquidation delisting = -30%; other delistings exit at the last price.
- IDs: I/B/E/S ticker first, then SEDOL. Conflicting matches are dropped.

## Step 3. Costs (assumptions, not measured)
| | Base case | Stress case |
|---|---|---|
| Japan, one-way | 15 bps | 25 bps |
| Europe, one-way | 20 bps | 35 bps |
| Tax on purchases | UK 50, France 40, Spain 20, Italy 20 bps | same |
| Borrow on shorts | 1.0% a year | 2.0% a year |

Tax rates must be checked against official sources before the run. Current rates are applied to all years.

## Step 4. Pass bar
**"Makes money": all required, on the 50/50 portfolio, base costs**
1. Net Sharpe >= 1.0 (weekly returns, annualized).
2. Net alpha t >= 2.5 on regional Ken French five factors + momentum (Newey-West, 6 lags).
3. Net return > 0 in Japan and in Europe separately, and in both 2005-2014 and 2015-2025.
4. Net return > 0 in the stress case.

**"The physics matters": separate claim**
5. Alpha over plain earnings drift + factors with t >= 2, same markets and costs.

Pass 1-4 but fail 5: report as an earnings strategy, not a physics strategy. Fail any of 1-4: report as failed.

## Step 5. Run discipline
- Before the run: tests for future-data leaks, including a planted fake split that must not change earlier signals, and a dry run on shuffled surprises.
- One run. No changes to markets, costs, dates or the bar afterwards. A code bug found later is disclosed with both sets of numbers.
- With about 21 years, the standard error of the Sharpe ratio is roughly 0.2, so a result near 1.0 is still uncertain.
