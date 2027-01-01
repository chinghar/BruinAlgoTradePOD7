# Twin shares: two classes of one company as two masses on a stiff spring. Rules fixed before any return was computed (2026-12-31)

## Idea
The closest possible peer of a share is the other share class of the same company: same business, nearly the same cash flow. The gap between them is an oscillator with almost no outside force.
Does it ring or fade, how fast, and does it move with the gaps of other companies (a common price of votes and liquidity)? The response is measured, then traded against dry friction.
Known: Schultz and Shive (JFE 2010, abstract and a review seen, not the full paper) report profits after costs from a simple rule. New, as far as I know: the measured response with inertia and coupling, and
the stick-slip book. It counts as novel only if it beats the simple rule.

## Data
CRSP daily, 1997-2012 for design (counts of pairs were looked at, no returns). 1973-1996 stays sealed. 2013-2024 is the test and is not pulled before the stop bar is met. 2025 is held back.

## Pairs, each day
Two common share classes with the same PERMCO on NYSE, AMEX or NASDAQ. Both: price >= $5, valid quotes, 250 days of history, 60-day median volume >= $500,000 a day (NASDAQ volume before 2002 halved), 60-day median
half-spread <= 1%. Correlation of 5-day returns over 250 days >= 0.7, which removes tracking stocks.

## States (quote midpoints, split-adjusted; sign: more liquid class minus the other, by 250-day volume)
G = log price ratio. x = G minus its 120-day mean, clipped at +-20%. v = G minus G 5 days ago, clipped at +-20%. n = mean x of all other pairs that day.
Outcome: difference of the two total returns from the close of t+1 to the close of t+11. Pooled OLS with a constant, days weighted equally, refitted each January on past data only, first in January 1999.

## Book
- Signal at the close of t, trade at the close of t+1. Midpoint returns; each leg pays its half-spread (60-day median or that day's, the larger) plus 5 bps; the short leg pays 3% a year.
  Stress: 1.5 x costs and 6% borrow. The same cost model as the closed-end funds.
- Each pair: min 50 s2 w2 - f w + c |w - w_prev| / T + borrow |w|, exact solution. s2: 120-day variance of the daily return difference, at least (0.2%)2. f: forecast per day. T = 1 / (1 - daily persistence), at most 60.
- At most 10% of capital per leg and pair, 200% per side in total. A pair that leaves the universe is closed at cost; after a delisting at 1% extra.
- PLAIN, the known trade: same pairs, costs and timing; open 10% when |x| exceeds two 120-day standard deviations of G, close when x crosses zero.

## Measures
Monthly sums of daily returns (excess: capital earns T-bills). Alpha on FF5 + Mom + ST_Rev + the average pair (liquid minus illiquid, equal weights), Newey-West 6 lags.

## Steps
1. Design, book 1999-2012, at most 2 rounds. Go on only if net Sharpe >= 1, alpha t >= 2, stress return > 0, and alpha over PLAIN t >= 2.
2. One run on 2013-2024. Pass bar, all required: net Sharpe >= 1; alpha t >= 2; return > 0 in 2013-2018 and 2019-2024; stress return > 0; Deflated Sharpe >= 0.95 counting 40 strategies; alpha over PLAIN t >= 2.
3. If 2 passes: one run on 2025: return > 0 and Sharpe >= 0.5.

## Honesty
Sixteenth candidate of this search. Few pairs are left in recent years, so capacity will be small. It is reported.

## Amendment 0 (after counting pairs, before any return was computed)
With $500,000 a day only 2-9 pairs qualify. The volume floor is lowered to $100,000 a day (6-15 pairs). Nothing else changes. Capacity falls and is reported.

## Design result, round 1 (book 1999-2012): FAIL. Dropped, round 2 not used, 2013+ not pulled
FULL net Sharpe -0.19, alpha t -0.96, stress -0.21, alpha over PLAIN t -0.27. The measured pull is weaker than friction, so the book is empty almost all the time (0.2 pairs held on average).
PLAIN, the known two-standard-deviation rule, had a gross Sharpe of 0.93 but lost 5.4% a year after costs of 6.5% and borrow of 1.4%, in 13 of 14 years. Its capacity is about $0.1M.
Gaps fade (the last 5 days' move comes back by 7-11% in the next 10 days) and do not ring. No change of rules can make a pull this small pay for a round trip, so round 2 would only be tuning.
PLAIN is not a replication of Schultz and Shive: entry rule, one-day delay, costs and filters differ.
