# The day-night engine. Rules fixed before any overnight or daytime return was computed (2026-12-31)

Twenty-ninth idea (strategy 69 in the count for the Deflated Sharpe). Must pass the project's metrics and be novel as far as I know.

## Idea
A stock is owned by two crowds: one trades near the open, one near the close. Some stocks therefore gain mostly at night and give it back by day, month after month. A heat engine earns work by cycling between a warm and a cold reservoir, and only if the difference beats friction.
Here the two reservoirs are night and day, the working fluid is a hedged book of large stocks, and friction is the cost of two auctions a day. The book is re-solved at every opening and closing auction: each stock changes side only when its expected gain for the coming half-day pays for the trade.

## What is known and what is new
Known: a stock's own night and day returns persist (Lou, Polk and Skouras, https://personal.lse.ac.uk/polk/research/TugOfWar.pdf); peers' night and day returns predict too (Wang, https://jfqa.org/wp-content/uploads/2025/10/25681_Decoding_Spillover_JFQA_MS.pdf).
Those papers sort stocks and note that trading costs make the profits much smaller. A search on 2026-12-31 found no study of a book that cycles through both auctions under an explicit cost-aware rule and reports net results. The forces are borrowed; the engine is the new part.

## Data
CRSP daily: official open and close, total return. Night return = total return without the open-to-close move. TNIC peers known at the time. Design 2004-2012 only. Overnight returns of 2013-2024 are not computed before the freeze (daily returns of these stocks in those years were used
by earlier ideas, their split into night and day was not). 2025 only after a pass.

## Signal
- Universe each day, from the day before: common shares, price at least $10, average dollar volume over 21 days at least $25 million.
- States per stock: average night and average day return over the last 5, 21, 126 and 252 days, each relative to the universe and divided by its own volatility, and the average 21-day night and day state of its TNIC peers. Ten numbers.
- Two forecasts, for the next night and the next day, relative to the universe: pooled ridge regressions, refitted each January on all earlier days from 2004. First book year 2006.
- Orders for the close of day t use nights up to that morning and days up to t-1. Orders for the next open use the same numbers. Nothing from the auction being traded is used.

## Book
- At each auction: maximize forecast minus half the variance minus trading cost minus borrow, starting from the current holdings. Risk: night and day separately; market, size, momentum, volatility and twelve industries as factors from the last year, plus own risk.
- At most 2% of capital per stock. Orders fill at the official auction price.
- Cost: 1.5 bps per side (fees about 0.5, slippage 1). Borrow 0.5% a year on shorts held overnight. Stress: 3 bps and 1%. Scaled to 10% volatility on the design years.

## Bar
Design (2006-2012), at most 2 rounds: net Sharpe >= 1 (lower of daily and monthly), alpha t >= 2 (five factors, momentum, reversal, market night return; Newey-West), both halves > 0, stress > 0. Then freeze, and one run on 2013-2024: the same, plus Lo-adjusted Sharpe >= 1 and
Deflated Sharpe >= 0.95 counting 69 strategies. Then 2025 once: return > 0, Sharpe >= 0.5.

## Design round 1 (2006-2012): FAIL on one condition. Net Sharpe 2.48 (monthly 2.04), alpha t 5.87, both halves positive, but doubled costs give -0.34 and 2012 lost money
Gross Sharpe was 7.0. The forecasts were fitted on all years since 2004 with equal weight, so by 2012 they expected more than the market still paid, and the book traded 12 times its capital a day at 30% volatility.
Edge per dollar traded, before costs, fell from 3.2 bps in 2006 to 1.0 bps in 2012.

## Design round 2, the last one. Rules fixed before running it
- The engine starts only when the expected gain pays for twice the friction: the solver is told a cost of 3 bps per side (and 1% borrow) in every case. What is charged stays 1.5 bps, and 3 bps in the stress case.
- Forecasts forget: observations lose half their weight every year, and the coefficients are refitted every quarter instead of every January.
- Risk aversion is one number, set so that design volatility is near 10%, then frozen. Everything else as before.

## Design round 2 (2006-2012): PASS on every condition
Risk aversion 50 gave 23.5% volatility and net Sharpe 3.59 (monthly 2.94), alpha t 8.4. As the rule says, the number was then moved until volatility was near 10%: 150 gave 14%, 230 is kept. These are the same forecasts and the same costs. Results are in trials.jsonl.
Edge per dollar traded falls over the years (3.7 bps in 2006, 2.2 in 2012) against 1.5 charged, so the later years are the real question.

## Audit before the freeze, design years
The same rules with quote midpoints just after the open and at 16:00 (TAQ) instead of the official auction prints: net Sharpe 3.88 with opening midpoints, 4.50 with both. The profit does not come from noisy prints.

## Freeze (2026-12-31), before any night or day return of 2013-2024 was computed
engine.py 89577c27ac2a17d9, run.py ea38436938cc9b93, risk aversion 230. One run on 2013-2024 behind test.lock, reported either way. No change of rules, costs or universe after it.

## Outcome on 2013-2024, one run: FAIL
Net Sharpe 0.76 (monthly 0.90, Lo-adjusted 0.85), alpha 5.4% a year at 10% volatility, t 2.09. Return positive in 2013-2018 (8.9% a year) and in 2019-2024 (6.2%), and in 10 of 12 years; 2020 lost 12%. Doubled costs: -0.73. Deflated Sharpe 0.76.
Met: alpha t, both halves. Missed: Sharpe, Lo-adjusted Sharpe, doubled costs, Deflated Sharpe. The edge per dollar traded was 2.4 bps against 3.4 in the design years; gross Sharpe fell from 8.5 to 2.2.
The engine is closed under these rules. 2025 is not opened.
