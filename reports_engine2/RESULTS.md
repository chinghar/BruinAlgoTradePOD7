# Day-night engine abroad: results (idea 30)

**It passes every condition fixed in advance, on data never looked at before, but it does not survive realistic trading costs.** The conditions charged a flat 1.5 bps (3 bps doubled) whatever the size of a trade. With price impact included, a $50 million book loses heavily, and a $10 million book loses too. At best it could work for a book of about $0.3 to 3 million, and only if small orders move foreign auctions as little as the kinder of two published estimates says. That kinder estimate is the linear rule, which its successors report as too low; with the lowest square-root estimates of Goyal, Jegadeesh and Wu (2025) no size of the book reaches a net Sharpe of 1. See `CHECKS.md`.

The calculation itself is right: a second backtest, written from the raw files without shared code, gives the same daily returns (correlation 0.999) and the same Sharpe.

It is a backtest. No money was traded.

## What it does
Twice a day, at the closing and at the opening auction, it moves a market-neutral book of liquid stocks in Japan, Australia, Canada and seven European countries. One book is held overnight, another during the day.
For each stock it forecasts the next night and the next day from the stock's own past night and day returns over 1 to 252 days. The forecasting rule starts from what US stocks taught it and adapts to each market. It trades only when the expected gain covers 8 bps per side, although 1.5 bps is charged.

## Numbers, after costs, scaled to 10% volatility

| | Needed | 2020-2024 (one run) | 2025-2026 (held back, one run) |
|---|---|---|---|
| Net Sharpe, daily / monthly | 1.0 | 3.96 / 2.52 | 2.58 / 2.76 |
| Lo-adjusted Sharpe | 1.0 | 1.23 | not used, too few months |
| Alpha t | 2.0 | 6.6 | 3.6 |
| Return a year, first / second half | > 0 | 67.7% / 11.5% | 27.1% / 24.4% |
| Sharpe with costs doubled, daily / monthly | > 0 | 2.78 / 1.94 | 1.76 / 1.90 |
| Deflated Sharpe, 70 strategies counted | 0.95 | 1.00 | not required |
| Largest loss from a peak | | -7.6% | -6.7% |

For 2025-2026 the bar was a positive return and a Sharpe of at least 0.5.

## What could make it fail with real money
1. **Price impact removes the profit at any institutional size.** A dollar traded earns about 7 bps before costs; at $50 million it costs about 120 bps. Even before impact, it breaks even at about 6.7 to 6.9 bps per side. At 5 bps the Sharpe is 1.38 in 2020-2024 (below zero in 2022 and 2024) and 0.80 in 2025-2026. The 1.5 bps charge is an assumption, not a measurement.
2. **It needs the auction price itself.** For Canadian stocks also listed in New York, filling at New York prices cut the profit per trade from 7.1 to 4.3 bps and the Sharpe from 1.04 to 0.50.
3. **It uses much borrowing and trading.** At 10% volatility, positions are 4 to 7 times capital, and 1.9 to 2.8 times capital is traded every day.
4. **It faded over the test.** Net Sharpe by year: 7.5, 4.4, 2.6, 2.6, 1.2 in 2020-2024. 2020 gave about half of the profit; without it the Sharpe is 2.79.
5. **Shorting costs are assumed** at 0.5% a year (1% in the stress case). At 3% the Sharpe is still 3.1 and 2.1. Stocks that could not be borrowed at all are not modelled.
6. The book is concentrated: at $50 million about 93 trades at an average opening, each on average 5 to 10% of the stock's daily volume.

## What the evidence is worth
- The design was tuned on US stocks only, on years already used by earlier ideas. No foreign night or day return was computed before the freeze. Monthly returns of foreign stocks had been used by ideas 21 and 26.
- It is the 30th idea tried in this search; 29 failed or were dropped. The Deflated Sharpe counts 70 strategies.
- Alpha is measured against US factors and factors built from the traded stocks. Value and profitability abroad are not covered. The US factor file ends on 2026-10-30, so the last two months of the 2025-2026 alpha have no US factors; with the foreign factors alone its t is 3.5.

## What is new and what is not
Known: a stock's night returns and day returns each tend to persist and oppose each other (Lou, Polk and Skouras, "A Tug of War").
Not found in print: one cost-aware book that moves between a night and a day portfolio through both auctions, taught in one country and adapted in others, with results after costs. This rests on web searches, not on a full literature review.
The version that passed does not use the peer network of the original project, because no such network exists for foreign stocks.

## Files
Rules and every outcome in order: `PREREG.md`. Rebuild and cost checks: `CHECKS.md`, `scripts/engine2/rebuild.py`, `costs.py`, `capacity.py`. Log of runs with file hashes: `trials.jsonl`. Code: `src/netspec/edge/engine.py`, `engine2.py`, `foreign.py`; `scripts/engine2/`. Tests: `tests/test_engine.py`, `test_engine2.py`, `test_foreign.py`.
