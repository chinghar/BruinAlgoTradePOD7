# The day-night engine abroad. Rules fixed before any foreign night or day return was computed (2026-12-31)

Thirtieth idea (strategy 70 in the count for the Deflated Sharpe). Must pass the project's metrics and be novel as far as I know.

## Why
The engine of reports_engine/ failed on US stocks in 2013-2024, but not by much: net Sharpe 0.76 to 0.90, alpha t 2.09, positive in 10 of 12 years. All US data are now used, so they can only serve as design data. Foreign markets are untouched: WRDS holds opening prices for them from
the middle of 2018 (Compustat Global) and for Canada from 2008, and no night or day return of a foreign stock has been computed in this project. (Monthly returns of foreign stocks through 2024 were used by ideas 21 and 26, in books that held for weeks or months.)
So: improve the engine on US stocks, freeze it, and run it once abroad.

## The one new thought
The engine turns its book over twice a day anyway. For it, a signal that lives for a single day costs nothing extra, though it would ruin any slower book. So the one-day states are added: last night, and the last full day. And the order for the open may use the day that has just closed, which the first engine ignored.

## Engine 2
- States: average night and day return over 1, 5, 21, 126 and 252 days, and the 1-day and 21-day states of the TNIC peers where a network exists (US only). For the night book: nights up to this morning, days up to yesterday. For the day book of t+1: nights and days up to t.
- Forecasts: ridge, refitted each quarter, weights halving every H years. Three values are tried on US stocks: H = 1 (A), 3 (B), 10 (C). Kept: the one with the highest net Sharpe in its worst period of 2006-2012, 2013-2018, 2019-2024.
- Everything else as frozen in reports_engine: solver told 3 bps and 1% borrow; charged 1.5 bps and 0.5%; stress 3 bps and 1%; 2% cap; the same risk model and risk aversion.
- US design bar: over 2013-2024 net Sharpe >= 1 (lower of daily and monthly), alpha t >= 2, stress > 0. If no value of H gets there, the idea is dropped and foreign data stay unread.

## Test abroad (one run)
- Markets with an opening and a closing auction and no transaction tax for this trade: Japan, Australia, Canada, and one European block of Germany, Netherlands, Switzerland, Sweden, Norway, Denmark, Finland. Left out for their taxes: United Kingdom, France, Italy, Spain, Hong Kong.
- Universe: average dollar volume over 21 days at least $10 million; price at least 500 yen, 5 Australian or Canadian dollars, 5 euros or francs, 30 Nordic crowns, so that one tick stays small.
- Each market runs its own engine: own forecasts from its own past only, own risk model, the same numbers everywhere. The book is the plain sum of the four, all with the same risk aversion.
- Forecasts learn from the start of the data to December 2019. Test: January 2020 to December 2024. Held back: January 2025 to the last day on file in 2026.
- Bar, all required: net Sharpe >= 1 (daily, monthly and Lo-adjusted), alpha t >= 2 (developed-market and US five factors, momentum, reversal, and the average night and day return of the traded stocks; Newey-West), net return > 0 in 2020-mid 2022 and in mid 2022-2024, stress > 0,
  Deflated Sharpe >= 0.95 counting 70 strategies. Then the held-back period once: return > 0 and Sharpe >= 0.5.

## Design round 1 on US stocks: FAIL
Net Sharpe on 2013-2024 (lower of daily and monthly): H = 1 0.30, H = 3 1.11, H = 10 1.11. Worst period: -0.12, 0.69, 0.84, so H = 10 is kept by the rule. Alpha t 2.80. Doubled costs: -1.52, so the bar is not met. A trade earned 2.3 bps although the solver was told that each must earn 3.
These years were already used by reports_engine, so these numbers are design numbers, not evidence.

## Design round 2, the last one. Rules fixed before running it
- H = 10 stays. The only change: the solver is told a higher cost, 5 or 8 bps per side, so it trades only on larger gaps. What is charged does not change (1.5 bps; stress 3 bps and 1% borrow).
- Kept: the value with the higher doubled-cost net Sharpe on 2013-2024. Bar as before: net Sharpe >= 1 daily and monthly, alpha t >= 2, stress > 0, all on 2013-2024. If it is missed, the idea is dropped and foreign prices stay unread.
Result of round 2: told 5 gives 0.04 at doubled costs, told 8 gives 0.62 (0.70 daily), so 8 is kept. At normal costs it has net Sharpe 1.35 daily and 1.16 monthly, alpha t 3.81. US design bar met.

## Amendment before any foreign price was downloaded or any foreign return computed
1. No peer networks exist abroad, so the foreign engine has the ten own-stock states only. The US engine is run once more without peers; if that version misses the US bar, the foreign test is not run.
2. Opening prices abroad begin in the second half of 2018, which leaves about one year of learning before 2020. So each market starts from what the US has taught: the US sums behind the ridge, known at the end of the quarter before, are added with the weight of 100,000 stock-days (about one year of a market with 400 stocks). A market's own days then count for more each quarter.
3. The European block uses only days on which all its markets were open, and its risk model has one factor per country. Without this the book could trade on a holiday.
4. A market starts on the first day from which 90% of its liquid stocks have an opening price.
5. WRDS has no daily five-factor file for developed markets. Alpha is therefore measured against the US five factors, momentum and reversal, plus, for each of the four markets, five returns built from the traded stocks themselves: average night return, average day return, and the size, momentum and volatility returns of the risk model. Value and profitability abroad are not covered; this is a limit of the test.
6. A deflated Sharpe of 0.95 with 70 strategies and only 60 months needs a net Sharpe near 1.8. The bar is not changed for that.

US engine without peers, told 8: net Sharpe 1.16 daily and 1.09 monthly, alpha t 3.28, doubled costs 0.55 and 0.53. US bar met, so the foreign run is allowed.
Data check (counts only): stocks a day in 2020-2024 Japan 380-441, Australia 60-68, Canada 95-109, Europe 198-241; universe days without an opening price at most 0.2%.
Dry run with random numbers in place of foreign returns: no trades in Europe, almost none elsewhere; with a planted effect it finds it.

## Freeze (2026-12-31), before any foreign return was computed
engine.py 89577c27ac2a17d9, engine2.py 9cc0990d1d23ab2b, foreign.py d9f01fd6ba9e18e3, scripts/engine2/abroad.py f3c47b7e0f95e6ee, us_sums.pkl 4f2939013caf9e81. H 10, told 8 bps, risk aversion 230.0.
One run on 2020-2024 behind test.lock, reported either way. No change of rules, costs or markets after it.

## Outcome abroad on 2020-2024, one run: PASS on every condition
Net Sharpe 3.96 daily, 2.52 monthly, 1.23 Lo-adjusted; alpha t 6.59; 67.7% a year in the first half and 11.5% in the second, at 10% volatility; doubled costs 2.78 daily and 1.94 monthly; Deflated Sharpe 1.00.
Each market alone: Japan 1.59, Australia 2.75, Canada 2.16, Europe 2.72. By year at 10% volatility: 104%, 49%, 23%, 18%, 10%. The profit shrinks every year.
Not yet believed: audits for data faults come next, then the held-back period.

## Audits of the pass (2020-2024, diagnostic, nothing re-tuned)
- Without 2020: net Sharpe 2.79. Net Sharpe by year: 7.51, 4.38, 2.59, 2.60, 1.22. Ten best days: 15.5% of profit.
- Charged 5 bps per side and 1% borrow: 1.38 overall, but below zero in 2022 and 2024. Charged 7.5 bps: -0.43.
- Signals one full day late: net Sharpe Japan 1.00, Australia 2.55, Canada 1.83, Europe 2.10. The profit is not one bad print used twice.
- Toronto against New York openings for 115 Canadian firms: average gap per firm -0.6 bps, spread 3.4 bps. No general bias in the opening prices.
- Canadian stocks listed in both places: filled at Toronto prices 7.1 bps per dollar traded and net Sharpe 1.04; filled at New York prices 4.3 bps and 0.50. So about 40% of the edge there needs the local auction price itself.
Held-back period 2025-01 to 2026-12 is run next, once, with unchanged files.

## Outcome on the held-back period, January 2025 to 29 December 2026, one run: PASS
Net Sharpe 2.58 daily, 2.76 monthly; alpha t 3.61; 27.1% and 24.4% a year in the two years at 10% volatility; doubled costs 1.76 and 1.90. All four markets positive. Required: return > 0 and Sharpe >= 0.5.
