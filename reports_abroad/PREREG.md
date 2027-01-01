# Foreign-taught stock selection. Rules fixed before any return was modelled (2026-12-31)

From this idea on the user requires only two things: it passes the project's metrics, and it is novel as far as I know. Physics and the link to the original proposal are optional.

## Idea
A pattern found in a market may be a fluke of that market. So each country's stocks are traded only on patterns learned in the other countries: the model that ranks Japanese stocks has never seen a Japanese return.
What survives the crossing of a border should be behaviour, not accident. Many weak, slow signals across 37 countries, traded only when the expected gain over the life of the forecast exceeds the cost.

## Data
Jensen, Kelly, Pedersen global stock file on WRDS, monthly, 23 developed and 14 emerging markets (list in `src/netspec/edge/abroad.py`; China, Russia and the Gulf are left out: shorting or access). Size groups mega, large, small.
US data from 1997 on (1973-1996 stay sealed), others from 1992. Design uses returns through December 2012. 2013-2024 is the test and is not pulled before the rules are frozen. 2025 is held back.
US stocks of 2013-2024 were used by earlier strategies of this project, though never with this model; non-US stocks of 2013 and later were never read. Results are therefore also reported without the US.

## Signals
107 published characteristics, each ranked within country and month, missing = middle. Left out in advance: last month's return, 21-day skewness and maximum-return ratios, because they live off closing-price noise.

## Learning
Outcome: average return over the next H months relative to the country mean, per unit of volatility. Pooled ridge regression, refitted each January on outcomes known by then, recent years weighted more
(half-life 10 years), each country excluded from its own model. Forecasts are country-neutral.

## Book
Monthly. min risk - expected return + cost / life of the forecast + borrow, exact L1 step; factor risk from 60 past months (country, industry, five styles). Stocks trading at least $2M a day.
Costs per side: developed 10 / 15 / 30 bps (mega / large / small), emerging 25 / 35 / 60, plus half of the national transaction tax. Shorts pay 0.5% a year in developed, 2% in emerging markets.
Stress: trading costs and borrow doubled. Excess returns: capital earns T-bills.

## Design freedom, used only on returns through 2012
H in {1, 3, 6}; ridge strength; risk aversion and position limit; every run is logged. Then everything is frozen, with file hashes, before later data are pulled.

## Pass bar, one run on 2013-2024, all required (the project's bar)
Net Sharpe >= 1; alpha t >= 2 on market, size, value, profitability, investment, momentum and reversal factors built from the same 37 countries (before costs, so harder than net factors), Newey-West 6;
net return > 0 in 2013-2018 and in 2019-2024; stress return > 0; Deflated Sharpe >= 0.95 counting 60 strategies. Then one run on 2025: return > 0 and Sharpe >= 0.5.
Reported beside it: without the US, developed only, home-taught version (same model, home country included), capacity.
Twenty-first candidate of this search.

## Amendment 1 (before any global result): the teaching rule is not new
A search found "How Global Is Predictability? The Power of Financial Transfer Learning" (https://research.cbs.dk/en/publications/how-global-is-predictability-the-power-of-financial-transfer-lear/), which reports that a global model
beats local ones even when local data are left out. Foreign teaching alone therefore cannot satisfy the novelty requirement. The design round first asks whether the model earns money after costs. If it does, a new element has to
be added and shown, by its own test, to matter; otherwise the idea is dropped as not novel, whatever it earns.
Seen before this note: a US-only, home-taught profile run through 2012 (net Sharpe 0.18, 0.05, -0.13 for H = 1, 3, 6).

## Design round 1 (2002-2012): net Sharpe 0.47 at best, alpha t below 0 in every version
Gross Sharpe up to 2.3, but costs took 11-17% a year at 10% volatility. A diagnostic showed why: outcomes were only about 0.4 times the forecasts, so the book valued its trades 2.5 times too high.

## Round 2, the last (written before it was run)
- Calibration: each year's forecasts are multiplied by the average yearly slope of outcome on forecast in earlier forecast years, started from three pseudo-years at 0.5, never below 0.2.
- New element, the two-witness rule: one model has seen only the home market, the other only foreign markets, so they share no data. If they agree on the sign, the smaller of the two forecasts is used; otherwise the stock gets zero.
- Five runs: foreign-taught, all-taught and two-witness at H = 3; all-taught and two-witness at H = 1. Ridge 0.1. Nothing else changes.
- To go on to 2013-2024, the two-witness version needs net Sharpe >= 1 and alpha t >= 2 here, and must beat the all-taught version at the same H. Otherwise the idea is dropped and later years stay unread.

## Round 2 result (2002-2012): FAIL. Dropped, 2013 and later not read
Two-witness: net Sharpe 1.05 at H = 1 (alpha t 1.19) and 0.92 at H = 3 (alpha t 0.78). All-taught: 1.00 (0.86) and 0.66 (-0.49). Foreign-taught at H = 3: 0.34. Alpha t of 2 was required.
The two-witness rule helped at both horizons, by 0.05 and 0.26, but its best years were 2002 and 2004 and it earned little beyond known factors after costs.
