# Confirmation run 1: candidate C1, post-earnings-announcement drift on analyst surprises (SUE)

Written and committed before any sealed data is pulled or computed. This run is used once and never repeated; any changed version would use another of the 5 runs.

## Exact rules
- **Universe (month-end t):** CRSP common stocks (shrcd 10/11) on NYSE/AMEX/NASDAQ. Keep one share class per permco (the largest market cap). Require price >= $5, market cap >= NYSE median (NYSE percentile >= 0.5), a return, and a SUE.
- **SUE:** I/B/E/S quarterly actual EPS minus the last next-quarter consensus mean (statsum, fpi 6) dated before the announcement for that fiscal quarter, divided by the month-end price at t.
  - Point in time: known date kd = max(actdats, anndats + 1 business day if announced at/after 16:00 or the time is missing).
  - A surprise is usable at t if kd + 1 business day <= t. The latest usable surprise is kept for 3 months.
  - I/B/E/S tickers map to PERMNOs through wrdsapps.ibcrsphist with score <= 2, valid on anndats.
- **Book:** long the top SUE quintile, short the bottom quintile. Weights are proportional to sqrt(market cap) within each leg, $1 per leg. Rebalanced at each month-end close and held one month.
- **Costs:** 10 bps one-way on drift-adjusted turnover. Borrow costs 0.25%/yr on the $1 short leg. All names are NYSE-median-or-larger, so they are easy to borrow.
- **Data in the run:** CRSP daily 1973-1996 (already on disk), aggregated to months, with delisting returns. Missing performance-delisting returns are set to -30%. I/B/E/S statsum and actuals 1973-1996 are pulled inside the run. Ken French monthly factors.

## Test (the only gate)
- **Window:** from the first month-end >= 1973-01-31 at which both legs hold >= 50 stocks, through 1996-12-31. I/B/E/S quarterly coverage starts in the 1980s, so the window will be shorter than the slice.
- **Pass requires all of:**
  - Net alpha > 0 with Newey-West (6 lags) t >= 2.33 on FF5 + Mom + ST_Rev.
  - >= 100 months in the window (monthly rebalances = independent bets; this also gives >= 5 years).
  - Net return over the most recent 5 years available (2020-01 to 2024-12, CRSP's last year on disk) > 0. Recorded before the run: cumulative net +54.0% (alpha t 2.93), from `scripts/v2edge/c1_reproduce.py`.
- Reported whatever the outcome: net Sharpe, alpha with and without ST_Rev, turnover, sub-period Sharpes.

## Exploration evidence (1998-2024, unsealed)
Net Sharpe 0.97, gross 1.16, net 7.4%/yr, turnover 0.97/month, alpha 5.2%/yr with t 4.15 (FF5+Mom+ST_Rev), loadings RMW 0.39 and Mom 0.17. Sub-periods (VW variant): 1998-2007 0.94, 2008-15 0.51, 2016-24 1.44.

Robustness checks (E15/E16):
- Information lag 0/1/2/5 business days: t 4.5/4.3/4.2/3.9.
- Skipping a month: t 3.9.
- Weighting: EW t 3.2, VW t 4.3, VW capped at 1% t 3.8, sqrt-ME t 4.4. Removing the 20 largest ex-post contributors from VW still gives t 2.7.
- The simple time-series SUE (seasonal random walk) has no alpha (t 0.1). The analyst-based surprise is what works.

## Honesty conditions
- **Selection.** C1 is the best of 17 logged edge-phase grids this session, covering several hundred configurations across families D7, F3, G1, G4/H4, G6, I1, I2, I3, I5, A3/A5/C1/C3/F4. It also follows v2-v10's ~130 network configurations. The weighting (sqrt-ME) was chosen after seeing four weightings, for its concentration, not for its t. The universe cut (NYSE median) and the 3-month keep window were seen in E14/E15.
- **Not new to the literature.** PEAD is published: Bernard & Thomas (1989) on 1974-1986, and Livnat & Mendenhall (2006) on analyst-based SUE, 1987-2003. Their samples overlap the sealed slice. A pass confirms this implementation, net of costs and point-in-time, on data this project has not computed on. It does not show the effect was unknown.
- **The slice is not pristine for this project.** v10 opened 1973-1996 once (H01, timing of the momentum factor). C1 loads 0.17 on Mom, and that look showed Mom was profitable in 1973-1996. The test controls for Mom in the regression.

## Code
code_hash: c5ae970462a9a02509d432bb49ffe783c732375302e958e4c6a271d518b6e4ae
- file: src/netspec/edge/seal.py
- file: src/netspec/edge/data.py
- file: src/netspec/edge/bt.py
- file: src/netspec/edge/stocks.py
- file: src/netspec/edge/panel.py
- file: src/netspec/edge/ibes.py
- file: src/netspec/edge/pead.py
- file: src/netspec/edge/strat_pead.py
- file: scripts/v2edge/c1_confirm.py
