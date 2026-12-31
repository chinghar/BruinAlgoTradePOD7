# v2 edge search (brief of 2026-12-16): final report

> **CORRECTION, 2026-12-31: the PASS below is unreliable. Do not cite or trade it.**
> The earnings surprise (SUE) subtracts a split-adjusted consensus (`ibes.statsum_epsus`) from an unadjusted actual
> (`ibes.actu_epsus`), so later stock splits leak into the signal. With the inputs fixed, C1's 1998-2024 net Sharpe falls from
> 0.97 to 0.07 (alpha t -0.49). The 1984-1996 confirmation run used the same mixed inputs and has not been rerun.
> Details: `reports_heat/RESULTS.md`. The rest of this report is unchanged.

## End state: PASS, with three disclosures
Candidate C1 passed confirmation run 1 of 5. C1 is post-earnings-announcement drift on analyst-consensus surprises (SUE), traded in US stocks above the NYSE median. No other run was used.

Disclosures, detailed below:
1. The evaluation window started one month early, through a bug in my run script.
2. PEAD is a published anomaly whose original samples overlap the sealed slice.
3. v10 had already opened the slice once.

## The strategy (frozen at commit fa53e98; rules and code hash in `confirm_1.md`)
- **Universe:** each month-end, CRSP common stocks with price >= $5 and market cap >= NYSE median, one share class per company.
- **Signal (SUE):** the latest quarterly I/B/E/S EPS surprise against the last consensus dated before the announcement, divided by price.
  - A surprise is used only 1 business day after it is public, with after-close announcements moved to the next day.
  - Each surprise is kept for 3 months.
- **Book:** long the top SUE quintile, short the bottom quintile, sqrt(market cap) weights, $1 per leg, rebalanced monthly.
- **Costs:** 10 bps one-way, plus 0.25%/yr borrow on the short leg.
- **Test:** net alpha on FF5 + Mom + ST_Rev, Newey-West with 6 lags.

## Results

| Period | Months | Net SR | Net return/yr | Alpha/yr | Alpha t |
|---|---|---|---|---|---|
| Exploration 1998-2024 | 324 | 0.97 | 7.4% | 5.2% | 4.15 |
| Most recent 5 years, 2020-2024 | 60 | 1.69 | 10.8% (cum. +54%) | 9.9% | 2.93 |
| Sealed run, as executed: 1984-10 to 1996-12 (window bug) | 147 | 1.84 | 13.5% | 11.8% | 6.06 |
| **Sealed, window corrected (audit 3): 1984-11 to 1996-12** | 146 | 2.28 | 12.0% | 10.4% | **5.94** |

- **Gate:** alpha t >= 2.33 (pass), >= 100 monthly bets (147, pass), recent-5-year net > 0 (pass).
- **Turnover:** about 0.95 per month.
- **Loadings:** small, except RMW 0.39 in 1998-2024 and CMA -0.57 / HML 0.35 in the sealed run.
- **Sealed sub-periods:** net SR 2.17 (1985-90) and 2.37 (1991-96). Every year is positive.

## Rule-6 audit (net/gross Sharpe near or above 2)
- **Bug found in the evaluation, not the strategy.** The run checked ">= 50 names per leg" on the formation date, but returns are labelled by realization date.
  - So the window included one month (realized 1984-10) whose book held 2 longs and 1 short. That book earned +19% gross.
  - With the user's approval, the same frozen strategy was recomputed on the correctly applied window (`confirm_1_corrected.json`, AUDIT1c): 146 months, net 12.0%/yr, net SR 2.28 (gross 2.54), alpha 10.4%/yr, t 5.94 (6.10 without ST_Rev). Still a pass. The month only added volatility.
- **No timing leak.** An event study around the point-in-time known date (1985-96) puts the price reaction on days -1 and 0. The book enters at the close of day +1 or later.
  - In 1984-96, I/B/E/S activation dates equal announcement dates, so point-in-time safety there rests on announcement dates. The event study supports them.
- **The drift is real and gradual.** Top-minus-bottom cumulative abnormal return from day 2 is +0.9% by day 21, +2.3% by day 42 and +3.5% by day 63. That is about 1.2%/month, matching the book's gross return.
- **Timing robust.** On the same window (which includes the bad month): a 5-business-day information lag gives alpha t 5.1, and skipping a month gives t 4.2.
- **Concentration (1998-2024).** Pure value weights put 79% of P&L on 20 mega-caps (AAPL, NVDA, AMZN, ...), so sqrt-ME weights were fixed. With sqrt-ME, the top 20 names give 41% of P&L. EW gives t 3.2. Value weights with the top 20 names removed ex post give t 2.7.

## Why the edge might exist, capacity, limits
- **Why it might exist:** investors under-react to earnings news (Bernard & Thomas 1989; Livnat & Mendenhall 2006). The time-series SUE (seasonal random walk) has no alpha here (t 0.1). The analyst-consensus surprise carries the signal.
- **Weak spot:** the edge was weaker in 2008-2015 (net SR about 0.5) and strong again in 2016-2024.
- **Capacity:**
  - Names are at or above the NYSE median ($2-5B today) with about 150 per leg, and turnover is about 1 per month.
  - At 10 bps, roughly $100M-$1B gross before impact exceeds the cost assumption. This is not estimated from impact data.
- **Not new:** a pass confirms this point-in-time, net-of-cost implementation on data this project had not computed on. It does not show an unknown effect. Published PEAD samples cover 1974-2003.
- **Slice not pristine:** v10 opened 1973-1996 once (H01, momentum timing). C1 loads 0.14-0.17 on Mom, which the regression controls for.
- **Selection:** C1 is the best of 17 grids (about 450 configurations) this session, after v2-v10's about 130. The pass bar (t 2.33 over about 12 years) was cleared by a wide margin. That margin, not the search, carries the claim.
- **2025 not checked:** CRSP 2025 (CIZ format) was not used. Recent-5-years means 2020-2024.

## Coverage of the menu (serious attempts; details in `trials.jsonl`)

| Family | Where | Outcome |
|---|---|---|
| A clusters, PCA/OU, graphical models, MP min-var, eigen-rotation | v2 T01-T40, v3, v7; E11, E12 | no late-period net edge |
| B lead-lag, network momentum, heat diffusion | v4, v6, v8, v10 | failed VAL / HOLDOUT |
| C density matrix, entropy, absorption ratio | v2, v10; E11 | sign flips between eras |
| D Fourier, calendar (TOM, pre-holiday), seasonality | v2; E01, E02 | TOM: alpha t about 5 in 1926-72, 0 since 1997; industry seasonality reversed sign |
| E OU bands, Johansen, Box-Tiao | v3; E10 | dual-class pairs profitable only in illiquid classes |
| F liquidity-gated reversal, critical slowing down | E07, E08, E11 | small-cap only; 20 bps or NYSE-20 universe kills it |
| G vol timing, partial adjustment, signal combination, residual momentum | E03, v8, E05, E06 | none survive 10 bps + FF5+Mom |
| H walk-forward ridge / LightGBM on 19 characteristics | E05 | net SR <= 0.38 |
| I small stocks, dual-class, announcement proxy, **analyst SUE**, VRP indices | E04, E09, E10, **E14-E16**, E13 | **SUE: PASS**; others fail |

Pattern across failures: gross edges exist, but outside SUE they live in short-horizon reversal or illiquid names, where realistic costs remove them.

## Files
- `confirm_1.md`: frozen rules and code hash.
- `confirm_1_result.json`: as-run result.
- `confirm_1_audit.json`, `confirm_1_audit2.json`: rule-6 diagnostics.
- `confirm_1_corrected.json`: corrected-window recomputation (audit 3).
- `audit_log.jsonl`: openings of the audit mode.
- Code: `src/netspec/edge/`, `scripts/v2edge/`.
- Tests: `tests/test_v2e_*.py` cover the seal, PIT scrambling and a pure-noise market.
- `seal.audit_run` was added after the run. The frozen code is at fa53e98, and the hashed strategy files are unchanged except `seal.py`, which gained only the audit helper.
