# v2 final report: small correlation networks, density matrix, Fourier

## Verdict: EXHAUSTED (null result)

All 40 DEV trials are used. No configuration passed the DEV gate, so no VAL look was earned (0 of 3 used) and nothing was frozen for HOLDOUT. **v2 has no positive result.** The best trial (T34) clears the Sharpe and alpha bars on DEV. It fails the Deflated Sharpe Ratio (0.01 vs 0.95) because it is the best of a 40-trial search. VAL (2015-2024) was never opened by v2. It would not have been pristine anyway, since v1's sealed test used it.

**Most informative failure.** Mean reversion in the relative modes of tight correlation clusters has no gross edge in 2000-2014. In 14 trials (T01-T14) the gross Sharpe ranged from -0.34 to +0.09 across 5-day, 20-day, level, OU, 2σ-entry, coherence-gated and news-filtered variants. An audit of T04 showed the construction is aligned correctly: weights have IC -0.51 with past 5-day returns. Within-cluster reversal exists only on the day that next-day-close execution skips (+3.4%/yr). A weaker edge appears only after three structural changes: connected rather than clique networks, beta- and liquidity-neutral books, and forecast-unit weights. Even then it is the best of a long search and does not survive the DSR. The brief's own components add nothing to it: the density matrix has no significant effect and Fourier hurts.

## Gate table (best DEV trial, T34; net of 10 bps one-way)

| DEV criterion | Value | Bar | Result |
|---|---|---|---|
| Net Sharpe, 2000-2014 | 0.67 | ≥ 0.5 | pass |
| Net Sharpe 2000-2007 / 2008-2014 | 0.79 / 0.54 | > 0 each | pass |
| Deflated Sharpe Ratio | 0.011 (N = 34 at the time, weekly SR0 0.169 ≈ 1.22 annualized) | ≥ 0.95 | **FAIL** |
| Net alpha on FF5 + Mom + ST_Rev | 15.7 bps/week, NW t 2.25 | > 0, t ≥ 2 | pass |
| Net Sharpe vs 200 random networks | not reached as a gate (E3a: run only if 1-3 pass) | > 95th pct | not run as gate |

Under the most lenient reading of the DSR (variance floored at T34's own sampling variance only, N = 40), T34's DSR would be 0.72, still below 0.95. The cross-trial variance actually used is larger, because the 40 annualized net Sharpes have a standard deviation of 0.58.

T34 in full: connected networks (links ≥ 0.2 in both halves, 5-8 stocks, ≤ 10 networks); OU fit of each relative mode's level on the formation window, forecast −(1 − b⁵)(level − mean); weekly EMA (0.5) of mode forecasts; each network's weights neutral to dollar, formation market beta, formation sector beta and log dollar volume; weights in forecast units; network budgets ∝ entropy coherence, with no coherence gate; no Fourier; stock-level no-trade band 1.0 × mean |target|. Gross Sharpe 0.87, net 0.67 (10 bps), 0.46 (20 bps). Turnover 0.54/week, net return 9.2%/yr, volatility 13.8%.

## Trial count

40 trials (T01-T40), all logged before running in `reports_v2/trials.jsonl`, plus 4 report ablations (A1-A4; A1 void as an exact duplicate of T34, E23) and one random-network diagnostic. No trial was deleted or re-run. One status label (T04 `audit_required`) came from a bug in the audit check, which was then fixed (E23). After Phase 0 the YAML key `null:` was renamed (E21), and method options were added with trial-1 defaults (E22). No gate, split, cost or budget changed.

## All trials

Sharpe ratios are annualized from weekly returns. Gross = 0 bps. DSR uses N = max(10, trials so far).

| ID | Parent | Change | Gross SR | Net SR 10 bps | Net SR 20 bps | Turnover/wk | Net SR 2000-07 / 2008-14 | Net alpha t | DSR | Fourier peak share | Status |
|---|---|---|---|---|---|---|---|---|---|---|---|
| T01 | - | `starting spec` | -0.33 | -1.06 | -1.78 | 1.48 | -1.59 / -0.50 | -4.67 | 0.00 | 0.041 | fail |
| T02 | T01 | `"mr_signal": "formation_level"` | 0.06 | -0.32 | -0.69 | 0.81 | -0.60 / -0.01 | -1.62 | 0.00 | 0.041 | fail |
| T03 | T02 | `"mr_entry_z": 2.0` | 0.05 | -0.50 | -1.05 | 1.46 | -0.62 / -0.37 | -1.97 | 0.00 | 0.041 | fail |
| T04 | T01 | `"mr_lookback_days": 5` | -0.34 | -1.74 | -3.14 | 2.72 | -1.94 / -1.51 | -6.53 | 0.00 | 0.041 | audit_required |
| T05 | T02 | `"coherence_min": 0.3` | 0.05 | -0.28 | -0.61 | 1.00 | -0.43 / -0.12 | -1.08 | 0.00 | 0.046 | fail |
| T06 | T04 | `"link_min_corr": 0.15` | -0.10 | -1.42 | -2.74 | 2.73 | -1.73 / -1.08 | -5.60 | 0.00 | 0.044 | fail |
| T07 | T02 | `"mr_signal": "ou"` | 0.07 | -0.36 | -0.79 | 0.89 | -0.55 / -0.15 | -1.63 | 0.00 | 0.041 | fail |
| T08 | T07 | `"mode_weight": "sharpe"` | 0.03 | -0.44 | -0.90 | 0.91 | -0.61 / -0.26 | -2.01 | 0.00 | 0.041 | fail |
| T09 | T07 | `"coherence_rel_min": 0.9` | 0.09 | -0.36 | -0.81 | 1.10 | -0.61 / -0.08 | -1.42 | 0.00 | 0.043 | fail |
| T10 | T01 | `"link_min_corr": 0.15` | -0.05 | -0.76 | -1.47 | 1.51 | -1.00 / -0.52 | -3.36 | 0.00 | 0.044 | fail |
| T11 | T07 | `"fourier": false` | -0.02 | -0.39 | -0.75 | 0.78 | -0.66 / -0.11 | -1.82 | 0.00 | - | fail |
| T12 | T11 | `"size_by_coherence": false` | -0.07 | -0.45 | -0.82 | 0.78 | -0.63 / -0.25 | -2.23 | 0.00 | - | fail |
| T13 | T11 | `"no_trade_band": 0.6` | 0.05 | -0.23 | -0.51 | 0.60 | -0.46 / -0.00 | -1.26 | 0.00 | - | fail |
| T14 | T10 | `"news_jump_z": 4.0` | -0.26 | -1.00 | -1.74 | 1.79 | -1.03 / -0.98 | -3.50 | 0.00 | 0.043 | fail |
| T15 | T13 | `"link_rule": "any"` | 0.38 | 0.07 | -0.24 | 0.60 | -0.01 / 0.15 | 0.11 | 0.00 | - | fail |
| T16 | T15 | `"link_min_corr": 0.2` | 0.26 | 0.01 | -0.25 | 0.62 | -0.03 / 0.04 | -0.44 | 0.00 | - | fail |
| T17 | T15 | `"budget_invvol": true` | 0.39 | 0.02 | -0.35 | 0.64 | -0.10 / 0.16 | -0.19 | 0.00 | - | fail |
| T18 | T15 | `"network_norm": "none"` | 0.37 | 0.12 | -0.14 | 0.65 | 0.01 / 0.23 | 0.29 | 0.00 | - | fail |
| T19 | T18 | `"coherence_min": 0.0` | 0.40 | 0.15 | -0.11 | 0.64 | 0.02 / 0.27 | 0.39 | 0.00 | - | fail |
| T20 | T19 | `"band_level": "stock"` | 0.43 | 0.19 | -0.05 | 0.66 | 0.05 / 0.34 | 0.56 | 0.00 | - | fail |
| T21 | T20 | `"mr_signal": "sum"` | 0.13 | -0.29 | -0.71 | 1.24 | -0.33 / -0.24 | -1.33 | 0.00 | - | fail |
| T22 | T20 | `"link_min_corr": 0.4` | 0.27 | 0.05 | -0.18 | 0.66 | 0.10 / -0.02 | -0.23 | 0.00 | - | fail |
| T23 | T20 | `"beta_neutral": true` | 0.64 | 0.37 | 0.10 | 0.69 | 0.19 / 0.59 | 1.20 | 0.00 | - | fail |
| T24 | T23 | `"no_trade_band": 1.0` | 0.72 | 0.49 | 0.26 | 0.61 | 0.33 / 0.68 | 1.60 | 0.01 | - | fail |
| T25 | T24 | `"forecast_smooth": 0.5` | 0.73 | 0.53 | 0.33 | 0.51 | 0.38 / 0.71 | 1.56 | 0.01 | - | fail |
| T26 | T25 | `"neutral_mom": true` | 0.71 | 0.50 | 0.29 | 0.53 | 0.51 / 0.49 | 1.51 | 0.01 | - | fail |
| T27 | T25 | `"network_norm": "gross"` | 0.43 | 0.16 | -0.10 | 0.50 | 0.21 / 0.11 | 0.10 | 0.00 | - | fail |
| T28 | T25 | `"forecast_smooth": 0.75` | 0.68 | 0.50 | 0.32 | 0.45 | 0.54 / 0.46 | 1.41 | 0.00 | - | fail |
| T29 | T25 | `"neutral_liq": true` | 0.78 | 0.57 | 0.37 | 0.51 | 0.51 / 0.65 | 1.94 | 0.01 | - | fail |
| T30 | T29 | `"neutral_mom": true` | 0.58 | 0.36 | 0.15 | 0.54 | 0.23 / 0.53 | 0.73 | 0.00 | - | fail |
| T31 | T29 | `"link_rule": "clique"` | 0.28 | 0.08 | -0.13 | 0.52 | 0.05 / 0.12 | -0.02 | 0.00 | - | fail |
| T32 | T29 | `"mr_signal": "sum"` | 0.36 | 0.02 | -0.32 | 0.86 | -0.23 / 0.32 | -0.57 | 0.00 | - | fail |
| T33 | T29 | `"mr_signal": "formation_level"` | 0.62 | 0.43 | 0.24 | 0.49 | 0.57 / 0.27 | 1.28 | 0.00 | - | fail |
| T34 | T29 | `"link_min_corr": 0.2` | 0.87 | 0.67 | 0.46 | 0.54 | 0.79 / 0.54 | 2.25 | 0.01 | - | fail |
| T35 | T34 | `"link_min_corr": 0.15` | 0.67 | 0.47 | 0.27 | 0.54 | 0.57 / 0.36 | 1.31 | 0.00 | - | fail |
| T36 | T34 | `"forecast_smooth": 0.0` | 0.84 | 0.60 | 0.37 | 0.65 | 0.70 / 0.50 | 1.81 | 0.00 | - | fail |
| T37 | T34 | `"no_trade_band": 0.6` | 0.82 | 0.60 | 0.39 | 0.56 | 0.70 / 0.50 | 2.05 | 0.00 | - | fail |
| T38 | T34 | `"neutral_liq": false` | 0.66 | 0.47 | 0.28 | 0.53 | 0.68 / 0.19 | 1.51 | 0.00 | - | fail |
| T39 | T34 | `"beta_neutral": false` | 0.35 | 0.23 | 0.11 | 0.52 | 0.43 / 0.13 | 0.66 | 0.00 | - | fail |
| T40 | T34 | `"exec_lag_days": 2` | 0.74 | 0.57 | 0.40 | 0.54 | 0.74 / 0.48 | 1.60 | 0.00 | - | fail |

## Ablations on the final configuration (T34)

| ID | Parent | Change | Gross SR | Net SR 10 bps | Net SR 20 bps | Turnover/wk | Net SR 2000-07 / 2008-14 | Net alpha t | DSR | Fourier peak share | Status |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 | T34 | `"size_by_coherence": true` | 0.87 | 0.67 | 0.46 | 0.54 | 0.79 / 0.54 | 2.25 | 0.01 | - | fail |
| A2 | T34 | `"size_by_coherence": true, "coherence": "avgcorr"` | 0.75 | 0.55 | 0.35 | 0.53 | 0.71 / 0.38 | 1.75 | 0.00 | - | fail |
| A3 | T34 | `"fourier": true` | 0.68 | 0.46 | 0.24 | 0.57 | 0.68 / 0.20 | 1.47 | 0.00 | 0.042 | fail |
| A4 | T34 | `"size_by_coherence": false` | 0.76 | 0.59 | 0.42 | 0.53 | 0.88 / 0.33 | 2.03 | 0.00 | - | fail |

Paired weekly net-return differences, T34 minus the ablation (Newey-West t):

| Comparison | Mean diff (bps/week) | NW t | Reading |
|---|---|---|---|
| Density matrix vs none (T34 − A4) | −1.0 | −0.27 | The density matrix adds nothing. A4's Sharpe is lower (0.59) but its mean is higher. |
| Density matrix vs plain average correlation (T34 − A2) | +2.8 | 1.40 | Not significant: entropy carries no more usable information than average correlation. |
| Without vs with Fourier (T34 − A3) | +5.9 | 2.61 | Fourier hurts: its sine forecasts at noise-level peaks lose money. |
| Connected vs clique networks (T29 − T31, one change apart, links 0.3) | +12.1 | 2.11 | The one structural effect with a clear t-stat. |
| Liquidity-neutral on vs off (T34 − T38) | +4.4 | 1.10 | Helps Sharpe, not significant in mean. |
| Beta-neutral on vs off (T34 − T39) | +7.8 | 0.97 | Large Sharpe effect (0.67 vs 0.23) mostly through lower volatility. |

## Random-network comparison (diagnostic, not a gate)

200 draws (E10: each member replaced by a random pool stock of the same FF12 sector, same network sizes, same pipeline and configuration as T34). Random-network net Sharpe: median −0.10, 95th percentile 0.25, maximum 0.47. Gross median 0.10. T34's 0.67 exceeds all 200. This says the correlation structure matters given T34's configuration. It does not correct for T34 having been chosen as the best of 40 configurations on the same data. The DSR does that, and it fails.

## Fourier peak share

Across the 12 trials and ablation A3 that ran the Fourier test, the peak share was 4.05-4.62% per trial, pooled 4.2% of all tests. Pure AR(1) noise gives about 5% by construction: the synthetic test measured 3-7%. **The Fourier part found nothing.** Its forecasts at the noise-rate peaks lowered returns (A3).

## What is proved, measured, conjectured

**Proved (by test, on synthetic data or by construction):**
- The pipeline recovers planted networks, trades a planted mean-reverting signal (gross SR > 2), and finds no edge in a no-signal market.
- Scrambling all data after t leaves the networks and the signals at t unchanged.
- The density matrices are symmetric, PSD and have trace 1, with entropy 0 for identical stocks and ln n for uncorrelated ones.
- The Fourier test detects a planted 21-day cycle and flags 3-7% of pure AR(1) series.
- The split guard refuses VAL and HOLDOUT dates on both ends of a range.

**Measured (DEV 2000-2014 only):**
- Relative-mode mean reversion in clique networks has no gross edge (T01-T14).
- Connected networks with beta- and liquidity-neutral, forecast-weighted books (T29 and its sensitivity variants T33-T40) earn gross Sharpe 0.62-0.87. Net Sharpe is ≥ 0.5 in 5 of the 12 trials T29-T40. Connected beats clique by 12 bps/week (t 2.11).
- The best trial fails the DSR.
- The density matrix adds nothing measurable over average correlation or nothing at all.
- Fourier peaks occur at the noise rate.
- The edge survives one extra day of execution delay (T40: 0.57).

**Conjecture (not tested):**
- Connected networks work and cliques do not because clique members share the same news, so their spreads are information, while chain members are linked through a common neighbour and their spreads include more transitory price pressure.
- The T34 edge would shrink out of sample by roughly the selection bias the DSR measures.

## Limitations

- One development sample (2000-2014, 781 weeks). Every number above is in-sample for the search, and VAL was never looked at.
- T25-T40 were chosen after seeing earlier trials. Their Sharpes are selection-biased, which is exactly what the DSR penalizes.
- Costs are a flat 10 bps one-way on v1's drift-adjusted turnover. There is no market impact, shorting cost or borrow constraint, and capacity with ~60 positions of liquid stocks is unmeasured.
- The book is small: at most 10 networks of 5-8 stocks, about 58 positions on average. Volatility is 13.8%, so the alpha t-stat is noise-limited.
- Residual betas are frozen at each quarterly formation. Sector returns use FF12 from CRSP SIC codes.
- The random-network null matches network size and member sector, not liquidity or volatility.
- The HOLDOUT runner (`python -m netspec.runner holdout`) exists and was tested only on a synthetic market. No HOLDOUT data was pulled. With no frozen candidate there is nothing for the authors to run.
