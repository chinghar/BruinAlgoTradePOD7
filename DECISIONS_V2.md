# Decisions, v2 (netspec)

v2 replaces v1's TNIC Laplacian with small networks of 5-8 stocks chosen by Pearson correlation of residual returns, described by a density matrix and checked for a Fourier peak. Values live in `config/params_v2.yaml`. v1's record (`DECISIONS.md`, `config/params.yaml`, `freeze/`, `reports/`, `paper/`, `src/podseven/`) is not changed.

The only positive result v2 can report is a trading strategy that makes money after costs and passes the gates below. Network structure, risk forecasts and spectral patterns are never reported as positive results on their own.

## Locked at Phase 0 (never changed afterwards)

- **E1 Splits.**
  - DEV: returns evaluated 2000-01-01 to 2014-12-31, warm-up data from 1997-01-01. All design and all trials.
  - VAL: returns evaluated 2015-01-01 to 2024-12-31, warm-up data from 2013-01-01. At most 3 looks in total. VAL is not pristine: v1's sealed test used 2015-2024. Every VAL report says so.
  - HOLDOUT: returns evaluated 1973-01-01 to 1996-12-31, warm-up data from 1970-01-01. Never pulled or run by us. Only the authors run it, once, with `netspec.holdout_runner`.
- **E2 Split guard.** `netspec.guard.check(start, end)` refuses a range unless BOTH ends lie inside the split that is currently open. DEV is open by default. VAL opens only inside `guard.open_val(look)`, which needs a fresh one-time lock file `data/v2/val_look_{k}.lock` (exclusive create, never deleted). HOLDOUT opens only inside `guard.open_holdout()`, which needs `data/v2/holdout.lock`. The v1 functions we import (`schedule`, `load_factors`) keep v1's own seal; for VAL they run inside `podseven.unsealed` with the VAL lock file and `until` = 2024-12-31.
- **E3 Costs and statistics.** One-way costs of 0, 10 and 20 bps on v1's drift-adjusted turnover (v1 D32): turnover in period k = Σ|w_k − h_k|, where h_k is period k−1's book after one period of drift, rescaled to $1 per leg; the first period trades from cash. The book is $1 long and $1 short. Holding returns are v1's `holding_returns` (CRSP total daily returns incl. delisting returns, missing day = 0) over (exec, exit]. Weekly Sharpe ratios are annualized with √52. Alphas are on FF5 + Mom + ST_Rev compounded over each holding window (v1 `period_factors`), with v1's Newey-West lag rule (D34). All gates use net returns at 10 bps.
- **E3a DEV gate (all required).**
  1. Net Sharpe ≥ 0.5 over the DEV window, and strictly > 0 in both 2000-2007 and 2008-2014 (by signal date).
  2. Deflated Sharpe Ratio ≥ 0.95 (Bailey and López de Prado 2014). Computed on weekly (per-period) Sharpe ratios: SR0 = √V · ((1−γ)Φ⁻¹(1−1/N) + γΦ⁻¹(1−1/(N·e))), γ = 0.5772; DSR = Φ((SR − SR0)·√(T−1) / √(1 − g3·SR + (g4−1)/4·SR²)), with g3 the skewness and g4 the (non-excess) kurtosis of the weekly net returns. N = max(10, number of non-void trials so far, this one included). V = max(cross-trial variance of the weekly net Sharpes of those trials, the sampling variance of this trial's weekly Sharpe (1 − g3·SR + (g4−1)/4·SR²)/(T−1)).
  3. Net alpha > 0 with Newey-West t ≥ 2.
  4. Net Sharpe strictly above the 95th percentile (numpy linear) of 200 random-network draws (E10). Run only if 1-3 pass.
- **E3b VAL gate (all required).** Net Sharpe ≥ 0.5; net alpha > 0 with NW t ≥ 2.13; net Sharpe strictly above the 95th percentile of 200 random-network draws on VAL.
- **E9 VAL looks.** A candidate earns a look only by passing the whole DEV gate. Before the look, its code and config are committed and the commit hash is written into `reports_v2/val_looks.jsonl`. VAL data (2015-2024) is pulled only then. t ≥ 2.13 is the 2.0 bar adjusted for three looks, as given in the brief.
- **E11 Trial budget.** 40 trials. Each trial is one change to the previous trial's configuration (its parent), with an economic reason, written to `reports_v2/trials.jsonl` before it runs. Results, failures and void trials are appended, never edited or deleted. A trial broken by a code bug stays logged as void with the bug named; the fixed rerun is a new trial id. Every configuration whose performance is looked at is a trial (no grid searches). A Sharpe above 2 triggers a lookahead audit before anything else.
- **E12 Forbidden inputs.** No 10-K, TNIC, Hoberg-Phillips, Compustat or CCM data. No market-cap ranks and no hand-picked tickers. No data dated after a signal date is used to choose stocks, estimate or trade. No yfinance or other survivorship-biased source.

## Data

- **E13 CRSP pull.** A separate pull into `data/v2/raw` (git-ignored): `crsp.dsf` joined to `crsp.dsenames` on the name record valid on each date, SHRCD 10/11, with PERMCO, PRC, VOL, RET, SHROUT, EXCHCD, SICCD; one parquet per year. `crsp.dsedelist` is pulled per split. Delisting returns follow v1 D2 via `podseven.data.apply_delisting`. The DEV pull covers 1997-2014. VAL years are pulled only for a VAL look (E9). HOLDOUT years are never pulled by us.
- **E14 Factors.** Ken French daily FF5, Mom and ST_Rev via `podseven.data.load_factors`, read from copies of v1's cached zips in `data/v2/raw`. Rows outside the open split are dropped in memory.
- **E15 Sector return.** The leave-one-out value-weighted return (previous day's |PRC|×SHROUT) of all CRSP common stocks on EXCHCD 1-3 in the stock's FF12 sector (`podseven.data.ff12`, SIC as of that day), excess of RF. The market is FF Mkt-RF.

## Pool and networks

- **E4 Candidate pool, at each quarterly formation date F** (last trading day of March, June, September, December):
  - SHRCD 10/11, EXCHCD 1-3 and |PRC| > $5 on F.
  - All 252 daily returns in the window ending at F present ("at least 252 daily returns", read strictly so every correlation uses the same 252 days).
  - Median dollar volume (|PRC|×VOL) over the 60 trading days ending at F strictly above the 60th percentile within the stock's exchange group: NYSE+AMEX (EXCHCD 1-2) or Nasdaq (3), because Nasdaq volume double-counts dealer trades. The percentile is taken over stocks that pass the other filters.
  - One share class per PERMCO: the one with the highest 60-day median dollar volume (ties: lower PERMNO).
  - No market-cap ranking anywhere.
- **E5 Residuals.** For each pool stock, OLS of its daily excess return on an intercept, the market excess return and its leave-one-out FF12 sector excess return over the 252 days ending at F. Residual = return − intercept − fitted factor part. The same betas are applied to the stock's returns after F until the next formation, so every residual at date t uses only data ≤ t.
- **E6 Network growth.**
  - C = Pearson correlation of residuals over the 252-day window. A link (i, j) exists if the correlation is ≥ `link_min_corr` in both halves (first 126 and last 126 days).
  - Linked pairs are taken in descending order of full-window correlation. A pair whose stocks are both unassigned seeds a network. The network repeatedly adds the unassigned stock with the highest mean full-window correlation to the current members, among stocks linked to every current member (`link_rule: clique`), until it has `net_max` stocks or no candidate remains.
  - A network with fewer than `net_min` stocks is discarded and its stocks are released. Networks are disjoint. At most `max_networks` are kept, in the order they were grown. If fewer qualify, fewer are traded.
  - A network is held for the quarter. If a member has no price on a signal date (e.g. delisted after a merger), the network is not traded for the rest of the quarter.
- **E7 Density matrix.** Per network, ρ = C/n with C the n×n Pearson matrix of member residuals. Asserted symmetric, positive semidefinite (eigenvalues ≥ −1e-10) and of trace 1. Reported: von Neumann entropy S = −tr(ρ ln ρ) (0·ln 0 = 0), purity tr(ρ²) and top-eigenvalue share. Coherence c ∈ [0, 1] by `method.coherence`:
  - `entropy`: c = 1 − S/ln n (0 for uncorrelated stocks, 1 for identical stocks);
  - `purity`: c = (n·tr ρ² − 1)/(n − 1);
  - `top_share`: c = (n·λ_max − 1)/(n − 1);
  - `avgcorr`: c = mean off-diagonal correlation (the plain benchmark the brief requires);
  - `none`: c = 1.
  Weekly, c is computed from the member residuals over the trailing `coherence_window_days`. The network is traded only if c ≥ `coherence_min`, and with `size_by_coherence` its gross budget is proportional to c. This is a description of correlation structure. No quantum claim is made.
- **E8 Fourier and signal.**
  - The eigenvectors of the formation C are fixed for the quarter. Daily member residuals are projected on them. The top eigenvector (network-wide mode) is not traded; the other n−1 are the relative modes.
  - Per relative mode at each signal date t: the last 252 daily increments (never prices, cumulative sums or overlapping sums), linearly detrended, Hann-windowed, `numpy.fft.rfft`. Statistic: maximum periodogram over periods 10-63 days (bins k = 4..25 of 252) divided by the mean periodogram over all bins k ≥ 1.
  - Null: 1,000 Gaussian AR(1) surrogates with φ equal to the series' lag-1 autocorrelation (rounded to 0.01; the threshold for each rounded φ is computed once with a fixed seed and cached), passed through the same detrend, window and statistic. A peak counts only if the statistic beats the surrogates' 95th percentile of the maximum.
  - With a peak: OLS of the detrended increments on cos and sin at the peak frequency, extrapolated over the holding days (exec+1 .. exec+hold), summed = the mode's forecast.
  - With no peak: mean reversion, forecast = −(hold/L)·(sum of the mode's last L increments), L = `mr_lookback_days`.
  - The share of tests with a peak is reported. About 5% is what pure noise gives; if that is what we see, the Fourier part found nothing.
- **E16 Book.** Stock forecasts = V_rel · mode forecasts. Within a network, weights are the forecasts minus their mean (dollar-neutral inside each network), scaled to the network's gross budget (equal across traded networks, or ∝ c). Then the whole book is scaled to $1 long and $1 short. Signal at the last trading day of each Saturday-Friday week (v1 D3), executed at the next trading day's close (v1 `schedule`, lag 1).
- **E17 No-trade band.** For each network, after drift (h, rescaled as in E3): if Σ|w* − h| over its members is below `no_trade_band` × Σ|w*|, the drifted book h is kept for that network; otherwise it trades to w*. The book is then rescaled to $1 per leg.

## Random networks

- **E10 Null.** Each draw replaces every traded network at each formation with a random set of the same size from the same pool: each member is replaced by a pool stock drawn uniformly from the same FF12 sector, without replacement within the draw. The draw then runs through the same pipeline (density matrix, coherence gate and sizing, Fourier, signal, band, costs). Draw d uses seed [null.seed, d, formation index]. 200 draws. If a sector has too few unused pool stocks, the draw falls back to any unused pool stock and the count is reported.

## Trial and report mechanics

- **E18 Logs.** `reports_v2/trials.jsonl`: one `plan` line before the run (id, parent, change, reason, expected effect) and one `result` line after (all gate numbers, turnover, gross Sharpe, Fourier peak share, networks per quarter, diagnosis, status pass/fail/void). `reports_v2/val_looks.jsonl` likewise for VAL. Reports go in `reports_v2/`, never in `reports/`.
- **E19 Ablations** for the final report (not trials, never used to choose a configuration): the final configuration with no density matrix (`coherence: none`), with no Fourier (`fourier: false`), and with average correlation in place of the density matrix (`coherence: avgcorr`). Because they are looked at, they are logged in trials.jsonl as `ablation` entries and counted in N for the DSR of any later trial.

## Phase 1 corrections (before any trial)

- **E20 HOLDOUT criteria and runner.** The brief sets no separate HOLDOUT gate, so `runner.holdout` applies the VAL gate's criteria unchanged (net Sharpe ≥ 0.5, net alpha t ≥ 2.13, above the 95th percentile of 200 random networks) to 1973-1996. It verifies the freeze record's hashes, creates `data/v2/holdout.lock` (exclusive, never deleted), pulls 1970-1996 CRSP into `data/v2/raw`, and writes `reports_v2/holdout_result.md`. It was tested only on a synthetic market dated 1971-1975.
- **E21 Config key bug.** `params_v2.yaml` named the random-network seed block `null:`, which YAML parses as the value None, so the seed could not be read. Renamed to `random_networks:` before any trial ran. The seed value (20261216) and every gate, split, cost and budget are unchanged.

## Trial-phase additions (method options only; no gate, split, cost, budget or log entry changed)

- **E22 Method options added during Phase 2.** Each was added as a `method` key whose default reproduces the trial-1 behaviour, committed before the trial that first used it, and covered by the PIT test where it touches signals: `mr_signal` (sum | formation_level | ou; T02, T07), `mr_entry_z` (T03), `mode_weight` (T08), `coherence_rel_min` (T09), `news_jump_z` (T14), `budget_invvol` (T17), `network_norm` (T18), `band_level` (T20), `beta_neutral` with formation betas stored in the quarter caches (T23; the caches were rebuilt with an assertion that every existing array reproduced exactly), `forecast_smooth` (T25), `neutral_mom` (T26), `neutral_liq` (T29).
- **E23 Log corrections (appended, never edited).** T04's status `audit_required` came from an audit check that used |Sharpe| and fired on a cost-driven 20 bps Sharpe of about −3; the check was fixed to positive Sharpe > 2 and the audit was done anyway (T04 diagnosis). Ablation A1 duplicated T34 exactly (T34 already sized by entropy coherence) and is logged as void; the "no density matrix" ablation is A4.
- **E24 Random networks for the report.** The best trial (T34) failed DSR, so gate 4 was never reached and no gate verdict uses random networks. For the report, `runner nulls --id T34` runs the 200 E10 draws as a diagnostic, logged as `null_diagnostic`.
