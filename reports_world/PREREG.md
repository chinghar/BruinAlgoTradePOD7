# Which peer gaps ring, which fade, which spread? 21 developed markets outside the US. Rules fixed before any return was pulled (2026-12-31)

## Idea
The proposal's question at full width. A firm is one oscillator in a network of peers. Its gap to the peers has several coordinates, and each has its own response:
price gaps of the past year (inertia), of the past five years (slow spring), the same calendar month of past years (resonance), distance to fundamental anchors (springs),
fresh earnings news (a kick), and the neighbours' own moves (waves arriving). The response is measured, not assumed, and traded against dry friction (Onsager step).

## Data
- Jensen, Kelly, Pedersen global stock file on WRDS (`contrib_global_factor`). Never used in this project. Common stocks, main exchange, primary security, one row a month.
- Countries: JPN GBR CAN FRA DEU AUS CHE HKG SGP ITA ESP SWE NLD BEL FIN NOR DNK AUT IRL PRT NZL. Traded: size groups mega and large (above the NYSE median). Dollar returns over T-bills.
- Accounting data carry the file's own four-month publication lag. Data after 2012 are not pulled before the stop bar is met.

## Signals (16, all fixed here)
- Peers: same region (Europe, Japan, Asia-Pacific, Canada) and GICS industry group (FF49 industry if missing), at least 3, else the region.
- Characteristics are ranked within country to [-0.5, 0.5]; missing = 0. Gap = own rank minus the average rank of the peers (the network Laplacian).
- Gaps: ret_12_1, resff3_12_1, ret_60_12, seas_2_5an, be_me, ebitda_mev, ni_me, gp_at, ope_be, at_gr1, oaccruals_at, chcsho_12m, rvol_252d, niq_su.
- Neighbours' average: ret_1_0, ret_12_1. The firm's own last-month return is left out on purpose: its reversal would be flattered by trading at the price that forms the signal.
- Response: one pooled OLS on the design years, next month's return minus the country average, every month weighted equally, then frozen.

## Portfolio
- min w'Sw/2 - f'w + sum c|w - w_prev| / T + borrow. S = factor model (country, industry group, beta, size, volatility, momentum, value; 60 trailing months) plus stock-specific variance.
  T = 1 / (1 - persistence of the forecast). Risk aversion only scales the book, so nothing is tuned.
- Costs per side: 15 bps plus half of the transfer tax on a round trip (GBR 50, IRL 100, FRA 30, ITA 10, HKG 20, ESP 20 bps, charged in all years). Shorts pay 0.5% a year.
  Stress: 30 bps plus the same tax, 1% borrow.

## Steps
1. Design 1995-2012 (coefficients and book in sample), 2 runs: FULL, and RAW = the same characteristics without peers (ranks as they are). Go on only if FULL has net Sharpe >= 1.0, alpha t >= 2, stress > 0.
2. One run of FULL on 2013-2024. Pass bar, all required: net Sharpe >= 1.0; alpha t >= 2 on market, size, value, profitability, investment, momentum and short-term reversal factors built from the
   same countries (2x3 sorts, value-weighted, before costs; Newey-West 6); net return > 0 in 2013-2018 and 2019-2024; stress > 0; Deflated Sharpe >= 0.95 counting 20 strategies tried.
3. If 2 passes: one run on 2025: net return > 0 and net Sharpe >= 0.5.
The physics rule is relaxed by the user: RAW is reported beside FULL, but FULL need not beat it.

## Honesty
Thirteenth candidate of this session. Every characteristic here is published, many tested in these countries, partly on data after 2012. New, as far as I know: treating them as the
coordinates of one peer-gap response function, and trading that response with the friction step. US 2013-2024 results of other candidates did not influence the list.

## Note before the first run (2026-12-31)
- The file stores next month's return on each row, so the December 2012 rows carry January 2013 returns. The code drops them from the fit, the factor model and the book.
- The design book is in sample, which flatters it. A third design run is therefore reported and decides nothing: coefficients fitted on 1995-2003 only, book run on 2004-2012.

## Design result (1995-2012): FAIL, dropped. 2013-2024 not pulled
FULL (peer gaps) net Sharpe 0.86 (needed 1.0), alpha t 2.06, stress Sharpe 0.24. RAW (no peers) did better in sample: 1.27, alpha t 3.04, stress 0.63, so the peers did not help.
The in-sample numbers flatter it: with coefficients fitted on 1995-2003 only, 2004-2012 gave net Sharpe -0.34. FULL's yearly result was between -10.0% and +1.5% in every year from 2006.
Gross Sharpe was 2.1; costs took 12% a year at about 7x gross leverage. RAW is not promoted to the pick: it was named a comparison before the run.
The first attempt crashed in the worker processes (macOS fork) before any book result; only the start method was changed.
