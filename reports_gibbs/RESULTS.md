# Thermal network portfolio: results (2026-12-31)

**Pre-set rules: both FAIL.** It has a respectable Sharpe, but the market index did better.

| 2013-2024, net of 10 bps | Sharpe (excess of T-bills) | Sortino | Return/yr | Volatility | Max drawdown | Alpha t (FF5 + Mom) |
|---|---|---|---|---|---|---|
| Thermal network portfolio (tau 0.1) | 0.79 | 1.21 | 11.9% | 13.3% | -22.3% | -1.12 |
| Same, peer network removed | 0.82 | 1.26 | 11.7% | 12.5% | -21.8% | -0.66 |
| US market | 0.89 | 1.42 | 14.8% | 15.0% | -24.8% | - |
| Equal weight, same stocks | 0.67 | 1.03 | 12.8% | 17.0% | -27.0% | -1.72 |

- Calibration 1998-2012: Sharpe 0.50 vs market 0.23, max drawdown -38% vs -50%.
- Rule 1 (Sharpe >= 0.5, above the market, smaller drawdown): fails on "above the market".
- Rule 2 (above no-network and above the 95th percentile of shuffled networks): 0.786 beats the shuffled 0.768, but not the no-network 0.818.
- At 20 bps: Sharpe 0.77. Turnover about 15% a month. Long-only, about 330 effective names, largest weight about 1.2%.
- The return is mostly the market premium (beta 0.85). There is no alpha.
- What the physics does explain: two spring constants reproduce average market-wide and peer correlations within about 0.03 in the refits shown in the run output.
- Novelty: two web searches found no portfolio combining TNIC springs, equipartition and free energy. Close relatives exist: maximum-entropy
  and minimum-variance portfolios, Laplacian precision matrices (arXiv 2005.09958) and network-guided covariance (Cambridge CWPE 2427, not read in full).
- Trials: two calibration rounds (the first had a mis-specified Laplacian) and one 2013-2024 run. That period was already used by two earnings candidates.
