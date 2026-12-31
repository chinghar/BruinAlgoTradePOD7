# Novelty check: N2 trading the probability current (irreversible part of a VAR(1)/OU fit)

Date: 2026-12-16.

## Queries (5)
1. `broken detailed balance stock returns entropy production NYSE`
2. `antisymmetric lagged covariance irreversibility probability current multivariate Ornstein-Uhlenbeck financial trading`
3. `time irreversibility trading strategy stock returns arXiv entropy production signal`
4. `Lévy area lead-lag antisymmetric cross-covariance portfolio returns signature` (rough-path name for the same object)
5. `nonequilibrium steady state VAR(1) skew-symmetric part Onsager stock market cycling flux`

## Three closest works
1. Pou, Tarrés-?, et al. "Follow the Leader: Enhancing Systematic Trend-Following Using Network Momentum" (arXiv:2501.07135) — Lévy area (antisymmetric part of the level-2 signature, ~ antisymmetric lag covariance) used to build lead-lag networks and trade. **This is the N0 benchmark for N2.**
2. "Broken detailed balance and entropy production in directed networks" (arXiv:2402.19157) — measures broken detailed balance in 119 NYSE stocks 2000-2021; no trading.
3. Godrèche & Luck, "Characterising the nonequilibrium stationary states of Ornstein-Uhlenbeck processes" (arXiv:1807.00694); "Measuring the Arrow of Time ... Directional Structure in Multivariate Time Series" (arXiv:2608.13431) — antisymmetric lagged covariance ("circulation") as irreversibility; no trading.

## What is different here
The forecast uses only the irreversible drift A_irr = Q Sigma^{-1} (Q = antisymmetric part of the lag covariance), i.e. the Lévy-area matrix whitened by the inverse covariance, and is switched on only when the network's entropy-production statistic exceeds its exact chi-square noise value. We found no prior work trading the whitened current with an entropy-production gate.

## Grade: N1 (borderline N0)
The antisymmetric lag covariance itself is the Lévy-area lead-lag signal (N0). Only the whitening by Sigma^{-1} and the entropy gate are new; if they add nothing over Lévy area, N2 reduces to N0.
