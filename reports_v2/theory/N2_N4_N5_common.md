# Shared estimation notes for N2, N4, N5
Formation: 504 trading days of market residuals, non-overlapping 5-day sums (~100 blocks), standardised.
Power (simulated, tests/test_v2n_netvar.py): a planted 0.4 lead from one stock to three others gives EP ~ 20
at T = 100 blocks against a chi^2_15 95% cut of 25 (power ~40%); at T = 300 it is detected. So per-network
gates are low-powered at this horizon; the pooled fraction above the cut is the informative diagnostic.
