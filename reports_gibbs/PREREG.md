# Thermal network portfolio ("Gibbs"): rules fixed before the first run (2026-12-31)

## Physics
Firms are coupled oscillators on the TNIC peer network, as in the proposal, but the prediction used is the equilibrium one.
- Stiffness K = m I + L + g (I - 11'/n): own spring m, peer springs L (proposal eq. 1), and a weak spring to the whole market g.
- Equipartition: in a heat bath the displacements have covariance proportional to K^-1. Scaled to a correlation matrix C, with
  each stock's own volatility s, this gives S = diag(s) C diag(s). No pairwise return covariance enters portfolio weights directly.
- The portfolio minimizes the free energy F(w) = w'Sw/2 - T H(w), with H the entropy of the weights. The minimum is the Gibbs state
  w_i proportional to exp(-(Sw)_i / T): long-only, fully invested.
- m and g are fitted each June (and at the start) to two numbers from the past 252 days: the average correlation of all pairs and of linked pairs.
  Returns performance is not used. Only the temperature T is calibrated: T = tau x (equal-weight portfolio variance).

## Test
- Universe: price >= $5, market cap >= NYSE median, 6+ months of volatility history. Monthly, 10 bps one-way, no borrowing, no shorts.
- Calibration 1998-2012: tau in {0.1, 0.3, 1, 3}, highest net excess Sharpe. Then one run on 2013-2024.
- Controls: market (Ken French), value weight and equal weight of the same universe, inverse variance, NONET (same Gibbs portfolio, L removed),
  and 20 networks with labels shuffled within FF12 sector.

## Pass rule (2013-2024, net, in excess of T-bills)
1. Good strategy: Sharpe >= 0.5, higher than the market's, and a smaller maximum drawdown than the market's.
2. Physics matters: Sharpe above NONET and above the 95th percentile of the shuffled networks.
Alpha t on FF5 + Mom is reported whatever it is. A long-only portfolio earns the market premium, so a Sharpe above 0.5 alone proves little;
that is why rule 1 requires beating the market. Later candidates tested on 2013-2024 must count this one.

## Amendment 1 (after calibration round 1; 2013-2024 not run)
Round 1 used the normalized Laplacian. Its spring fit sat at the edge of the grid in every year: that matrix resists uniform motion, so
the model could not reproduce the market-wide correlation. Physical springs give L = (D - W) / mean degree, whose zero mode is uniform motion.
Round 2 uses it, on 1998-2012 with the same tau grid. The pass rules are unchanged. Round 1 is logged as a trial (best tau 0.1: Sharpe 0.40, NONET 0.54).
