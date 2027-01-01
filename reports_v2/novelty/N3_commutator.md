# Novelty check: N3 commutator test for correlation breaks

Date: 2026-12-16.
## Queries (5)
1. `commutator of correlation matrices consecutive windows structural change rotation finance`
2. `correlation matrix eigenvector rotation vs eigenvalue change pairs trading spread reversion breakdown`
3. `non-commuting density matrices time evolution market states quantum finance correlation`
4. (N1 queries 3 and 4 also covered density matrices of returns / eigenvector rotation)
5. `fluctuation-response ... ` not relevant; extra query run in N2 on Onsager/non-commuting matrices (arXiv:2610.03355 notes non-commutativity of OU matrices)

## Three closest works
1. "Online Window-Limited Change Detection in Correlation Structure" (arXiv:2502.01010) — window-to-window correlation change statistics (norms of differences), no commutator, no trading.
2. Benzaquen/Bouchaud et al., "Conditional Correlations and Principal Regression Analysis for Futures" (arXiv:1912.12354) — top eigenvector rotation away from market mode as an indicator.
3. "The Quantum Network of Assets" (arXiv:2511.21515) — density-operator view of markets with overlap networks for structural risk; no commutator gate for reversion trades.

## Different here
We found no prior work that uses ||[rho_t, rho_{t-1}]|| (zero iff the two correlation states share an eigenbasis) to separate strength changes from rotations and to decide which spread-reversion trades to take.

## Grade: N2
Commutator of consecutive correlation density matrices: known mathematics (quantum mechanics), no finance use found.
