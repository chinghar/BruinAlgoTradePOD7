# Theory: N3 commutator test for correlation breaks

## Model
rho_t = C_t / n with C_t the network correlation over the last 63 days, rho_{t-1} the previous 63 days.
[C_a, C_b] = [C_a - I, C_b - I]. If C_b - I = a (C_a - I) (pure strength change), the commutator is 0
(proved). If the eigenbasis rotates by angle theta in a plane spanned by eigenvectors with eigenvalue gap g,
||[C_a, C_b]||_F ~ sqrt2 * g^2 * |sin theta cos theta| (proved for 2x2 block, first order). Normalised
statistic: kappa = ||[C_a, C_b]||_F / (||C_a - I||_F ||C_b - I||_F), in [0, sqrt2] (proved:
||[X,Y]||_F <= sqrt2 ||X||_F ||Y||_F, Bottcher-Wenzel).

## Noise benchmark (simulated)
Two independent 63-day sample correlation matrices from the SAME Sigma do not commute: sampling noise alone
gives kappa > 0. The null distribution is simulated by drawing both windows from the formation-window
correlation (Gaussian), per network. Commutator exceedance = kappa above the 95% simulated quantile.

## Prediction / falsification
Hypothesis: within-network spread reversal works after strength changes (low kappa) and fails / reverses
after rotations (high kappa). Falsified if reversal P&L conditional on kappa tercile is flat, or if the
plain change statistic ||C_a - C_b||_F sorts P&L as well as kappa does (then the commutator adds nothing).
