# Theory: N1 spectral density matrix of a small network

## Model
Residual returns x_t in R^n of an n-stock network. If the network carries a travelling wave at angular
frequency w, x_{i,t} = a_i cos(w t - phi_i) * A_t + noise, the cross-spectral matrix at w is
S(w) = s(w) v v^H + N(w), with v_i = a_i e^{-i phi_i}. rho = S/tr S is a Hermitian PSD unit-trace matrix (a density
matrix). Purity P = tr(rho^2) in [1/n, 1]; P -> 1 when one wave dominates. arg(v_i) - arg(v_j) = w * (lag of i behind j).

Estimator: K sine tapers, y_k = sum_t h_k(t) x_t e^{-iwt}, S_hat = (1/K) sum_k y_k y_k^H.

## Noise benchmark (proved)
If x_t is i.i.d. N(0, s^2 I_n), the y_k are i.i.d. CN(0, s^2 I_n) at a Fourier frequency away from 0 and pi
(orthonormal tapers). W = K S_hat is complex Wishart(n, K, I). Let Y = [y_1..y_K] in C^{n x K}.
tr W = ||Y||^2 and W/tr W depends only on Y/||Y||; for isotropic Gaussian Y these are independent. Hence
E[tr W^2] = E[P] E[(tr W)^2]. With E[tr W^2] = nK(n+K) and E[(tr W)^2] = nK(nK+1) (complex Wishart moments):

    E[P | noise] = (n+K)/(nK+1)          (proved; n=6, K=7: 13/43 = 0.302)

K = 1 gives P = 1 identically, so K >= 2 is required (proved: rank-1 S_hat).
Equal-time correlation raises P with no timing (simulated: n=5, K=7: 0.33 indep, 0.43 at rho=0.4). Therefore the
null used is a **day-shuffle**: permute whole days of the network jointly, which keeps the cross-sectional
covariance exactly and destroys every lead-lag. Under that null the phases of v are uniform noise around 0
with spread set by K (simulated in tests).

## Predictions
1. If timing exists, observed P exceeds its day-shuffle null distribution more often than 5% of networks.
2. Phase lags at w* agree with lagged cross-correlations in the time domain.
3. Trading followers on leaders' lagged residual moves earns more than the same trade built from lag-1 cross-correlation.

## Falsification
- Fraction of networks with P above the 95% day-shuffle quantile is ~5% (no timing). (decisive)
- Phase-implied lags < 1 day for nearly all pairs: nothing tradable at next-close execution.
- Net Sharpe of the purity-gated follower book <= the cross-correlation lead-lag benchmark.
