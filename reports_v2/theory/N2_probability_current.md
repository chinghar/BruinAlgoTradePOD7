# Theory: N2 probability current of a small network

## Model
Network residual returns at horizon k (non-overlapping k-day sums) follow a stationary VAR(1):
x_{t+1} = A x_t + eps, Sigma = Cov(x), C1 = E[x_{t+1} x_t'] = A Sigma (proved).
Split C1 = Ssym + Q, Q = (C1 - C1')/2 antisymmetric. Then A = A_rev + A_irr with A_irr = Q Sigma^{-1},
A_rev = Ssym Sigma^{-1} (proved: algebra). Under detailed balance (time-reversible Gaussian process),
C1 = C1' so Q = 0 (proved: reversibility implies E[x_{t+1}x_t'] = E[x_t x_{t+1}']). For the OU limit,
Q is the discrete analogue of the stationary probability-current matrix (B Sigma - Sigma B')/2.

Bid-ask bounce: an independent bounce u_{i,t} - u_{i,t-1} per stock adds -Var(u_i) to C1_ii only, i.e.
to Ssym. Q is unaffected (proved). Asynchronous trading (stale prices) DOES enter Q, hence rule 5 checks.

Forecast used: f_{t+1} = A_irr x_t = Q Sigma^{-1} x_t (irreversible part only).

## Noise benchmark (proved, asymptotic; exact moments for known mean)
x_t i.i.d. N(0, I_n), T observations, C1_hat = (1/T) sum x_{t+1} x_t'. Each C1_hat_ij has mean 0 and
variance (T-1)/T^2, and distinct entries are uncorrelated. So Q_ij (i<j) has variance (T-1)/(2T^2) and
EP := 2T * sum_{i<j} Q_ij^2 / (sd_i sd_j)^2 -> chi^2 with n(n-1)/2 df; E[EP] = n(n-1)/2 * (T-1)/T.
n=6: E = 15. Equal-time correlation Sigma != I changes the law; the gate statistic is therefore computed
on whitened data z = Sigma^{-1/2} x, for which the null is again chi^2_{n(n-1)/2} (proved: whitening maps
i.i.d. N(0,Sigma) to i.i.d. N(0,I); estimation error of Sigma ignored -> simulated in tests).
Overlapping k-sums would add AR structure (v1: 1/(2k-1)), but it is symmetric (Q unaffected): we use
non-overlapping sums anyway.

## Predictions / falsification
- Fraction of networks with EP above chi^2 95% quantile >> 5% (else no current; decisive).
- Out-of-sample IC of A_irr x_t for x_{t+1} > 0 and > IC of the unwhitened Lévy-area forecast Q x_t.
- Falsified if the gated whitened book does not beat the Lévy-area book (same networks) after costs.
