# Theory: N5 non-normal amplification

## Model
VAR(1) x_{t+1} = A x_t + e with spectral radius rho(A) < 1. If A is non-normal, ||A^h||_2 can exceed 1 for
small h (transient growth) although A^h -> 0 (proved: standard; reactivity omega = lambda_max((A+A')/2) > 0
is necessary and sufficient for initial growth of some direction in continuous time; in discrete time
growth at h=1 iff ||A||_2 > 1). The direction of largest one-step growth is the top right singular vector v1;
it maps to s1 u1. Trade: forecast f = A v1 (v1' x_t): only the shock component that is amplified.

## Noise benchmark (simulated)
For i.i.d. noise with T = 100 blocks and n = 6, A_hat = C1 Sigma^-1 has entries ~ N(0, 1/T); ||A_hat||_2 is
the top singular value of a 6x6 Gaussian matrix with sd 0.1: approx 0.1*(sqrt6+sqrt6) = 0.49 (Marchenko-
Pastur edge, simulated ~0.45). So "gmax > 1" under noise is essentially never: if the real fraction of
transient networks is ~0, N5 has nothing to trade at this horizon (decisive falsifier).

## Falsification
- Fraction of networks with gmax > 1 and rho < 1 ~ 0. (decisive)
- N5 book no better than the full VAR forecast.
