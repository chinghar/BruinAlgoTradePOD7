# Theory: N4 Hodge-filtered lead-lag

## Model
M = Q (skew lead-lag matrix of a network, edge flow on the complete graph K_n). Hodge decomposition on K_n
(no 2-cells removed, all triangles filled): M = grad s + curl part; harmonic part is 0 because K_n with all
triangles is simply connected (proved). Least-squares potential: s = argmin ||M - (s_i - s_j)||^2 gives
s_i = (1/n) sum_j M_ij (proved: normal equations L s = div M with L = nI - 11' on K_n). So the gradient
score is exactly the known row-sum leader score (N0). Q_ij > 0 means j leads i, so high s_i = follower.

## Noise benchmark (proved)
If the upper-triangular entries of M are i.i.d. N(0, s^2) (isotropic on the 15-dim edge space for n=6),
the gradient space has dimension n-1 = 5 and the curl space 10, so curl share = ||curl||^2/||M||^2
~ Beta(10/2, 5/2), mean (n-2)/n = 2/3. Checked by simulation in tests.

## Prediction / falsification
Prediction: networks with curl share well below 2/3 have a consistent ordering; the gradient trade
(followers buy leaders' last move) earns more there. Falsified if the curl-gated book does not beat the
ungated gradient (= row-sum Lévy) book after costs, or if the curl-share distribution matches Beta(5, 2.5).

## Why real networks show low curl (proved, one-factor delay model)
x_i(t) = a_i f(t) + b_i f(t-1) + e_i(t), f i.i.d. with variance s^2. Then C1_ij = s^2 b_i a_j and
Q_ij = (s^2/2)(b_i a_j - b_j a_i) = (s^2/2) a_i a_j (c_i - c_j) with c_i = b_i/a_i. With equal loadings
a_i = a, Q is a pure gradient (curl share 0). So a low curl share is the expected signature of one common
factor absorbed at different speeds (incl. stale prices), not evidence of a richer causal hierarchy.
