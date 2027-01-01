# Theory: N6 fluctuation-dissipation violation

## Model
Linear Langevin, equilibrium: the mean response of an observable to a small impulse equals its normalised
autocorrelation (FDT, classical form R(h) = C(h)/C(0) for an impulse in units of the variable) (proved for
linear Gaussian systems). For daily residual returns: ordinary-day continuation b_ord = slope of the next
5-day residual return on today's residual return on normal-volume days; the "response" to an external kick
b_shock = the same slope on abnormal-volume days (volume > 2 x its 60-day median). FDT predicts
b_shock = b_ord. Effective temperature T_eff = b_ord / b_shock is defined only by sign-consistent cases;
we use the violation D = b_shock - b_ord directly. Hot stocks (D < 0) over-respond and revert.

## Noise benchmark (proved)
If returns are i.i.d. and volume is independent of returns, both slopes are 0 in expectation and
D has mean 0, sd ~ sqrt(1/n_shock + 1/n_ord) * 5^0.5 (5-day sum of unit-variance returns, regression on
standardised r_t). Per-stock D from ~3 years has n_shock ~ 30-60: very noisy (sd of D ~ 0.35-0.4).

## Falsification
Trade: after a shock day, position -|D_i| sign-adjusted on r_t for 5 days for stocks with D_i < 0.
Benchmark (N0): the same trade for all shock days with a pooled slope (volume-conditioned reversal).
Falsified if per-stock D does not predict cross-sectional differences in post-shock reversal out of sample.
