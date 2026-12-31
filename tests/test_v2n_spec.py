import numpy as np

from netspec.novel import spec


def test_noise_purity_exact():
    # E[P] = (n+K)/(nK+1) for i.i.d. equal-variance noise (proved in reports_v2/theory/N1)
    rng = np.random.default_rng(0)
    n, K, N = 6, 7, 252
    Ps = []
    for _ in range(300):
        w, S = spec.spectra(rng.standard_normal((N, n)), K)
        Ps.append(spec.purity(S[10:100]).mean())
    assert abs(np.mean(Ps) - (n + K) / (n * K + 1)) < 0.005


def test_single_taper_is_pure():
    rng = np.random.default_rng(1)
    w, S = spec.spectra(rng.standard_normal((252, 6)), 1)
    assert np.allclose(spec.purity(S), 1.0)


def test_planted_lag_recovered_and_null_clean():
    rng = np.random.default_rng(2)
    N, d = 252, np.array([0, 0, 1, 2, 3, 3])
    f = rng.standard_normal(N + 10)
    X = np.column_stack([f[10 - k:10 - k + N] for k in d]) + 0.7 * rng.standard_normal((N, 6))
    w, S = spec.spectra(X - X.mean(0), 7)
    j, P = spec.pick(w, S)
    L, a, share = spec.lags(S[j], w[j])
    assert np.allclose(L[5, 0], 3, atol=0.6) and np.allclose(L[2, 0], 1, atol=0.6)
    nul = spec.null_purity(X - X.mean(0), 7, 50, rng)
    assert P > np.quantile(nul, 0.95)
    # equal-time correlated, no lag: purity inside its own day-shuffle null
    Y = np.column_stack([f[10:10 + N]] * 6) + 0.7 * rng.standard_normal((N, 6))
    w, S = spec.spectra(Y - Y.mean(0), 7)
    P0 = spec.pick(w, S)[1]
    nul0 = spec.null_purity(Y - Y.mean(0), 7, 50, rng)
    assert P0 < np.quantile(nul0, 0.99)
