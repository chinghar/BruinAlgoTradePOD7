import numpy as np

from netspec.edge import gibbs


def _L(n=20, seed=0):
    A = np.random.default_rng(seed).random((n, n))
    W = np.triu(A * (A > .7), 1)
    W = W + W.T
    W[-1] = W[:, -1] = 0
    return W, gibbs.laplacian(W)


def test_corr_is_equipartition_covariance():
    W, L = _L()
    n, m, g = 20, .3, .7
    S = np.linalg.inv(m * np.eye(n) + L + g * (np.eye(n) - np.ones((n, n)) / n))
    d = np.sqrt(np.diag(S))
    assert np.allclose(gibbs.corr(L, m + g, g / (m + g)), S / np.outer(d, d))


def test_fit_recovers_moments():
    W, L = _L(40)
    C = gibbs.corr(L, gibbs.A_GRID[8], gibbs.SHARE[12])
    lk = W > 0
    a, s = gibbs.fit(L, lk, (C.sum() - 40) / (40 * 39), C[lk].mean())
    assert np.isclose(a, gibbs.A_GRID[8]) and np.isclose(s, gibbs.SHARE[12])


def test_solution_is_gibbs_state():
    W, L = _L()
    s = np.random.default_rng(1).uniform(.1, .5, 20)
    S = gibbs.corr(L, 1., .5) * np.outer(s, s)
    for tau in (.1, 1., 3.):
        w = gibbs.solve(S, tau)
        z = np.log(w) + S @ w / (S.mean() * tau)  # constant at the optimum
        assert np.isclose(w.sum(), 1) and (w > 0).all() and np.ptp(z) < 1e-4
    assert np.abs(gibbs.solve(S, 1e4) - .05).max() < 1e-4
