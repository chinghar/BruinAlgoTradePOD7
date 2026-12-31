import numpy as np
from scipy import stats

from netspec.novel import netvar


def test_ep_noise_chi2_even_with_correlation():
    rng = np.random.default_rng(0)
    n, T = 6, 100
    L = np.linalg.cholesky(0.5 * np.eye(n) + 0.5)
    eps = [netvar.fit(rng.standard_normal((T, n)) @ L.T)["EP"] for _ in range(2000)]
    assert abs(np.mean(eps) - 15) < 1.0          # chi2_15 mean (whitened; est. error makes it slightly off)
    assert abs(np.mean(np.array(eps) > stats.chi2.ppf(0.95, 15)) - 0.05) < 0.03


def test_bounce_does_not_enter_Q():
    rng = np.random.default_rng(1)
    u = rng.standard_normal((5001, 6))
    X = u[1:] - u[:-1] + 0.1 * rng.standard_normal((5000, 6))  # pure independent bounce
    f = netvar.fit(X)
    assert np.abs(f["Q"]).max() < 0.05 and f["EP"] < stats.chi2.ppf(0.999, 15)


def test_planted_current_detected():
    rng = np.random.default_rng(2)
    n, T = 6, 300  # power at T=100 is only ~40% (EP ~ 20 vs cut 25)
    A = np.zeros((n, n)); A[3:, 0] = 0.4             # stock 0 leads 3,4,5
    x = np.zeros((T + 50, n))
    for t in range(1, T + 50):
        x[t] = A @ x[t - 1] + rng.standard_normal(n)
    f = netvar.fit(x[50:])
    assert f["EP"] > stats.chi2.ppf(0.95, 15)
    s, G, curl = netvar.hodge(f["Q"])
    assert s[3:].min() > s[0]                        # followers have high potential


def test_curl_share_noise_two_thirds():
    rng = np.random.default_rng(3)
    c = []
    for _ in range(4000):
        M = rng.standard_normal((6, 6)); M = (M - M.T) / 2
        c.append(netvar.hodge(M)[2])
    assert abs(np.mean(c) - 2 / 3) < 0.01            # curl dimension 10 of 15 (proved)
