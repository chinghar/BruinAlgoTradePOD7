import numpy as np
import pandas as pd

from netspec.edge import heat


def _g(n=12, seed=0):
    A = np.random.default_rng(seed).random((n, n))
    W = np.triu(A * (A > .5), 1)
    W = W + W.T
    W[-1] = W[:, -1] = 0  # isolated node
    return W


def test_kernel_solves_heat_equation():
    W = _g()
    lam, V = heat.eig(W)
    L = V @ np.diag(lam) @ V.T
    s = np.arange(12.) - 5
    u, h = heat.kernel(lam, V, 1.0) @ s, 1e-5
    du = (heat.kernel(lam, V, 1 + h) @ s - heat.kernel(lam, V, 1 - h) @ s) / (2 * h)
    assert np.allclose(du, -L @ u, atol=1e-6)
    assert np.allclose(heat.kernel(lam, V, 0.0) @ s, s)
    assert np.isclose(u[-1], s[-1]) and lam.min() > -1e-10


def test_signal_is_point_in_time():
    idx, cols = pd.date_range("2001-01-31", periods=4, freq="ME"), np.arange(1, 7)
    rng = np.random.default_rng(1)
    X = {"ret": pd.DataFrame(0.01, idx, cols), "sue": pd.DataFrame(rng.normal(size=(4, 6)), idx, cols),
         "elig": pd.DataFrame(True, idx, cols), "sic": pd.DataFrame(2000, idx, cols)}
    ccm = pd.DataFrame({"gvkey": cols, "permno": cols, "linktype": "LC", "linkprim": "P",
                        "linkdt": pd.Timestamp("1990-01-01"), "linkenddt": pd.NaT})
    e = pd.DataFrame({"gvkey1": [1, 2, 3], "gvkey2": [2, 3, 4], "score": [.1, .2, .3]})
    net = ({y: e for y in range(1998, 2001)}, ccm, {"links": {"linktype": ["LC"], "linkprim": ["P"]}})
    a, _ = heat.fields(X, [1.0], idx[0], network=net)
    Y = dict(X, sue=X["sue"].copy())
    Y["sue"].iloc[2:] = 99 * rng.normal(size=(2, 6))
    b, _ = heat.fields(Y, [1.0], idx[0], network=net)
    for k in a:
        pd.testing.assert_frame_equal(a[k].iloc[:2], b[k].iloc[:2])
    assert not a[("heat", 1.0)].iloc[2:].equals(b[("heat", 1.0)].iloc[2:])


def test_vectorised_shuffle_matches_direct_permutation():
    rng = np.random.default_rng(3)
    K, s, q = rng.random((8, 8)), rng.normal(size=8), rng.permutation(8)
    z = np.zeros(8)
    z[q] = s
    assert np.allclose(K[np.ix_(q, q)] @ s, (K @ z)[q])
