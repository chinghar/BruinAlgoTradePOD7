"""E7: density-matrix properties and known entropies."""
import numpy as np
import pytest

from netspec import density as dm


def test_properties_on_random_correlations():
    rng = np.random.default_rng(0)
    for n in range(5, 9):
        C = dm.corr(rng.standard_normal((252, n)) + rng.standard_normal((252, 1)))
        r = dm.rho(C)
        assert np.allclose(r, r.T)
        assert np.linalg.eigvalsh(r).min() >= -1e-12
        assert np.isclose(np.trace(r), 1.0)
        d = dm.describe(C)
        assert 0 <= d["entropy"] <= np.log(n) + 1e-12
        assert 1 / n - 1e-12 <= d["purity"] <= 1 + 1e-12
        for k in ("entropy", "purity", "top_share"):
            assert -1e-12 <= dm.coherence(C, k) <= 1 + 1e-12


@pytest.mark.parametrize("n", [5, 6, 8])
def test_known_entropies(n):
    same = np.ones((n, n))                       # identical stocks: pure state
    assert dm.entropy(dm.rho(same)) == pytest.approx(0.0, abs=1e-9)
    assert dm.purity(dm.rho(same)) == pytest.approx(1.0)
    assert dm.coherence(same, "entropy") == pytest.approx(1.0)
    eye = np.eye(n)                              # uncorrelated stocks: maximally mixed
    assert dm.entropy(dm.rho(eye)) == pytest.approx(np.log(n))
    assert dm.purity(dm.rho(eye)) == pytest.approx(1 / n)
    for k in ("entropy", "purity", "top_share", "avgcorr"):
        assert dm.coherence(eye, k) == pytest.approx(0.0, abs=1e-12)


def test_equicorrelated_top_share_equals_avgcorr():
    n, r = 6, 0.4
    C = np.full((n, n), r) + (1 - r) * np.eye(n)
    assert dm.coherence(C, "top_share") == pytest.approx(r)
    assert dm.coherence(C, "purity") == pytest.approx(r ** 2)


def test_rejects_non_psd_and_bad_trace():
    with pytest.raises(AssertionError):
        dm.rho(np.array([[1, 0.9, -0.9], [0.9, 1, 0.9], [-0.9, 0.9, 1]]))
    with pytest.raises(AssertionError):
        dm.rho(2 * np.eye(3))
    with pytest.raises(AssertionError):
        dm.rho(np.array([[1, 0.5], [0.1, 1]]))
