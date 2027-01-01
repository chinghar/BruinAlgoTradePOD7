import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize

from netspec.edge import cef, onsager


def _prob(n=6, seed=0):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(60, n)); C = np.corrcoef((A + A[:, :1]).T)
    return rng.normal(0, .004, n), C, rng.uniform(.01, .03, n), rng.normal(0, 3, n), rng.uniform(5e-4, 2e-3, n), 6e-4


@pytest.mark.parametrize("seed", range(5))
def test_step_is_the_minimum(seed):
    f, C, sd, p, c, b = _prob(seed=seed)
    S = C * np.outer(sd, sd)
    J = lambda w: w @ S @ w / 2 - f @ w + c @ np.abs(w - p) + b * np.maximum(-w, 0).sum()
    w = onsager.step(f, C, sd, p, c, b, tol=1e-9)
    rng = np.random.default_rng(9)
    assert all(J(w) <= J(w + rng.normal(0, s, 6)) + 1e-12 for s in (1e-4, 1e-2, 1) for _ in range(200))
    assert J(w) <= min(minimize(J, x0, method="Powell").fun for x0 in (p, 0 * p)) + 1e-8


def test_huge_friction_means_no_movement_and_scale_drops_out():
    f, C, sd, p, c, b = _prob()
    assert np.allclose(onsager.step(f, C, sd, p, c * 1e4, 0), p)
    w1, w2 = onsager.step(f, C, sd, p, c, b, 1e-10), onsager.step(f, C, sd * 2 ** .5, p / 2, c, b, 1e-10)
    assert np.allclose(w1, 2 * w2, atol=1e-3)


@pytest.mark.skipif(not (cef.RAW / "nav.parquet").exists(), reason="needs the WRDS pull")
@pytest.mark.parametrize("clock", ["M", "W"])
def test_states_do_not_change_when_later_data_is_loaded(clock):
    A, B = onsager.states("2003-06-30", clock, "2003-01-31"), onsager.states("2004-06-30", clock, "2003-01-31")
    assert len(A) >= 4
    for s, z in zip(A, B):
        assert s["signal"] == z["signal"] < s["entry"] < s["exit"]
        pd.testing.assert_frame_equal(s["F"], z["F"])
        assert np.allclose(s["corr"], z["corr"]) and np.allclose(s["y"], z["y"]) and np.allclose(s["hs"], z["hs"])
