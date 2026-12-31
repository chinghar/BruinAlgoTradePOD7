import numpy as np
import pandas as pd

from netspec.edge import osc


def _market(seed=0, n=60, T=500):
    rng = np.random.default_rng(seed)
    days, cols = pd.bdate_range("2001-01-01", periods=T), pd.Index(range(1, n + 1))
    D = pd.DataFrame(rng.normal(0, .02, (T, n)), days, cols)
    me = pd.date_range("2000-12-31", periods=26, freq="ME")
    X = {"prc": pd.DataFrame(20., me, cols), "me": pd.DataFrame(1e6, me, cols), "elig": pd.DataFrame(True, me, cols)}
    m = pd.DataFrame([(c, days[k + rng.integers(0, 40)], rng.normal()) for c in cols for k in range(5, T - 50, 63)], columns=["permno", "anndats", "surp"])
    return D, X, m.assign(kd=m["anndats"])


def test_state_uses_no_future_data():
    D, X, m = _market()
    wk = osc.week_ends(D.index)
    t = wk[50]
    D2, m2 = D.copy(), m.copy()
    D2[D2.index > t] = 0.5
    m2.loc[m2["kd"] >= t, "surp"] = 99.  # usable only the next business day
    A, B = osc.state(D, X, m, wk), osc.state(D2, X, m2, wk)
    for k in ("q", "v", "age", "elig"):
        pd.testing.assert_frame_equal(A[k].loc[:t], B[k].loc[:t])
    assert not A["q"].loc[t:].equals(B["q"].loc[t:])


def test_fit_recovers_planted_damped_drift():
    D, X, m = _market(n=300)
    wk = osc.week_ends(D.index)
    Z, R = osc.state(D, X, m, wk), osc.weekly_returns(D, wk)
    drift = (0.03 * np.exp(-Z["age"] / 4) * Z["q"]).shift(1).fillna(0)
    par, _ = osc.fit(Z, R + drift, wk[0], wk[-1])
    assert abs(par["q"]["B"] - 0.03) < 0.012 and 1.5 < par["q"]["T"] < 12
    assert abs(par["v"]["flat"]) < 0.005


def test_weekly_returns_compound():
    D, _, _ = _market(n=3, T=60)
    wk = osc.week_ends(D.index)
    assert np.isclose((1 + osc.weekly_returns(D, wk)[1]).prod(), (1 + D[1]).prod())
