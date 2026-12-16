"""Scrambling all data after date t leaves the networks and the signals at t unchanged."""
import numpy as np
import pandas as pd
import pytest

from netspec import load_params, strategy, synthetic as sy, with_method

P = load_params()


@pytest.mark.parametrize("sig", ["sum", "formation_level", "ou"])
@pytest.mark.parametrize("t", ["2003-02-14", "2003-03-31", "2004-08-06"])
def test_scramble_after_t(t, sig):
    P = with_method(load_params(), mr_signal=sig, forecast_smooth=0.5 if sig == "ou" else 0.0)
    t = pd.Timestamp(t)
    m = sy.make_market(seed=2)
    d = m["daily"].copy()
    rng = np.random.default_rng(9)
    after = d.date > t
    k = int(after.sum())
    d.loc[after, "ret"] = rng.normal(0, 0.05, k)
    d.loc[after, "prc"] = rng.uniform(1, 200, k)          # also below $5
    d.loc[after, "vol"] = rng.uniform(0, 1e7, k)
    d.loc[after & (rng.random(len(d)) < 0.05), "ret"] = np.nan
    d.loc[after & (rng.random(len(d)) < 0.02), "prc"] = np.nan
    m2 = {**m, "daily": d}
    f2 = m["factors"].copy()
    f2.loc[f2.index > t] = rng.normal(0, 0.02, f2.loc[f2.index > t].shape)
    m2["factors"] = f2
    q1, _ = sy.quarters(m, P)
    q2, _ = sy.quarters(m2, P, F_list=pd.DatetimeIndex([q["F"] for q in q1]))
    for a, b in zip(q1, q2):
        if pd.Timestamp(a["F"]) <= t:
            assert np.array_equal(a["permno"], b["permno"])
            assert [list(x) for x in strategy.real_networks(a, P["method"])] == \
                   [list(x) for x in strategy.real_networks(b, P["method"])]
    T1 = strategy.targets(q1, P, "2002-01-01", t)[0]
    T2 = strategy.targets(q2, P, "2002-01-01", t)[0]
    assert len(T1) > 0
    pd.testing.assert_frame_equal(T1.reset_index(drop=True), T2.reset_index(drop=True))
    last = strategy.signal_dates(np.unique(np.concatenate([q["days"] for q in q1])), "2002-01-01", t)[-1]
    assert (T1.date == last).any()
