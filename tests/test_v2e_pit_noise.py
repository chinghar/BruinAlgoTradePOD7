"""Scrambling data after t leaves signals at <= t unchanged; a pure-noise market shows no edge."""
import numpy as np
import pandas as pd

from netspec.edge import bt, calendar as cal, stocks, xs, wrev


def _scramble_after(df, t, seed=1):
    out = df.copy()
    rng = np.random.default_rng(seed)
    m = out.index > t
    out.loc[m] = rng.permutation(out.loc[m].values.ravel()).reshape(out.loc[m].shape)
    return out


def _monthly_panel(n_t=240, n_a=60, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2000-01-31", periods=n_t, freq="ME")
    return pd.DataFrame(rng.normal(0.01, 0.08, (n_t, n_a)), index=idx, columns=range(n_a))


def test_xs_signals_pit():
    R = _monthly_panel()
    t = R.index[150]
    Rs = _scramble_after(R, t)
    for fn in [lambda X: xs.same_month(X, 10), lambda X: xs.mom(X, 12, 1), lambda X: xs.ls_quantile(xs.mom(X, 6, 0), 0.2)]:
        a, b = fn(R).loc[:t], fn(Rs).loc[:t]
        pd.testing.assert_frame_equal(a, b)


def test_wrev_signal_pit():
    rng = np.random.default_rng(3)
    idx = pd.date_range("2000-01-07", periods=120, freq="W-FRI")
    cols = range(80)
    W = {"ret": pd.DataFrame(rng.normal(0, 0.05, (120, 80)), index=idx, columns=cols),
         "dv": pd.DataFrame(rng.lognormal(10, 1, (120, 80)), index=idx, columns=cols),
         "sic2": pd.DataFrame(np.tile(np.arange(80) % 5, (120, 1)), index=idx, columns=cols)}
    el = W["ret"].notna()
    t = idx[80]
    W2 = {k: (_scramble_after(v, t) if k != "sic2" else v) for k, v in W.items()}
    a = wrev.signal(W, el).loc[:t]
    b = wrev.signal(W2, W2["ret"].notna()).loc[:t]
    pd.testing.assert_frame_equal(a, b)


def test_calendar_positions_need_only_calendar():
    idx = pd.bdate_range("2001-01-01", "2003-12-31")
    p = cal.tom_position(idx, 2, 3)
    assert set(p.unique()) <= {0.0, 1.0} and 0.15 < p.mean() < 0.3


def test_noise_market_no_edge():
    """Every signal family on iid noise: mean net Sharpe over seeds is ~0 and gross never looks strong."""
    srs = []
    for seed in range(20):
        R = _monthly_panel(seed=seed)
        for S in [-R, xs.mom(R, 12, 1), xs.same_month(R, 10)]:
            w = xs.ls_quantile(S, 0.2)
            o = bt.run(w, R, 0)
            srs.append(bt.sharpe(o["gross"].iloc[24:], 12))
    srs = np.array(srs)
    assert abs(srs.mean()) < 0.15 and np.abs(srs).max() < 1.2
