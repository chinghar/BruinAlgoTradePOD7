import numpy as np
import pandas as pd

from netspec.edge import coins, etf


def _W(T=700, n=24, k=0.0, seed=0):
    rng = np.random.default_rng(seed); ix = pd.bdate_range("2000-01-03", periods=T); e = rng.normal(0, .008, (T, n)) + rng.normal(0, .008, (T, 1)); r = e.copy()
    for t in range(3, T): r[t] -= k * (e[t - 2] - e[t - 2].mean())
    f = lambda x: pd.DataFrame(x, ix, range(n))
    return dict(r=f(r), oo=f(np.expm1(r)), hs=f(np.full((T, n), 2e-4)), dv=f(np.full((T, n), 5e7)), px=f(np.full((T, n), 40.0)))


def test_states_use_no_later_day_and_outcome_starts_at_the_next_opening():
    W = _W(400); P, _ = etf.panel(W); t = P.t.unique()[40]; Q, _ = etf.panel({k: v[v.index <= t] for k, v in W.items()})
    c = etf.FULL + etf.OWN + ["s", "cost"]; assert np.allclose(P[P.t == t][c], Q[Q.t == t][c])
    i = W["r"].index.get_loc(t); assert np.isclose(P[(P.t == t) & (P.coin == 5)].ret.iloc[0], W["oo"].iloc[i + 2, 5])


def test_planted_fade_pays_noise_does_not_and_borrow_is_charged():
    out = []
    for k in (.15, 0.0):
        P, K = etf.panel(_W(k=k)); kw = dict(first="2001-06-01", known=pd.Timedelta(days=6), half=1825)
        f, T, _ = coins.forecasts(P, etf.FULL, **kw); o = coins.backtest(P, K, f, T, "2001-06-01", "2002-08-30", borrow=.01, days=252)
        z = coins.backtest(P, K, f, T, "2001-06-01", "2002-08-30", 2.0, o.attrs["scale"], borrow=.02, days=252)
        assert k == 0 or z.net.mean() < o.net.mean()
        out.append(o.net.mean() / o.net.std() * 252 ** .5)
    assert out[0] > 2 > out[1]
