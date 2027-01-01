import numpy as np
import pandas as pd

from netspec.edge import cooling as c

DAYS = [30, 60, 91, 122, 152, 182, 273, 365]


def _surf(T=1500, seed=0, prem=.0, k=.03, poke=None):
    """Volatility that cools at rate k per day; the curve prices the same path plus a premium that grows with time to run."""
    rng = np.random.default_rng(seed); D = pd.bdate_range("1996-01-02", periods=T); x = np.zeros(T); e = rng.normal(0, .05, T)
    if poke is not None:
        e[poke:] *= -3
    for t in range(1, T):
        x[t] = x[t - 1] * np.exp(-k) + e[t]
    spot = lambda tau: .2 * np.exp(x * np.exp(-k * tau * 5 / 7) + prem * tau / 30)
    g = np.arange(0, 365); v = np.array([spot(t) ** 2 for t in g]).cumsum(0)
    return pd.DataFrame({d: np.sqrt(v[d - 1] / d) for d in DAYS}, D)


def test_flat_curve_earns_nothing_and_premium_is_lost_by_the_holder():
    flat = pd.DataFrame(.2, pd.bdate_range("2000-01-03", periods=50), DAYS)
    assert np.allclose(c.synthetic(flat, 0).dropna(), 0, atol=1e-9) and np.allclose(c.forward(flat, 30), .2)
    r = c.synthetic(_surf(prem=.05), 0); assert r["front"].mean() < c.synthetic(_surf(), 0)["front"].mean() - .001


def test_short_volatility_book_earns_a_planted_premium_and_ignores_the_future():
    out = []
    for poke in (None, 1200):
        S = _surf(prem=.06, poke=poke); R = c.synthetic(S).assign(SPY=np.random.default_rng(1).normal(0, .01, len(S))); G, K = c.force(S, 1997); F, B = c.forecast(G, R, 1999); W = c.positions(F, R); out.append((W, R, B, K))
    W, R, B, K = out[0]; o = c.backtest(W, R, pd.Series(0.0, R.index), "1999-01-01", "2001-12-31"); assert o.net.mean() > 0 and B[2000][0] < 0 and W["front"].abs().max() <= .3 + 1e-9
    assert np.allclose(out[0][0].iloc[:1199], out[1][0].iloc[:1199])
