import numpy as np
import pandas as pd

from netspec.edge import midday as m


def _world(T=800, n=80, seed=0, fade=-.1, poke=None):
    """Eight groups of ten stocks; a stock's own morning gap to its group fades by the close."""
    rng = np.random.default_rng(seed); D = pd.bdate_range("2003-01-01", periods=T); g = np.repeat(np.arange(n // 10), 10); f = lambda a: pd.DataFrame(a, D, 100 + np.arange(n))
    on = rng.normal(0, .004, (T, n)) + rng.normal(0, .005, (T, n // 10))[:, g]; own = rng.normal(0, .008, (T, n)); am = own + rng.normal(0, .008, (T, n // 10))[:, g]; pm = fade * own + rng.normal(0, .006, (T, n))
    if poke is not None:
        pm[poke:] = -pm[poke:] * 4
    C = 50 * np.exp(np.cumsum(on + am + pm, 0)); prev = np.vstack([np.full(n, 50.), C[:-1]]); O = prev * np.exp(on); M = O * np.exp(am); q = lambda x: (f(x * (1 - 1e-4)), f(x * (1 + 1e-4)))
    F = dict(zip(("ob", "oa", "mb", "ma", "cb", "ca"), q(O) + q(M) + q(C)))
    return dict(F=F, P=f(C), R=f(C / prev - 1), DV=f(np.full((T, n), 5e8)), days=D)


def test_network_finds_groups_and_fading_gaps_pay():
    P = m.panel(_world()); W = m.peers(P["R"].iloc[300:550], 9).to_numpy(); g = np.arange(80) // 10; assert W[g[:, None] == g].sum() / 80 > .95 and np.allclose(W.sum(1), 1) and (np.diag(W) == 0).all()
    V = m.features(P, k=9); f, B = m.fit(P, V, 2005, hot=False); assert B[2005][1] < -.05 and abs(B[2005][5]) < .05
    o = m.backtest(P, V, f, "2005-01-01", "2006-12-31"); assert o.net.mean() / o.net.std() * 252 ** .5 > 2 and np.allclose(o.net, o.gross - o.cost)


def test_nothing_later_is_used():
    r = []
    for k in (None, 700):
        P = m.panel(_world(poke=k)); V = m.features(P); f, _ = m.fit(P, V, 2005); o = m.backtest(P, V, f, "2005-01-01", "2006-12-31"); r.append((V[V[:, 0] <= 700], f[V[:, 0] <= 700], o.attrs["W"][P["days"][700]]))
    assert np.allclose(r[0][0], r[1][0]) and np.allclose(r[0][1], r[1][1], equal_nan=True) and np.allclose(r[0][2], r[1][2])
