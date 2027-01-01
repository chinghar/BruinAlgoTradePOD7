"""Closing-auction ladder: optimum, planted effect, no look-ahead, offset rule, book-keeping."""
import numpy as np
import pandas as pd
import pytest

from netspec.edge import kick as k

ALL = list(k.NAMES) + ["week"]


def world(seed=0, back=.9):
    """80 stocks, two years. The auction moves the close by a kick and the next day takes `back` of it away."""
    g = np.random.default_rng(seed); D = pd.bdate_range("2008-01-01", "2009-12-31"); n, T = 80, len(D); ids = pd.Index(range(1, n + 1)); kick = .003 * g.standard_normal((T, n)); news = .01 * g.standard_normal((T, n)) + .008 * g.standard_normal((T, 1))
    mid = 50 * np.exp(np.cumsum(news, 0)); mid[1:] *= np.cumprod(np.exp((1 - back) * kick[:-1]), 0); P = mid * (1 + kick); R = np.vstack([np.full(n, np.nan), P[1:] / P[:-1] - 1]); f = lambda x: pd.DataFrame(x, D, ids).astype(float); q = lambda x: {"b": f(x * .9999), "a": f(x * 1.0001)}
    o, m, c = (q(mid * np.exp(.002 * g.standard_normal((T, n)))) for _ in range(2)), None, q(mid); o, m = tuple(o); one = np.ones((T, n))
    return dict(ob=o["b"], oa=o["a"], mb=m["b"], ma=m["a"], cb=c["b"], ca=c["a"], cprc=f(P), csize=f(one * 4e5), exchcd=f(one), prc=f(P), ret=f(R), vol=f(one * 4e6), sho=f(one * 1e5)), D, ids


def forecasts(F, D, ids, years=(2009,)):
    P = k.panel(F, D, ids); S = k.states(P, {**k.peers(P), **k.week(P)}, noise=k.NOISE); B = k.fit(P, S, ALL, years); return P, B, k.predict(P, S, ALL, B)


def test_ladder_is_the_best_point_on_a_grid():
    g = np.random.default_rng(1); n = 200; m, h = g.normal(0, 2e-3, n), g.normal(0, 2e5, n); fee, imp, var = np.full(n, 1.5e-4), g.uniform(1e-7, 2e-6, n), g.uniform(1e-10, 1e-8, n); lo, hi = h - 3e5, h + 3e5
    q = k.ladder(m, h, fee, imp, var, lo, hi, .5); c = lambda x: fee * abs(x) + imp * abs(x) ** 1.5; J = lambda x: m * x - c(x - h) - .5 * c(x) - .5 * var * x * x
    best = np.max([J(lo + (hi - lo) * u) for u in np.linspace(0, 1, 4001)], axis=0); assert (J(q) >= best - 1e-6 * np.abs(best) - 1e-3).all() and (q >= lo).all() and (q <= hi).all()


def test_planted_kick_is_found_and_pays():
    F, D, ids = world(); P, B, f = forecasts(F, D, ids); assert -1.1 < B[2009][0] < -.7
    spy = P["R"].mean(axis=1).fillna(0); o = k.backtest(P, f, spy, "2009-01-01", "2009-12-31", k.betas(P, spy), risk=40., leave=.5); assert o.net.mean() / o.net.std() * 252 ** .5 > 2


def test_nothing_later_changes_a_past_trade():
    F, D, ids = world(); t = D.get_loc("2009-06-15"); G = {n: x.copy() for n, x in F.items()}; r = np.random.default_rng(5)
    for n in G:
        G[n].iloc[t + 1:] = G[n].iloc[t + 1:] * r.uniform(.9, 1.1, G[n].iloc[t + 1:].shape)
    out = []
    for Z in (F, G):
        P, _, f = forecasts(Z, D, ids); spy = P["R"].mean(axis=1).fillna(0); out.append((f[:t + 1], k.backtest(P, f, spy, "2009-01-01", D[t + 1], k.betas(P, spy), heat=k.temperature(P), detail=True)[1]))
    np.testing.assert_allclose(out[0][0], out[1][0]); a, b = out; np.testing.assert_allclose(a[1].q, b[1].q)


def test_trades_lean_against_the_kick_and_money_adds_up():
    F, D, ids = world(); P, _, f = forecasts(F, D, ids); spy = P["R"].mean(axis=1).fillna(0) * 0; o, z = k.backtest(P, f, spy, "2009-01-01", "2009-12-31", k.betas(P, spy), hedge=0., fin=0., detail=True); d = z.q - z.h
    assert ((d * z.k)[d.abs() > 1] < 0).all() and len(z) > 500
    g = (z.q * z.y).groupby(z.day).sum(); assert np.allclose(g.to_numpy(), (o.gross * 5e7).to_numpy()[-len(g):], rtol=1e-6) and np.allclose(z.cost.sum(), o.cost.sum() * 5e7)


@pytest.mark.parametrize("day, half", [("2012-07-03", True), ("2012-11-23", True), ("2012-12-24", True), ("2012-11-16", False)])
def test_half_days(day, half):
    assert k.half_days([pd.Timestamp(day)])[0] == half
