import numpy as np
import pandas as pd

from netspec.edge import close as c


def _world(T=700, seed=0, push=.15, fade=-.15, poke=None):
    """Quotes in which the common move goes on into the close and peer gaps fade."""
    rng = np.random.default_rng(seed); S = ["SPY", "QQQ", "IWM", "XLF", "XLE", "XLK"]; D = pd.bdate_range("2004-01-02", periods=T); n = len(S)
    m, g = rng.normal(0, .01, (T, 1)), rng.normal(0, .004, (T, n)); g -= g.mean(1, keepdims=True); x = m + g
    y = push * .25 * m + fade * .25 * g + rng.normal(0, .001, (T, n))
    if poke is not None:
        y[poke:] = -y[poke:] * 3
    end = np.exp(np.cumsum(x + y, 0)) * 100; prev = np.vstack([np.full(n, 100.), end[:-1]]); f = lambda a: pd.DataFrame(a, D, S)
    s, half = prev * np.exp(x), np.full((T, n), 1e-5)
    Q = {k: {"mid": f(v), "hs": f(half)} for k, v in ((898, prev * np.exp(x * .8)), (928, s), (929, s), (958, end), (959, end))}
    return Q, f(end / prev - 1), f(end)


def test_split_learns_push_and_fade_and_pays():
    P = c.panel(*_world()); S, h = c.split(P); f, B = c.forecast(P, S, h, hot=False); b = B["eq", 2006]
    assert b[0] > 0 > b[2]
    a = S["cx"] + S["gx"]; k = S["cx"].notna(); assert np.allclose(a[k].stack(), P["x"].clip(-6, 6)[k].stack(), equal_nan=True)
    o = c.backtest(P, f, "2006-01-01", "2006-12-31"); assert o.net.mean() > 0 and np.allclose(o.net, o.gross - o.cost)


def test_forecasts_and_positions_ignore_what_comes_later():
    A, B = (c.panel(*_world(poke=k)) for k in (None, 600)); fa, fb = (c.forecast(P, *c.split(P))[0] for P in (A, B)); t = A["days"][599]
    assert np.allclose(fa.loc[:t].dropna(how="all"), fb.loc[:t].dropna(how="all")) and fa.loc[:t].notna().any().all()
    wa, wb = (c.backtest(P, f, "2006-01-01", str(t.date())).attrs["W"][t] for P, f in ((A, fa), (B, fb))); assert np.allclose(wa, wb)


def test_dividend_does_not_look_like_a_move():
    Q, R, P = _world(); i = 300; Q = {k: {"mid": v["mid"].copy(), "hs": v["hs"]} for k, v in Q.items()}; P = P.copy(); base = c.panel(Q, R, P)["x"].iloc[i]
    for v in Q.values():
        v["mid"].iloc[i:] *= .98
    P.iloc[i:] *= .98  # price drops 2% on the ex-day, total return unchanged
    assert np.allclose(c.panel(Q, R, P)["x"].iloc[i], base)
