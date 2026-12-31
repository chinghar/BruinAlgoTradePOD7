import numpy as np, pandas as pd
from netspec.edge import engine as g


def world(k, seed=0, n=700, m=150):
    """Each stock gains k (in volatility units) at night and loses it by day, forever."""
    r = np.random.default_rng(seed); D = pd.bdate_range("2004-01-01", periods=n); C = pd.Index(range(1, m + 1)); u = r.normal(0, 1, m) * k
    N, Y = r.normal(0, .01, (n, m)) + .01 * u + r.normal(0, .004, (n, 1)), r.normal(0, .015, (n, m)) - .01 * u + r.normal(0, .008, (n, 1)); f = lambda x: pd.DataFrame(x, D, C)
    cl = 50 * np.cumprod((1 + N) * (1 + Y), axis=0); op = np.vstack([np.full((1, m), 50.0), cl[:-1]]) * (1 + N); return f(op), f(cl), f((1 + N) * (1 + Y) - 1), f(np.full((n, m), 1e8)), f(cl * 1e5), pd.Series(r.integers(100, 9000, m), C)


def run(w, a="2006-01-01", b="2006-08-30"):
    P = g.panel(*w); X, S = g.states(P); F, B = g.forecasts(P, X, S, 2006, 2006); E = g.exposures(P); R = g.factor_returns(P, E); return P, X, F, g.backtest(P, F, S, E, R, a, b)


sr = lambda x: x.mean() / x.std() * 252 ** .5


def test_engine_runs_on_a_real_difference_and_idles_without_one():
    o = run(world(.12))[-1]; assert sr(o.net) > 3 and o.night.sum() > 0 and o.day.sum() > 0
    z = run(world(0.0))[-1]; assert z.to.mean() < .3 * o.to.mean()


def test_panel_splits_the_day_and_nothing_later_leaks_in():
    w = world(.12); P, X, F, o = run(w); assert np.allclose((1 + P["night"]) * (1 + P["day"]) - 1, w[2])
    cut = 600; q = [x.copy() if isinstance(x, pd.DataFrame) else x for x in w]; r = np.random.default_rng(3).uniform(.9, 1.1, q[0].iloc[cut + 1:].shape)
    q[1].iloc[cut] *= 1.07; q[2].iloc[cut] = (1 + q[2].iloc[cut]) * 1.07 - 1  # the close of the cut day itself moves: orders for that close must not change
    for i in (0, 1, 2): q[i].iloc[cut + 1:] = q[i].iloc[cut + 1:] * r + (.01 if i == 2 else 0)
    P2, X2, F2, o2 = run(q); assert np.allclose(X[:cut + 1], X2[:cut + 1]) and all(np.allclose(np.nan_to_num(F[k][:cut + 1]), np.nan_to_num(F2[k][:cut + 1])) for k in F) and np.allclose(o.net.iloc[:-1][o.index[:-1] < P["days"][cut]], o2.net.iloc[:-1][o2.index[:-1] < P["days"][cut]])
