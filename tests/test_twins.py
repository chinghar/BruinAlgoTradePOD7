import numpy as np
import pandas as pd

from netspec.edge import twins as t


def _W(T=1100, m=12, k=0.05, sd=.004, hs=5e-4, seed=0):
    """m companies with two classes; the gap reverts at speed k a day."""
    rng = np.random.default_rng(seed); ix = pd.bdate_range("1997-01-01", periods=T); g = np.zeros((T, m))
    for i in range(1, T): g[i] = (1 - k) * g[i - 1] + rng.normal(0, sd, m)
    base = np.log(300) + rng.normal(0, .012, (T, m)).cumsum(0) * .9
    P = pd.DataFrame(np.exp(np.hstack([base + g / 2, base - g / 2])), ix, range(2 * m))
    r = P.pct_change()
    return dict(adj=P, px=P, r=r, dv=P * 0 + np.r_[np.full(m, 5e6), np.full(m, 2e6)], hs=P * 0 + hs), [(i, i + m) for i in range(m)]


def test_single_pair_solution_beats_a_grid():
    rng = np.random.default_rng(1); grid = np.linspace(-t.CAP, t.CAP, 4001)
    for _ in range(200):
        f, s2, p, k, b = rng.normal(0, 5e-4), rng.uniform(4e-6, 1e-4), rng.uniform(-.1, .1), rng.uniform(0, 2e-4), 1e-4
        J = lambda w: t.LAM / 2 * s2 * w ** 2 - f * w + b * np.abs(w) + k * np.abs(w - p)
        w = t.stick(np.array([f]), np.array([s2]), np.array([p]), np.array([k]), b)[0]
        assert J(w) <= J(grid).min() + 1e-12


def test_no_lookahead_in_states_forecasts_and_book():
    W, pairs = _W(); Q = t.panel(W, pairs); f, T, _ = t.forecasts(Q); cut = Q["ok"].index[850]
    V = {k: v.copy() for k, v in W.items()}
    for k in ("adj", "px"): V[k].loc[V[k].index > cut] *= 1.3
    V["r"].loc[V["r"].index > cut] = .05
    R = t.panel(V, pairs); g, S, _ = t.forecasts(R)
    for c in ("x", "v", "n", "var", "cost"): assert np.allclose(Q[c][:cut], R[c][:cut], equal_nan=True)
    y = cut.year
    assert np.isclose(T[y], S[y]) and np.allclose(f[:cut], g[:cut], equal_nan=True)
    assert np.allclose(t.book(Q, f, T, b=cut).net, t.book(R, g, S, b=cut).net)


def test_reverting_gap_pays_and_random_walk_does_not():
    sr = []
    for k in (0.05, 0.0):
        W, pairs = _W(k=k); Q = t.panel(W, pairs); f, T, B = t.forecasts(Q); o = t.book(Q, f, T, b="2001-03-01")
        assert o.side.max() <= t.TOTAL + 1e-6 and np.allclose(o.net, o.gross - o.cost - o.borrow)
        sr.append(o.net.mean() / max(o.net.std(), 1e-12) * 252 ** .5)
    assert sr[0] > 2 > sr[1] and B.x.iloc[0] < .5
    p = t.book(Q, b="2001-03-01"); assert p.held.max() > 0


def test_position_earns_only_after_the_next_close():
    W, pairs = _W(); Q = t.panel(W, pairs); f = Q["raw"] * np.nan; i = 700; f.iloc[i] = np.where(np.arange(12) == 3, 1.0, 0.0); f.iloc[i + 1:] = 0
    o = t.book(Q, f, dict.fromkeys(range(1999, 2002), 60.0), a=f.index[i], b=f.index[i + 5])
    assert o.gross.iloc[1] == 0 and np.isclose(o.gross.iloc[2], .1 * Q["d"].iloc[i + 2, 3])
