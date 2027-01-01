import numpy as np
import pandas as pd

from netspec.edge import perp as p


def test_stick_slip_solution_beats_random_feasible_books():
    rng = np.random.default_rng(0)
    for _ in range(20):
        n = 8; f, c, prev = rng.normal(.001, .002, n), rng.uniform(2e-4, 1e-3, n), rng.uniform(0, .05, n) * rng.integers(0, 2, n)
        w = p.slip(f, c, prev, .05, .2); J = lambda z: (f * z - c * np.abs(z - prev)).sum()
        assert w.sum() <= .2 + 1e-9 and w.min() >= 0 and w.max() <= .05 + 1e-12
        for _ in range(300):
            z = rng.uniform(0, .05, n) * rng.integers(0, 2, n); z *= min(1, .2 / max(z.sum(), 1e-9))
            assert J(w) >= J(z) - 1e-6


def _market(T=600, n=12, seed=0):
    rng = np.random.default_rng(seed); ix = pd.date_range("2020-01-01 08:00", periods=T, freq="8h"); c = ["BTCUSDT"] + [f"C{i}USDT" for i in range(n - 1)]
    S = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, .02, (T, n)), 0)), ix, c); g = np.zeros((T, n))
    for t in range(1, T): g[t] = .9 * g[t - 1] + rng.normal(0, 3e-4, n)
    F = S * np.exp(g + .0005); one = pd.DataFrame(1e9, ix, c)
    return dict(F=F, S=S, pay=pd.DataFrame(g, ix, c) + 1e-4, QF=one, QS=one)


def test_states_use_no_later_bar_and_pnl_adds_up():
    M = _market(); P = p.panel(M); t = P.t.unique()[5]
    C = {k: v[v.index <= t] for k, v in M.items()}; Q = p.panel(C)
    cols = ["x", "g", "v", "n", "nv", "big"]
    assert np.allclose(P[P.t == t][cols], Q[Q.t == t][cols])
    r = P[(P.t == t) & (P.coin == "C3USDT")].iloc[0]; i = M["F"].index.get_loc(t); s, f, q = M["S"]["C3USDT"], M["F"]["C3USDT"], M["pay"]["C3USDT"]
    pnl = (s.iloc[i + 22] - s.iloc[i + 1] - f.iloc[i + 22] + f.iloc[i + 1] + (q.iloc[i + 2:i + 23] * f.iloc[i + 2:i + 23]).sum()) / s.iloc[i + 1]
    assert np.isclose(r.y, pnl)


def test_costs_lower_the_return():
    M = _market(); P = p.panel(M); f = p.forecast(P, None)
    a, b = p.backtest(P, f, 2, "2020-01-01", "2021-01-01"), p.backtest(P, f, 2, "2020-01-01", "2021-01-01", 2.0)
    assert a.inv.max() <= p.TOTAL + 1e-9 and a.net.mean() > b.net.mean()
