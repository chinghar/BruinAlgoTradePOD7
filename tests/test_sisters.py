import numpy as np, pandas as pd
from netspec.edge import sisters as s


def world(pull, seed=0, n=700, issuers=25, each=4):
    """Series of one issuer share a random walk; each has its own gap that decays at rate `pull`."""
    g = np.random.default_rng(seed); D = pd.bdate_range("2004-01-01", periods=n); rows = []
    for i in range(issuers):
        w = np.cumsum(g.normal(0, .003, 2 * n))
        for j in range(each):
            x = np.zeros(2 * n)
            for t in range(1, 2 * n):
                x[t] = x[t - 1] * (1 - pull) + g.normal(0, .003)
            p = 25 * np.exp(w + x); h = .0003
            rows.append(pd.DataFrame({"date": D, "id": f"I{i}.PR{j}", "root": f"I{i}", "b1": p[::2] * (1 - h), "a1": p[::2] * (1 + h), "b4": p[1::2] * (1 - h), "a4": p[1::2] * (1 + h), "dv": 2e6}))
    q = pd.concat(rows); return q, q[["date", "id"]].assign(div=1e-9)  # a series must have a dividend on record


def run(q, v, a="2006-01-01", b="2006-08-30"):
    P = s.panel(q, v); S = s.states(P); f, B, life = s.forecasts(P, S, 2006, 2006); return P, S, f, B, life, s.backtest(P, S, f, life, a, b)


def test_springs_are_found_and_noise_is_not_traded():
    *_, B, life, o = run(*world(.05)); assert sum(B[2006]) < 0 and o.net.mean() / o.net.std() * 252 ** .5 > 2
    o0 = run(*world(0.0))[-1]; assert o0.gross.mean() / max(o0.gross.std(), 1e-12) * 252 ** .5 < 2


def test_no_look_ahead():
    q, v = world(.05); D = sorted(q.date.unique()); cut = D[600]; P, S, f, B, life, o = run(q, v)
    q2 = q.copy(); m = q2.date > cut; q2.loc[m, ["b1", "a1", "b4", "a4"]] *= np.random.default_rng(1).uniform(.97, 1.03, (m.sum(), 1)); P2, S2, f2, B2, _, o2 = run(q2, v)
    assert np.allclose(f[:cut].fillna(0), f2[:cut].fillna(0)) and np.allclose(o.net[:cut], o2.net[:cut])


def test_dividend_is_added_back():
    q, _ = world(.05, n=80, issuers=2); D = sorted(q.date.unique()); i = q.id.iloc[0]; k = (q.id == i) & (q.date >= D[50]); q.loc[k, ["b1", "a1", "b4", "a4"]] -= .4
    P = s.panel(q, pd.DataFrame({"date": [D[50]], "id": [i], "div": [.4]})); assert abs(P["r4"].loc[D[50], i]) < .02 and abs(P["r1"].loc[D[49], i]) < .02


def test_a_series_that_vanishes_is_closed_and_low_priced_longs_lose():
    q, v = world(.05); D = sorted(q.date.unique()); P, S, f, B, life, o = run(q, v); i = f.loc[D[600]:].iloc[0].idxmax()
    q2 = q[~((q.id == i) & (q.date > D[610]))]; *_, o2 = run(q2, v); assert np.allclose(o.net[:D[610]], o2.net[:D[610]]) and o2.held.iloc[-1] <= o.n.max() and np.isfinite(o2.net).all()
