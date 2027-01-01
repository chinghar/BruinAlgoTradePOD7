import numpy as np
import pandas as pd

from netspec.edge import string as st


def _S(k=.2, T=150, n=60, seed=0, hs=1e-5):
    """Bonds whose curve error decays at rate k per week on top of common level and slope shocks."""
    rng, ids = np.random.default_rng(seed), pd.Index(range(n))
    D, c = np.sort(rng.uniform(1, 15, n)), rng.uniform(2, 8, n)
    H = st.hat(D, c); u, out = rng.normal(0, 5e-4, n), []
    for t in pd.date_range("2000-01-07", periods=T, freq="W-FRI"):
        dis = u - H @ u
        new = u * (1 - k) + rng.normal(0, 5e-4 * (1 - (1 - k) ** 2) ** .5, n)
        q = -(new - u) - rng.normal(0, 1e-3) - rng.normal(0, 1e-4) * D
        F = pd.DataFrame({"peer": dis, "rest": dis * 0, "inertia": dis * 0}, ids)
        out.append(dict(F=F, P=H, u=dis, ok=np.ones(n, bool), D=D, y=pd.Series(q, ids), hs=np.full(n, hs), sd=np.full(n, 4e-4), signal=t, entry=t + pd.Timedelta(days=3), exit=t + pd.Timedelta(days=10)))
        u = new
    return out


def test_hat_reproduces_level_slope_and_never_uses_the_bond_itself():
    rng = np.random.default_rng(0); D, c = np.sort(rng.uniform(1, 18, 150)), rng.uniform(1, 9, 150)
    H = st.hat(D, c)
    assert np.allclose(H.sum(1), 1) and np.allclose(np.diag(H), 0)
    assert np.abs(H @ (3 + .1 * D) - 3 - .1 * D)[5:-5].max() < .01


def test_planted_spring_is_found_and_book_is_hedged_and_pays_costs():
    S = _S(); b, t = st.fit(S, "2000-01-01", "2004-01-01", ["peer"])
    assert abs(b["peer"] - .2) < .03 and t["peer"] > 10
    o = st.backtest(S, "2000-02-01", "2004-01-01", b, 5.0)
    assert o.net.mean() / o.net.std() * 52 ** .5 > 3
    level = [s["y"].mean() for s in S if s["entry"] >= pd.Timestamp("2000-02-01")][:len(o)]
    assert abs(np.corrcoef(o.gross, level)[0, 1]) < .25
    hi = st.backtest(_S(hs=1e-3), "2000-02-01", "2004-01-01", b, 5.0)
    assert hi.to.mean() < o.to.mean()


def test_auction_kick_is_short_before_long_after_and_spreads_to_neighbours():
    V = st.velocity(60, np.array([[30, 10.]]), 5, .7)
    c = list(st.TERMS).index(10)
    assert (V[15:30, c] < 0).all() and (V[30:45, c] > 0).all() and V[:15].any() == False
    assert abs(V[30, c]) > abs(V[30, c - 1]) > abs(V[30, 0]) > 0
    w = st.window(60, np.array([[30, 10.]]))
    assert w[25:30, c].sum() == -5 and w[30:35, c].sum() == 5 and np.abs(w).sum() == 10
