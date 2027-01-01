import numpy as np
import pandas as pd
import pytest

from netspec.edge import onsager, world as w


@pytest.mark.parametrize("seed", range(3))
def test_low_rank_step_matches_the_dense_solver(seed):
    rng = np.random.default_rng(seed); n = 30
    A, sd, f = rng.normal(0, .5, (n, 4)), rng.uniform(.05, .1, n), rng.normal(0, .005, n)
    p, c = rng.normal(0, .5, n), rng.uniform(5e-4, 2e-3, n)
    x = w.step(f, A, sd, p, c, 4e-4, 1e-10, 20000)
    C = np.eye(n) + A @ A.T; s = np.sqrt(np.diag(C))
    assert np.allclose(x, onsager.step(f, C / np.outer(s, s), sd * s, p, c, 4e-4, 1e-10, 20000), atol=1e-4)


def _panel(T=80, n=200, k=.01, seed=0):
    rng, rows = np.random.default_rng(seed), []
    for t in pd.date_range("2000-01-31", periods=T, freq="ME"):
        d = pd.DataFrame({"id": np.arange(n), "excntry": np.where(np.arange(n) < 100, "JPN", "GBR"), "eom": t, "gics": [str(1010 + 10 * (i % 5)) + "1010" for i in range(n)], "ff49": 1, "size_grp": "large"})
        for c in set(w.GAPS + w.WAVES + w.STYLE):
            d[c] = rng.normal(size=n)
        d["rvol_252d"], d["me"] = .015, rng.uniform(1, 9, n)
        d["y"] = k * (d.ret_12_1.rank(pct=True) - .5) * 4 + rng.normal(0, .06, n)
        rows.append(d)
    d = pd.concat(rows, ignore_index=True)
    d["region"], d["ind"] = d.excntry.map(w.REGION), d.gics.str.slice(0, 4)
    return d


def test_planted_gap_is_found_and_costs_lower_the_return():
    d = _panel(); u, X = w.signals(d)
    be, t = w.fit(u, X, "2010-01-01")
    assert t["ret_12_1"] > 5 and t.drop(["ret_12_1", "near_ret_12_1"]).abs().max() < 4
    f = X.to_numpy() @ be.to_numpy(); B, FR = w.prepare(u)
    o = w.backtest(u, f, B, FR, 1.5, "2003-06-01", "2006-08-31")
    z = w.backtest(u, f, B, FR, 1.5, "2003-06-01", "2006-08-31", bps=60, scale=o.attrs["scale"])
    assert o.net.mean() > z.net.mean() and np.allclose(o.net, o.gross - o.cost - o.borrow) and z.to.mean() < o.to.mean()


def test_signals_use_no_later_month():
    d = _panel(T=20); cut = d[d.eom <= "2000-12-31"]
    (u, X), (v, Y) = w.signals(d), w.signals(cut)
    assert np.allclose(X[(u.eom <= "2000-12-31").to_numpy()], Y)
