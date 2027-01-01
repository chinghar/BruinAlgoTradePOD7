import numpy as np
import pandas as pd

from netspec.edge import trap


def _M(n=400, m=6, seed=0):
    rng = np.random.default_rng(seed)
    r = rng.normal(0, .03, (n, m))
    r[200, 0] = .3; r[201:, 0] = rng.normal(0, .002, n - 201)      # kick then frozen: a deal
    r[200, 1] = .3                                                 # kick, stays hot
    r[260, 0] = -.25; r[261:, 0] = rng.normal(0, .03, n - 261)     # the deal breaks
    return dict(days=pd.bdate_range("2003-01-01", periods=n), ids=np.arange(m), r=r, p=np.full((n, m), 20.), dv=np.full((n, m), 1e7), dead=np.full(m, n))


def test_only_the_frozen_stock_is_bought_and_it_is_sold_after_the_break():
    M = _M(); Z = trap.signals(M)
    H = trap.positions(M, Z, Z["own"])
    assert not H[:, 1:].any()
    d = np.flatnonzero(H[:, 0])
    assert d[0] == 211 and d[-1] == 259  # first full cold window, and out at the close of the break day


def test_no_look_ahead_and_break_loss_is_taken():
    M = _M(); Z = trap.signals(M); H = trap.positions(M, Z, Z["own"])
    cut = {**M, **{k: M[k][:240] for k in ("days", "r", "p", "dv")}, "dead": np.minimum(M["dead"], 240)}
    Zc = trap.signals(cut)
    assert (Zc["own"] == Z["own"][:240]).all()
    o = trap.backtest(M, H, "2003-01-01", "2004-12-31")
    assert o.gross.min() < -.05 * .2 and np.allclose(o.gross - o.net, o.cost)
