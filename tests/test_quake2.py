import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from netspec.edge import quake as q, quake_eu as eu

spec = importlib.util.spec_from_file_location("quake_panel", Path(__file__).with_name("test_quake.py")); panel = importlib.util.module_from_spec(spec); spec.loader.exec_module(panel)


def _groups(**k):
    """The same made-up market twice: group 0 teaches, group 1 is new."""
    Z = pd.concat([panel._panel(0, **k).assign(g=0), panel._panel(1).assign(g=1)], ignore_index=True); Z["T"] = Z.t + 10 ** 6 * Z.g; return Z


def test_new_securities_teach_nothing():
    A, B = _groups(), _groups(); new = B.g == 1; B.loc[new, "y"] = -5 * B.y[new]; B.loc[new, "rv"] += 2
    (fa, _, wa), (fb, _, wb) = (q.walk_from(Z, [2008], (Z.g == 0).to_numpy()) for Z in (A, B)); k = A.fri.dt.year == 2008; assert fa[k].notna().all() and np.allclose(fa[k], fb[k]) and wa == wb
    r = pd.DataFrame({"f": fa, "y": A.y})[k & new].groupby(A["T"]).corr().iloc[::2, 1]; assert r.mean() > .2                                                 # the law carries over


def test_book_follows_opportunity():
    Z = _groups(); f, tx, _ = q.walk_from(Z, [2008], (Z.g == 0).to_numpy()); k = (Z.fri.dt.year == 2008) & (Z.g == 1); o = q.book_by_edge(Z[k], f[k], tx[k]); w = o.attrs["w"].w; side = w.groupby([Z.t[w.index], w > 0]).sum().unstack()
    assert np.allclose(side[True], -side[False]) and side[True].max() <= 1 + 1e-9 and w.abs().max() <= .05 + 1e-9 and np.allclose(o.net, o.gross - o.cost) and o.net.mean() > 0
    need = side[True] + (w.abs() * q.MARGIN * Z.lev[w.index])[w < 0].groupby(Z.t[w.index]).sum(); assert need.max() <= q.FULL + 1e-9
    thin = q.book_by_edge(Z[k], f[k] * .3, tx[k]); assert thin.used.mean() < o.used.mean()
    up = Z[k].assign(hs=np.where(f[k] - f[k].groupby(Z["T"][k]).transform("mean") > 0, .01, 9.)); assert q.book_by_edge(up, f[k], tx[k]).used.sum() == 0                                                                                                      # no short side, no trade


def test_second_month():
    D = pd.bdate_range("2012-01-02", "2012-12-31"); P = q.plan_far(2012, 2012, D); assert len(P) > 200
    for d, f in P:
        later = [x for x in q.fridays(d.year, d.year + 1) if x >= d]; assert f == later[1]


def test_european_moves_undo_splits_and_keep_dividends(monkeypatch, tmp_path):
    D = pd.bdate_range("2020-01-01", periods=30); n = 200; px = np.full((30, n), 100.); aj, tr = np.ones((30, n)), np.ones((30, n)); cur = np.full((30, n), "EUR", dtype=object)
    px[10:, 0] = 25; aj[:10, 0] = 4; px[12:, 1] = 97; tr[12:, 1] = 100 / 97; px[15:, 2] = 40; tr[15:, 2] = 2.5; px[20:, 3] = 2600; cur[20:, 3] = "CZK"              # split; dividend; spin-off; change of currency
    d = pd.DataFrame({"s": np.tile(np.arange(n), 30), "date": np.repeat(D, n), "px": px.ravel(), "aj": aj.ravel(), "tr": tr.ravel(), "cur": cur.ravel(), "v": 1.}); monkeypatch.setattr(eu, "stocks", lambda y: d[d.date.dt.year == y]); T, names, M = eu.moves(2020, 2020)
    assert len(T) == 30 and np.abs(M["rx"][:, [0, 2, 3]]).max() < 1e-6 and abs(M["rx"][12, 1] + .03) < 1e-6 and abs(M["r"][12, 1]) < 1e-6
    U = pd.DataFrame({"s": 5, "x": 1, "date": D, "u": 100., "n": 2}); U.loc[20, "u"] = 90.; monkeypatch.setattr(eu, "underlying", lambda: U); ok = eu.at_close(T, names, M); assert (5, 1) in ok[D[19]] and (5, 1) in ok[D[21]] and D[20] not in ok                # a stale stock price is caught
