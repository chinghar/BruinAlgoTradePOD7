"""Ablation without the auction price: known one-day states, flows by class, centres by class."""
import sys, time, numpy as np, pandas as pd; sys.path.insert(0, __file__.rsplit("/", 1)[0]); import mpole as m
from mpole import *
K0 = ["night", "morning", "afternoon", "last place", "range place", "flow"]; CH = ["charge retail", "charge 20k", "charge 50k", "charge count", "charge tick"]; CE = ["mass dipole", "buys count", "buys mass", "sells count", "sells mass", "buys 20k", "sells 20k", "buys 50k", "sells 50k", "buys retail", "sells retail"]; SH = ["spread of cloud", "before open", "high", "low", "open", "noon", "book tilt"]
m.SETS = {"D known, no kick": (K0, []), "E known + flows": (K0 + CH, []), "F known + centres": (K0 + CE, []), "G known + shape": (K0 + SH, []), "H all, no kick": (K0 + CH + CE + SH, [])}
if __name__ == "__main__":
    t0 = time.time(); m.fit(); print("fit", round(time.time() - t0), flush=True); L = "DEFGH"; J = [(k, y, y + 1 if y < 2012 else 2012, 1.5, (4.0, .01), 230.0) for k in L for y in (2006, 2008, 2010, 2012)]
    with ProcessPoolExecutor(5, mp_context=get_context("spawn")) as ex: Q = list(ex.map(book, J))
    for n, k in enumerate(L):
        o = pd.concat(Q[n * 4:n * 4 + 4]); o.to_csv(O / f"daily_{k}.csv"); s = lambda x: round(bt.sharpe(x, 252), 2); h = o.groupby(o.index.year); c = o.net - o.to * 1.5e-4; print(k, "gross", s(o.gross), "net", s(o.net), "at 3bp", s(c), "at 4bp", s(c - o.to * 1e-4), "vol", round(o.net.std() * 252 ** .5, 3), "turnover", round(o.to.mean(), 2), "| at 3bp by year", {y: s(x.net - x.to * 1.5e-4) for y, x in h}, "| bps per $", (h.gross.sum() / h.to.sum() * 1e4).round(2).to_dict(), flush=True)
    print("book", round(time.time() - t0))
