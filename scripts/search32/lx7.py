"""Where in its range did the index close (official close, cash high and low), and what does the future do next? 2002-2012, futures settlement to settlement where clock times agree (2007 on), official closes before."""
import sys; sys.path[:0] = ["scratch"]
import numpy as np, pandas as pd
from lx2 import R, P, O
K = pd.read_parquet(O + "cash_long.parquet").pivot_table(index="date", columns="name", values="c").reindex(R.index); N = ["DAX", "CAC", "FTSE", "AEX", "SMI", "IBEX", "OMX", "BEL", "ESTX50", "MDAX", "STX50"]
K = K[N]; C = np.log(K).diff().clip(-.15, .15); H, L = P["h"][N], P["l"][N]; bad = (K > H * 1.003) | (K < L * .997); print("close outside the bar", bad.where(H.notna()).mean().round(3).to_dict()); ibs = ((K - L) / (H - L)).where(~bad).clip(0, 1) - .5; rng = np.log(H / L); sd = C.rolling(60, min_periods=30).std()
Rf = R[N].copy(); F = C.copy(); F["2007":] = Rf["2007":]; Y = (F.shift(-1) / sd).clip(-6, 6); Y2 = Y.shift(-1); s = lambda a: a.mean() / a.std() * 252 ** .5
def book(x, Y, rv, cols):
    x, Y = x[cols], Y[cols]; k = x.notna() & Y.notna(); x, Y = x.where(k), Y.where(k)
    if rv: x, Y = x.sub(x.mean(axis=1), axis=0), Y.sub(Y.mean(axis=1), axis=0)
    w = x.div(x.abs().rolling(250, min_periods=60).mean().shift(1)).clip(-3, 3); g = -(w * Y).sum(axis=1)[k.sum(axis=1) >= 3] / 8; return f"{s(g):+.2f} [" + " ".join(f"{s(g[a:b]):+.2f}" for a, b in (("2002", "2004"), ("2005", "2006"), ("2007", "2008"), ("2009", "2010"), ("2011", "2012"))) + "]"
c9 = ["DAX", "CAC", "FTSE", "AEX", "SMI", "IBEX", "OMX", "BEL", "ESTX50"]; r1 = C / sd
for n, x in {"ibs": ibs, "ibs x range": ibs * rng / sd, "last move": r1, "ibs, last move taken out": ibs - .18 * r1}.items(): print(f"{n:26s} fade, market next day {book(x, Y, 0, c9)} | country against rest {book(x, Y, 1, c9)} | rest, day after {book(x, Y2, 1, c9)}")
q = pd.cut(ibs[c9].stack() + .5, [-.01, .1, .2, .4, .6, .8, .9, 1.01]); y = F[c9].shift(-1).stack().reindex(q.index); g = y.groupby(q, observed=True); print(pd.DataFrame({"n": g.size(), "next day bp": g.mean() * 1e4, "t": g.mean() / g.sem()}).round(1).to_string())
