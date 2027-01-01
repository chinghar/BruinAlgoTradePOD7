"""Attempts to break version 2 of the auction book after a pass. Usage: attack.py FIRSTYEAR LASTYEAR (real quotes of 15:59:50). Prints only; nothing here can change the frozen rule."""
import gc, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import run as r, run2 as v
from netspec.edge import bt, kick as k

first, y1 = int(sys.argv[1]), int(sys.argv[2]); M = r.spy(2003, y1); B, parts = None, {}
ALT = {"as tested": {}, "fee 2 bp": dict(fee=2e-4), "fee 3 bp": dict(fee=3e-4), "fee 4 bp": dict(fee=4e-4), "trades half as large": dict(share=.005), "free to trade with the kick": dict(offset=False), "no hedge cost, no financing": dict(hedge=0.0, fin=0.0)}


def group(kind):
    global B
    P, S, P2, S2 = v.feed(kind, y1, first, True); be, h = k.betas(P, M), k.temperature(P); B = B or k.fit(P, S, v.USE, range(first, y1 + 1)); f = k.predict(P2, S2, v.USE, B); del S, S2; gc.collect(); ok = P2["ok"]; O = {}
    go = lambda Q=P2, g=f, **kw: k.backtest(Q, g, M, f"{first}-01-01", f"{y1}-12-31", be, **{**r.BOOK, "heat": h, **kw})
    for n, kw in ALT.items(): O[n] = go(**kw)
    O["as tested"], z = go(detail=True); g, q = np.random.default_rng(1), np.full(ok.shape, np.nan)
    for t in np.flatnonzero(ok.any(axis=1)):  # placebo: every stock gets another stock's forecast of the same day
        j = np.flatnonzero(ok.to_numpy()[t]); q[t, j] = f[t, g.permutation(j)]
    O["forecasts shuffled between stocks"] = go(g=q, offset=False); O["forecasts one day late"] = go(g=pd.DataFrame(f, ok.index, ok.columns).shift().where(ok).to_numpy(), offset=False); O["signs turned"] = go(g=-f, offset=False)
    O["Nasdaq and Arca: only prints at or beyond the last quote"] = go({**P2, "auc": P2["auc"].where(~inside(kind, P, P2), 0.0)})
    rank = P2["adv"].where(ok).rank(axis=1, ascending=False)
    for n, m in (("200 most traded", rank <= 200), ("all but the 200", rank > 200), ("price above $20", P2["P"].shift() > 20), ("no month ends, no expiry days", pd.DataFrame(np.repeat(~special(P2["days"])[:, None], ok.shape[1], 1), ok.index, ok.columns))): O[n] = go({**P2, "ok": ok & m}, np.where(ok & m, f, np.nan))
    z["p"] = z.q * z.y - z.cost; return O, z[["day", "permno", "h", "q", "k", "y", "cost", "p"]]


def inside(kind, P, P2):
    """Nasdaq orders that trade only in the cross (IO) cannot buy above the 16:00 bid or sell below the 16:00 ask: no fill when the print lies between the two."""
    tag = "" if kind == "stocks" else "others_"; q = pd.concat([pd.read_parquet(k.RAW / f"iid_{tag}{y}.parquet", columns=["date", "permno", "cb", "ca", "exchcd"]) for y in range(first, y1 + 1)]).drop_duplicates(["date", "permno"]); q["h"] = (q.ca - q.cb) / (q.ca + q.cb)
    g = lambda c: q.pivot(index="date", columns="permno", values=c).reindex(index=P["days"], columns=P["ids"]); return (P["k"].abs() < g("h") * .999) & (g("exchcd") > 2)


def special(D):
    last = np.r_[D.month[1:] != D.month[:-1], True]; return last | ((D.dayofweek == 4) & (D.day >= 15) & (D.day <= 21))


(A, za), (O, zo) = group("stocks"), group("others"); T = {}
for n in A:
    o = A[n][v.ADD].add(O[n][v.ADD].reindex(A[n].index), fill_value=0.0); m = o.net.groupby(o.index.to_period("M")).sum(); T[n] = dict(net=bt.sharpe(o.net, 252), month=bt.sharpe(m, 12), ret=o.net.mean() * 25200, edge=o.gross.sum() / o.to.sum() * 1e4, paid=o.cost.sum() / o.to.sum() * 1e4, to=o.to.mean(), lev=o.lev.mean()); parts[n] = o
print(pd.DataFrame(T).T.round(2).to_string()); b = parts["as tested"]; y = b.groupby(b.index.year); print("by year: bps earned and paid per dollar traded", pd.DataFrame(dict(edge=y.gross.sum() / y.to.sum() * 1e4, paid=y.cost.sum() / y.to.sum() * 1e4, net=y.net.sum() * 100)).round(2).T.to_dict("list"))
x = b.net.sort_values(); print("net Sharpe without the 20 best days", round(bt.sharpe(x[:-20], 252), 2), "| without the 20 best and 20 worst", round(bt.sharpe(x[20:-20], 252), 2), "| without 2020", round(bt.sharpe(b.net[b.index.year != 2020], 252), 2)); z = pd.concat([za, zo]); u = z.groupby("permno").p.sum().sort_values(); print("securities", len(u), "| share with a profit", round((u > 0).mean(), 2), "| profit from the 20 best, as a share of the total", round(u[-20:].sum() / u.sum(), 2))
w = z.assign(s=np.sign(z.q)).groupby("s")[["p"]].sum(); print("profit from longs and shorts, before the hedge, $M", (w.p / 1e6).round(1).to_dict()); z.to_parquet(k.RAW / f"trades_{first}_{y1}.parquet")
