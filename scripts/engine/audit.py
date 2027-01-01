"""Audit on the design years: the same rules with TAQ quote midpoints (just after the open, at 16:00) in place of the official auction prints. Usage: audit.py open | both"""
import sys
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from netspec.edge import engine as g, seal
import run as r


def load(y0, y1, kind):
    o = pd.concat([pd.read_parquet(g.RAW / f"open_{y}.parquet") for y in range(y0, y1 + 1)]).drop_duplicates(["date", "permno"]); P0 = g.load(y0, y1); D, C = P0["days"], P0["ids"]; f = lambda t, c: t.pivot(index="date", columns="permno", values=c).reindex(index=D, columns=C).astype("float64")
    o = o[o.permno.isin(C)]; op, prc, dv, cap = (f(o, c) for c in ("open", "prc", "dv", "cap")); ret = (1 + P0["night"]) * (1 + P0["day"]) - 1
    q = pd.concat([pd.read_parquet(seal.ROOT / f"data/v2/raw/midday/iid_{y}.parquet") for y in range(y0, y1 + 1)]).drop_duplicates(["date", "permno"]); q = q[q.permno.isin(C)]; m = lambda b, a: f(q.assign(m=((q[a] + q[b]) / 2).where((q[b] > 0) & (q[a] > q[b]) & ((q[a] - q[b]) / (q[a] + q[b]) < .01))), "m")
    mo, mc = m("ob", "oa"), m("cb", "ca"); mo, mc = mo.where((mo / op - 1).abs() < .05), mc.where((mc / prc - 1).abs() < .05); u = P0["ok"]; print("share of universe with an opening quote", round(float((mo.notna() & u).sum().sum() / u.sum().sum()), 3), "| official open minus midpoint, bps: mean %.2f, sd %.1f" % (((op / mo - 1).where(u).stack().mean() * 1e4), ((op / mo - 1).where(u).stack().std() * 1e4)), "| close: mean %.2f, sd %.1f" % (((prc / mc - 1).where(u).stack().mean() * 1e4), ((prc / mc - 1).where(u).stack().std() * 1e4)), flush=True)
    if kind == "both":  # total return between 16:00 midpoints
        k = mc.fillna(prc); ret = (1 + ret) * (k / prc) / (k / prc).shift().fillna(1.0) - 1; prc = k
    return g.panel(mo.fillna(op), prc, ret, dv.fillna(0.0), cap, P0["sic"])


def book(a):
    (y0, y1), kind = a; P = load(max(y0 - 2, 2004), y1, kind); _, S = g.states(P); F = {k: pd.read_parquet(g.RAW / f"audit_{kind}_{k}.parquet").pipe(lambda d: d.set_axis(d.columns.astype(int), axis=1)).reindex(index=P["days"], columns=P["ids"]).to_numpy() for k in ("night", "day")}
    E = g.exposures(P); return g.backtest(P, F, S, E, g.factor_returns(P, E), P["days"][np.searchsorted(P["days"].year, y0) - 5], f"{y1}-12-31", 1.5, .005, r.RISK).loc[f"{y0}-01-01":]


if __name__ == "__main__":
    kind = sys.argv[1]; P = load(2004, 2012, kind); X, S = g.states(P, g.peers(P)); F, B = g.forecasts(P, X, S, 2006, 2012); [pd.DataFrame(F[k], P["days"], P["ids"].astype(str)).to_parquet(g.RAW / f"audit_{kind}_{k}.parquet") for k in F]; del P, X, S, F
    with ProcessPoolExecutor(2, mp_context=get_context("spawn")) as ex:
        o = pd.concat(ex.map(book, [((j, min(j + 1, 2012)), kind) for j in range(2006, 2013, 2)]))
    s = r.stats(o, "2009-06-30"); h = o.groupby(o.index.year); print(kind, {k: round(float(v), 3) for k, v in s.items() if k in ("vol", "gross", "night", "day", "sr", "sr_month", "t", "alpha", "cost", "to", "lev")}); print(kind, "edge per dollar traded, bps", (h.gross.sum() / h.to.sum() * 1e4).round(2).to_dict()); r.log({"mode": "audit " + kind, "results": {kind: s}})
