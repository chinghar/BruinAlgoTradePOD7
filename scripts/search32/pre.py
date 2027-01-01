"""Trades before the open as a light cloud: how far did the price go overnight and how much mass moved it? Does the day session pull it back? 2005-2012."""
import numpy as np, pandas as pd
from pathlib import Path
from netspec.edge import engine as g
M = Path("data/v2/raw/micro"); O = Path(__file__).parent / "mp"; P = g.load(2004, 2012); D, ids = P["days"], P["ids"]; _, S_ = g.states(P); ok = P["ok"].to_numpy(); T, N = ok.shape
sd = ((1 + P["night"]) * (1 + P["day"]) - 1).clip(-.25, .25).rolling(60, min_periods=40).std().shift().clip(lower=.005).to_numpy(); night = P["night"].to_numpy(); day = P["day"].to_numpy(); pb, mb, nb, ad = (np.full((T, N), np.nan) for _ in range(4))
for y in range(2004, 2013):
    d = pd.read_parquet(M / f"{y}.parquet", columns=["date", "permno", "oprc", "vw_price_b", "total_dollar_b", "total_n_trades_b", "total_dollar_m"]); i, j = D.get_indexer(d.date), ids.get_indexer(d.permno); k = (i >= 0) & (j >= 0); d, i, j = d[k], i[k], j[k]; pb[i, j] = np.log(d.vw_price_b.astype(float) / d.oprc.astype(float)); mb[i, j] = d.total_dollar_b.astype(float); nb[i, j] = d.total_n_trades_b.astype(float); ad[i, j] = d.total_dollar_m.astype(float)
av = pd.DataFrame(ad).rolling(20, min_periods=10).median().shift().to_numpy(); z = lambda a: a - np.nanmean(np.where(ok, a, np.nan), 1, keepdims=True)
gapb = np.where(nb >= 3, np.log1p(night) + np.where(np.abs(pb) < .1, pb, np.nan), np.nan); have = np.isfinite(gapb) & ok; yr = D.year.to_numpy(); print("share of stock-days with 3+ trades before the open", {y: round(float(have[yr == y].sum() / ok[yr == y].sum()), 2) for y in range(2005, 2013)})
m = np.log(mb / av); ydz = np.clip(z(day) / sd, -5, 5); G = np.clip(z(gapb) / sd, -4, 4); Gt = np.clip(z(np.log1p(night)) / sd, -4, 4); 
def ic(x, y, u): return pd.Series([pd.Series(x[t][u[t]]).rank().corr(pd.Series(y[t][u[t]]).rank()) if u[t].sum() > 50 else np.nan for t in range(T)]).groupby(yr).mean() * 100
f = np.isfinite(ydz); print("IC x100 with the same day's session: gap from trades before the open", ic(G, ydz, have & f).round(1).to_dict()); print("true open gap, same stock-days", ic(Gt, ydz, have & f & np.isfinite(Gt)).round(1).to_dict()); print("true open gap, all", ic(Gt, ydz, ok & f & np.isfinite(Gt)).round(1).to_dict())
u = have & f & np.isfinite(m); q = pd.DataFrame({"y": z(day)[u] * 1e4, "G": G[u], "m": m[u], "yr": np.broadcast_to(yr[:, None], (T, N))[u], "last": (np.clip(pb, -.1, .1) / sd)[u]}); q = q[q.yr >= 2005]; q["Gb"] = pd.cut(q.G, [-9, -1, -.4, -.15, .15, .4, 1, 9]); q["mb"] = pd.qcut(q.m, 4, labels=["light", "2", "3", "heavy"]); print("mean day session, bp, by overnight move (sd) and mass traded before the open"); print(q.groupby(["mb", "Gb"]).y.mean().unstack().round(0).to_string()); print(q.groupby(["mb", "Gb"]).y.size().unstack().to_string())
for a in ((2005, 2008), (2009, 2012)): w = q[q.yr.between(*a)]; print(a, w.groupby(["mb", "Gb"]).y.mean().unstack().round(0).to_string())
