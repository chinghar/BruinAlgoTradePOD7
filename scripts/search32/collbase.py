"""Collision law: a price moved overnight by mass m, met at the open by the day's mass. How much of the move survives? Book with opening-auction impact. Coarse data (trades before 9:30), 2005-2012."""
import numpy as np, pandas as pd
from pathlib import Path
from netspec.edge import engine as g, bt
M = Path("data/v2/raw/micro"); P = g.load(2004, 2012); D, ids = P["days"], P["ids"]; ok = P["ok"].to_numpy(); T, N = ok.shape; yr = D.year.to_numpy()
sd = ((1 + P["night"]) * (1 + P["day"]) - 1).clip(-.25, .25).rolling(60, min_periods=40).std().shift().clip(lower=.005).to_numpy(); night, day = P["night"].to_numpy(), P["day"].to_numpy(); K = ("pb", "mb", "nb", "ad", "ah", "ma", "px", "ex"); A = {k: np.full((T, N), np.nan) for k in K}
for y in range(2004, 2013):
    d = pd.read_parquet(M / f"{y}.parquet", columns=["date", "permno", "oprc", "cprc", "vw_price_b", "total_dollar_b", "total_n_trades_b", "total_dollar_m", "vw_price_a", "total_dollar_a", "exchcd"]); i, j = D.get_indexer(d.date), ids.get_indexer(d.permno); k = (i >= 0) & (j >= 0); d, i, j = d[k], i[k], j[k]; f = lambda c: d[c].astype(float).to_numpy()
    A["pb"][i, j] = np.log(f("vw_price_b") / f("oprc")); A["mb"][i, j] = f("total_dollar_b"); A["nb"][i, j] = f("total_n_trades_b"); A["ad"][i, j] = f("total_dollar_m"); A["ma"][i, j] = f("total_dollar_a"); A["ah"][i, j] = np.log(f("vw_price_a") / f("cprc")); A["px"][i, j] = f("oprc"); A["ex"][i, j] = f("exchcd")
av = pd.DataFrame(A["ad"]).rolling(20, min_periods=10).median().shift().to_numpy(); lag = lambda a: np.vstack([np.full((1, N), np.nan), a[:-1]]); z = lambda a, u: a - np.nanmedian(np.where(u, a, np.nan), 1, keepdims=True)
gapb = np.log1p(night) + np.where(np.abs(A["pb"]) < .1, A["pb"], np.nan); u = ok & (A["nb"] >= 3) & np.isfinite(gapb) & np.isfinite(day) & (A["px"] >= 5); G = np.where(u, z(gapb, u), np.nan); m = (np.nan_to_num(A["mb"]) + np.nan_to_num(lag(A["ma"]))) / av; mb = np.nan_to_num(A["mb"]) / av; dx = day - np.nanmedian(np.where(ok, day, np.nan), 1, keepdims=True)

import numpy as np, pandas as pd
from netspec.edge import kick; ladder = kick.ladder
ex = A["ex"]; big = np.exp(P["cap"].to_numpy()) > 3e6; op1 = np.where(ex == 3, 66.0, np.where(big, 13.4, 17.0)); cl1 = np.where(ex == 3, np.where(big, 10.2, 12.5), np.where(big, 4.5, 7.4)); imp = (op1 + cl1) / 1e4 / np.sqrt(.01 * av); mk = np.nanmedian(np.where(ok, day, np.nan), 1)
u = ok & P["open"].to_numpy() & np.isfinite(night) & np.isfinite(day) & np.isfinite(av) & (A["px"] >= 5) & np.isfinite(sd); lg = np.log1p(night); Gt = np.where(u, lg - np.nanmedian(np.where(u, lg, np.nan), 1, keepdims=True), np.nan)
# peers: gap against the 10 most correlated stocks
Q = {"days": D, "ids": ids, "ok": P["ok"], "R": ((1 + P["night"]) * (1 + P["day"]) - 1)}; Gp = kick.peers(Q, X={"on": pd.DataFrame(Gt, D, ids)}, moves=("on",), lim=.15)["on"].to_numpy(); pm = Gt - Gp
mass = np.where(np.nan_to_num(A["nb"]) >= 1, np.nan_to_num(mb), 0); L = np.log10(np.clip(mass, 10 ** -5., .1)); Gc = np.clip(Gt, -.12, .12); Gq = np.where(np.isfinite(Gp), np.clip(Gp, -.12, .12), Gc); yy = np.clip(dx, -.12, .12)
bins = [-5, -4.4, -3.7, -3, -2.3, -1.6, -1]; W = lambda l: np.stack([np.interp(l, bins, np.eye(len(bins))[k]) for k in range(len(bins))], -1)
