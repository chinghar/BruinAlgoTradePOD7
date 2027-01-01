"""Shared panels for the torque tests."""
import sys
"""Cloud states on heavy-volume days against ordinary days: forward returns from the next open. 2005-2012."""
import numpy as np, pandas as pd
from pathlib import Path
from netspec.edge import engine as g
O = Path(__file__).parent / "mp"; P = g.load(2004, 2012); D, ids = P["days"], P["ids"]; ok = P["ok"].to_numpy(); X = np.load(O / "X.npy", mmap_mode="r"); nm = pd.read_csv(O / "names.csv", header=None)[0].tolist(); T, N = ok.shape; yr = D.year.to_numpy()
vol = np.full((T, N), np.nan)
for y in range(2004, 2013):
    d = pd.read_parquet(f"data/v2/raw/micro/{y}.parquet", columns=["date", "permno", "total_dollar_m"]); i, j = D.get_indexer(d.date), ids.get_indexer(d.permno); k = (i >= 0) & (j >= 0); vol[i[k], j[k]] = d.total_dollar_m.astype(float).to_numpy()[k]
rel = vol / pd.DataFrame(vol).rolling(20, min_periods=10).median().shift().to_numpy(); n, dd = np.log1p(P["night"].clip(-.5, .5).to_numpy()), np.log1p(P["day"].clip(-.5, .5).to_numpy()); tot = pd.DataFrame(np.nan_to_num(n + dd)); sd = ((1 + P["night"]) * (1 + P["day"]) - 1).clip(-.25, .25).rolling(60, min_periods=40).std().shift().clip(lower=.005).to_numpy()
cum = tot.cumsum().to_numpy(); f = lambda h: np.vstack([cum[h:], np.full((h, N), np.nan)]) - cum - np.vstack([np.nan_to_num(n)[1:], np.full((1, N), np.nan)])      # from next open to close of day t+h
Y = {h: f(h) for h in (1, 5, 20)}; Y["night"] = np.vstack([n[1:], np.full((1, N), np.nan)])
Y = {h: np.clip((v - np.nanmean(np.where(ok, v, np.nan), 1, keepdims=True)) / sd, -8, 8) for h, v in Y.items()}

from netspec.edge import bt
C = np.load(O / "C.npy", mmap_mode="r"); cn = pd.read_csv(O / "cnames.csv", header=None)[0].tolist(); av = pd.DataFrame(vol).rolling(20, min_periods=10).median().shift().to_numpy(); px = np.full((T, N), np.nan); ex = px.copy()
for y in range(2004, 2013): d = pd.read_parquet(f"data/v2/raw/micro/{y}.parquet", columns=["date", "permno", "cprc", "exchcd"]); i, j = D.get_indexer(d.date), ids.get_indexer(d.permno); k = (i >= 0) & (j >= 0); px[i[k], j[k]] = d.cprc.astype(float).to_numpy()[k]; ex[i[k], j[k]] = d.exchcd.to_numpy()[k]
R = np.exp(n + dd) - 1; R = np.where(np.isfinite(R), R, 0); big = np.exp(P["cap"].to_numpy()) > 3e6; imp = np.where(ex == 3, np.where(big, 10.2, 12.5), np.where(big, 4.5, 7.4)) / 1e4 / np.sqrt(.01 * av); ind = (P["sic"].fillna(9999) // 100).to_numpy().astype(int); ind = pd.factorize(ind)[0]
ok5 = pd.DataFrame(ok).shift(-1).fillna(False).to_numpy(bool)
def dm(x, u): return x - np.nanmean(np.where(u, x, np.nan), 1, keepdims=True)
def book(sig, K, capital=1e7, half=None, lag=1, cap=.02, gross=2.0):
    """sig[t, j]: push known after day t's close; enter at close t+lag; equal decay or K-day flat holding; inverse-variance sizing, industry-neutral"""
    s = np.nan_to_num(sig); c = np.cumsum(s, 0); H = c.copy(); H[K:] -= c[:-K]; W = H / sd; W = np.where(np.isfinite(W) & ok, W, 0)
    for _ in range(2):
        m = np.zeros((T, ind.max() + 1)); cnt = m.copy(); act = W != 0
        a = np.zeros_like(W)
        for g_ in range(ind.max() + 1): c_ = ind == g_; z = W[:, c_]; k_ = act[:, c_].sum(1, keepdims=True); a[:, c_] = np.where(act[:, c_], z.sum(1, keepdims=True) / np.maximum(k_, 1), 0) * (k_ > 2)
        W = W - a; q = np.abs(W).sum(1, keepdims=True); W = np.clip(W / np.maximum(q, 1e-9) * gross, -cap, cap)
    W = np.vstack([np.zeros((lag, N)), W[:-lag]]) if lag else W; tr = np.diff(W, axis=0, prepend=np.zeros((1, N))); usd = np.abs(tr) * capital; fee = (1e-4 + .0025 / np.where(px > 0, px, 30)) * np.abs(tr); im = np.where(np.isfinite(imp), imp, 1.7e-6) * np.sqrt(usd) * np.abs(tr); g0 = (W[:-1] * R[1:]).sum(1); cost = (fee + im).sum(1)[:-1] + np.maximum(-W, 0).sum(1)[:-1] * .005 / 252
    return pd.DataFrame({"gross": g0, "cost": cost, "net": g0 - cost, "to": np.abs(tr).sum(1)[:-1], "n": (W != 0).sum(1)[:-1]}, index=D[1:])["2005":]
s_ = lambda x: round(bt.sharpe(x, 252), 2)
def rep(lab, o): h = o.groupby(o.index.year); m = o.net.groupby(o.index + pd.offsets.MonthEnd(0)).sum(); print(f"{lab:58s} gross {s_(o.gross):5} net {s_(o.net):5} monthly {round(bt.sharpe(m, 12), 2):5} | vol {o.net.std() * 252 ** .5:.3f} to/day {o.to.mean():.2f} cost/yr {o.cost.mean() * 252:.3f} names {o.n.mean():.0f} | net by year", [s_(x.net) for _, x in h], flush=True)
