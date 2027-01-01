"""Wider universe (price $5 and up, average daily volume $5M and up) for the torque: panels, costs, closing-auction book. 2004-2012, close to close."""
import numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from netspec.edge import engine as g, bt
Y0, Y1 = 2004, 2012; RAW = "data/v2/raw"; MINV, MINP = 5e6, 5.
o = pd.concat([pd.read_parquet(f"{RAW}/engine/open_{y}.parquet") for y in range(Y0, Y1 + 1)]).drop_duplicates(["date", "permno"]); keep = o.assign(b=(o.dv > MINV) & (o.prc >= MINP)).groupby("permno").b.sum(); ids = pd.Index(sorted(keep[keep >= 20].index)); o = o[o.permno.isin(ids)]
r_ = pd.concat([pd.read_parquet(f"{RAW}/crsp_{y}.parquet", columns=["permno", "date", "ret"], filters=[("permno", "in", list(ids))]) for y in range(Y0, Y1 + 1)]).drop_duplicates(["date", "permno"]); D = pd.DatetimeIndex(sorted(r_.date.unique())); pv_ = lambda t, c: t.pivot(index="date", columns="permno", values=c).reindex(index=D, columns=ids).astype("float64")
P = g.panel(pv_(o, "open"), pv_(o, "prc"), pv_(r_, "ret"), pv_(o, "dv").fillna(0.0), pv_(o, "cap"), o.drop_duplicates("permno").set_index("permno").sic.reindex(ids)); ret, prc, dv = pv_(r_, "ret"), pv_(o, "prc"), pv_(o, "dv").fillna(0.0)
adv = dv.rolling(21, min_periods=15).mean().shift(); P["ok"] = ((prc >= MINP).shift(fill_value=False) & (adv >= MINV) & (ret.notna().rolling(126).sum().shift() >= 120)); ok = P["ok"].to_numpy(bool); T, N = ok.shape; yr = D.year.to_numpy(); adv = adv.to_numpy()
R = np.nan_to_num(ret.to_numpy()); sd = ret.clip(-.25, .25).rolling(60, min_periods=40).std().shift().clip(lower=.005).to_numpy(); E_ = np.nan_to_num(g.exposures(P)).astype("float32"); ind = pd.factorize((P["sic"].fillna(9999) // 100).to_numpy().astype(int))[0]; cap = np.exp(P["cap"].to_numpy()); V = {k: np.full((T, N), np.nan) for k in ("D1", "D3")}; px, ex = prc.to_numpy(), np.full((T, N), np.nan)
for y in range(Y0, Y1 + 1):
    a = pd.concat([pd.read_parquet(f"{RAW}/micro/{p}{y}.parquet", columns=["date", "permno", "exchcd", "avg_price_m", "vw_price_m", "total_n_trades_m", "total_vol_m", "oprc", "osize", "cprc", "csize"]) for p in ("", "s")]).drop_duplicates(["date", "permno"]); i, j = D.get_indexer(a.date), ids.get_indexer(a.permno); k = (i >= 0) & (j >= 0); a, i, j = a[k], i[k], j[k]; f = {c: a[c].astype(float).to_numpy() for c in a.columns if c not in ("date", "permno")}; nt, v, vw, av_ = f["total_n_trades_m"], f["total_vol_m"], f["vw_price_m"], f["avg_price_m"]; ex[i, j] = f["exchcd"]
    for q_, c in (("D1", 0), ("D3", 1)): V[q_][i, j] = np.log((av_ * nt - f["oprc"] - c * f["cprc"]) / (nt - 1 - c) / ((vw * v - f["oprc"] * f["osize"] - c * f["cprc"] * f["csize"]) / (v - f["osize"] - c * f["csize"])))
ex = pd.DataFrame(ex).ffill().to_numpy(); big = cap > 3e6; ic_ = np.where(ex == 3, np.where(big, 10.2, 12.5), np.where(big, 4.5, 7.4)) / 1e4 / np.sqrt(.01 * np.maximum(adv, 1e6)); pxx = np.where(px > 0, px, 20)
rel_ = np.clip((ret.to_numpy() - np.nanmean(np.where(ok, ret.to_numpy(), np.nan), 1, keepdims=True)) / sd, -8, 8); cs = np.cumsum(np.nan_to_num(rel_), 0)
def decay(x, hl):
    a = .5 ** (1 / hl); o_ = np.zeros_like(x); o_[0] = x[0]
    for t in range(1, len(x)): o_[t] = a * o_[t - 1] + x[t]
    return o_
def zc(x, c=.12): x = np.where(ok & np.isfinite(x), x / sd, np.nan); x = np.clip(x - np.nanmedian(x, 1, keepdims=True), -c, c); x = x - np.nanmean(x, 1, keepdims=True); return np.nan_to_num(x)
def target(L, gross=2.0, cap_=.02, size=None):
    act = ok & np.isfinite(sd); W = np.where(act, L / sd * (1 if size is None else size), 0)
    for _ in range(2):
        a = np.zeros_like(W)
        for g_ in range(ind.max() + 1): c_ = ind == g_; k_ = act[:, c_].sum(1, keepdims=True); a[:, c_] = np.where(act[:, c_], W[:, c_].sum(1, keepdims=True) / np.maximum(k_, 1), 0) * (k_ > 2)
        W = np.where(act, W - a, 0)
        for t in range(T):
            j = np.flatnonzero(act[t])
            if len(j) > 100: F = E_[t, j].astype(float); W[t, j] -= F @ np.linalg.lstsq(F, W[t, j], rcond=None)[0]
        W = np.clip(W / np.maximum(np.abs(W).sum(1, keepdims=True), 1e-9) * gross, -cap_, cap_)
    return W
def trade(W, band=.25, capital=1e7, lag=0, mult=1.0):
    sc = band * 2.0 / np.maximum(ok.sum(1), 1); H = np.zeros_like(W)
    for t in range(1, T): d_ = W[t] - H[t - 1]; H[t] = np.where(ok[t], H[t - 1] + np.sign(d_) * np.maximum(np.abs(d_) - sc[t], 0), 0)
    if lag: H = np.vstack([np.zeros((lag, N)), H[:-lag]])
    tr = np.diff(H, axis=0, prepend=np.zeros((1, N))); cost = ((1e-4 + .0025 / pxx + ic_ * np.sqrt(np.abs(tr) * capital)) * np.abs(tr)).sum(1) * mult + np.maximum(-H, 0).sum(1) * .005 / 252; gr = (H[:-1] * R[1:]).sum(1); return pd.DataFrame({"gross": gr, "cost": cost[:-1], "net": gr - cost[:-1], "to": np.abs(tr).sum(1)[:-1], "n": (H != 0).sum(1)[:-1]}, index=D[1:])["2005":]
s_ = lambda x: round(bt.sharpe(x, 252), 2)
def line(o_): return f"net {s_(o_.net):5.2f} / {round(bt.sharpe(o_.net.groupby(o_.index + pd.offsets.MonthEnd(0)).sum(), 12), 2):5.2f}  gross {s_(o_.gross):5.2f} to {o_.to.mean():.2f} vol {o_.net.std() * 252 ** .5:.3f} names {o_.n.mean():.0f} by year {[s_(x.net) for _, x in o_.groupby(o_.index.year)]}"
def beta(x, a, b, v0):
    Yy = np.zeros((T, N)); Yy[:T - b] = cs[b:] - cs[a - 1:T - b + a - 1]; v = v0.copy(); v[T - b:] = False; m = np.maximum(v.sum(1, keepdims=True), 1); q = np.where(v, x - np.where(v, x, 0).sum(1, keepdims=True) / m, 0); A, B = (q * Yy).sum(1), (q ** 2).sum(1); k = B > 0; A, B = A[k], B[k]; w = A.sum() / B.sum(); e = A - w * B; L = b + 4; s = (e ** 2).sum() + 2 * sum((1 - h / (L + 1)) * (e[h:] * e[:-h]).sum() for h in range(1, L + 1)); return w, s ** .5 / B.sum()
