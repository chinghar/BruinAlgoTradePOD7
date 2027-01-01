"""Torque book traded at the opening auction after the measured day. No look-ahead. Opening-auction impact (Goyal, Jegadeesh, Wu): NYSE 13.4 large, 17.0 small; Nasdaq 66 bp at 1% of daily volume. 2005-2012."""
import io, contextlib
from tbase import *
with contextlib.redirect_stdout(io.StringIO()): from ang import decay, r
E_ = np.nan_to_num(np.asarray(g.exposures(P), float)); NI, DA = np.nan_to_num(np.expm1(n)), np.nan_to_num(np.expm1(dd)); avs = np.where(np.isfinite(av), av, 3e7); io_ = np.where(ex == 3, 66., np.where(big, 13.4, 17.)) / 1e4 / np.sqrt(.01 * avs); ic_ = np.where(ex == 3, np.where(big, 10.2, 12.5), np.where(big, 4.5, 7.4)) / 1e4 / np.sqrt(.01 * avs); pxx = np.where(px > 0, px, 30); tradable = P["open"].to_numpy()
def target(L_, gross=2.0, cap=.02, neut=E_, power=1.0):
    W = np.where(ok & np.isfinite(sd), L_ / sd ** power, 0); act = ok & np.isfinite(sd)
    for _ in range(2):
        a = np.zeros_like(W)
        for g_ in range(ind.max() + 1): c_ = ind == g_; k_ = act[:, c_].sum(1, keepdims=True); a[:, c_] = np.where(act[:, c_], W[:, c_].sum(1, keepdims=True) / np.maximum(k_, 1), 0) * (k_ > 2)
        W = np.where(act, W - a, 0)
        if neut is not None:
            for t in range(T):
                j = np.flatnonzero(act[t])
                if len(j) > 100: F = neut[t, j]; W[t, j] -= F @ np.linalg.lstsq(F, W[t, j], rcond=None)[0]
        W = np.clip(W / np.maximum(np.abs(W).sum(1, keepdims=True), 1e-9) * gross, -cap, cap)
    return W
def trade(W, when="open", band=.25, capital=1e7, lag=0, bmult=None):
    """when open: W[t] is reached at the open of t+1. when close: W[t] is reached at the close of t+lag. Band in units of the average position, wider where trading costs more."""
    act = ok; sc = band * 2.0 / np.maximum(act.sum(1), 1)[:, None] * (1 if bmult is None else bmult); H = np.zeros_like(W)
    for t in range(1, T):
        d_ = W[t] - H[t - 1]; H[t] = H[t - 1] + np.sign(d_) * np.maximum(np.abs(d_) - sc[t], 0); H[t] = np.where(act[t], H[t], 0)
        if when == "open" and t + 1 < T: H[t] = np.where(tradable[t + 1], H[t], H[t - 1])
    if when == "close" and lag: H = np.vstack([np.zeros((lag, N)), H[:-lag]])
    tr = np.diff(H, axis=0, prepend=np.zeros((1, N))); im = (io_ if when == "open" else ic_) * np.sqrt(np.abs(tr) * capital); cost = ((1e-4 + .0025 / pxx + im) * np.abs(tr)).sum(1) + np.maximum(-H, 0).sum(1) * .005 / 252; prev = np.vstack([np.zeros((1, N)), H[:-1]])
    if when == "open": gr = (prev[:-1] * NI[1:]).sum(1) + (H[:-1] * DA[1:]).sum(1)
    else: gr = (H[:-1] * R[1:]).sum(1)
    return pd.DataFrame({"gross": gr, "cost": cost[:-1], "net": gr - cost[:-1], "to": np.abs(tr).sum(1)[:-1], "n": (H != 0).sum(1)[:-1]}, index=D[1:])["2005":]
def arms():
    V = {k: np.full((T, N), np.nan) for k in ("D0", "D1", "D3")}
    for y in range(2004, 2013):
        a = pd.read_parquet(f"data/v2/raw/micro/{y}.parquet", columns=["date", "permno", "avg_price_m", "vw_price_m", "total_n_trades_m", "total_dollar_m", "total_vol_m", "oprc", "osize", "cprc", "csize"]); i, j = D.get_indexer(a.date), ids.get_indexer(a.permno); k = (i >= 0) & (j >= 0); a, i, j = a[k], i[k], j[k]; f = {c: a[c].astype(float).to_numpy() for c in a.columns if c not in ("date", "permno")}; nt, v, vw, av_ = f["total_n_trades_m"], f["total_vol_m"], f["vw_price_m"], f["avg_price_m"]
        for q, (o, c) in {"D0": (0, 0), "D1": (1, 0), "D3": (1, 1)}.items(): V[q][i, j] = np.log((av_ * nt - o * f["oprc"] - c * f["cprc"]) / (nt - o - c) / ((vw * v - o * f["oprc"] * f["osize"] - c * f["cprc"] * f["csize"]) / (v - o * f["osize"] - c * f["csize"])))
    return V
def arm(x): z = np.clip(x / sd, -1.5, 1.5); z = z - np.nanmean(np.where(ok, z, np.nan), 1, keepdims=True); return np.nan_to_num(np.clip(z / np.nanstd(z[ok]), -4, 4)) * ok
if __name__ == "__main__":
    V = arms(); nas = np.where(ex == 3, 2.5, 1.0)
    for k, lab in (("D0", "all prints"), ("D1", "without opening auction"), ("D3", "without both auctions")):
        for hl in (5, 10, 20):
            W = target(decay(arm(V[k]) * r, hl)); rep(f"{lab}, half-life {hl}, next open, $10M", trade(W))
            if k == "D1": rep("     $3M", trade(W, capital=3e6)); rep("     $10M, band .5", trade(W, band=.5)); rep("     $10M, band .25, wider on Nasdaq", trade(W, bmult=nas)); rep("     $30M, band .5, wider on Nasdaq", trade(W, band=.5, bmult=nas, capital=3e7))
