"""The arm over several days: crowd centre (every trade counts once) against centre of mass (every share counts once) over w days. Does it close too, and how fast? Daily files, 2005-2012."""
from dpan import *
I = daily(["avg_price_m", "vw_price_m", "total_n_trades_m", "total_vol_m"]); nt, vv, pa, pv = (I[k] for k in ("total_n_trades_m", "total_vol_m", "avg_price_m", "vw_price_m"))
F_ = P["cfacpr"].to_numpy() if "cfacpr" in P else None; lr = n + dd; lr = np.where(np.isfinite(lr), lr, 0); base = np.cumsum(lr, 0); cl_ = px     # split-free price level: log close in return units
la = base + np.log(pa / cl_); lv_ = base + np.log(pv / cl_); good = np.isfinite(la) & np.isfinite(lv_) & (np.abs(np.log(pa / cl_)) < .3); la, lv_, nt, vv = (np.where(good, x, 0) for x in (la, lv_, nt, vv)); nt, vv = np.nan_to_num(nt), np.nan_to_num(vv)
rs = lambda a, w: np.cumsum(a, 0) - np.vstack([np.zeros((w, N)), np.cumsum(a, 0)[:-w]])
U = ok & (yr >= 2005)[:, None] & np.isfinite(pa)
def beta(x, a, b, v0):
    Yy = np.zeros((T, N)); Yy[:T - b] = cs[b:] - cs[a - 1:T - b + a - 1]; v = v0.copy(); v[T - b:] = False; m = np.maximum(v.sum(1, keepdims=True), 1); q = np.where(v, x - np.where(v, x, 0).sum(1, keepdims=True) / m, 0); A, B = (q * Yy).sum(1), (q ** 2).sum(1); k = B > 0; A, B = A[k], B[k]; w = A.sum() / B.sum(); e = A - w * B; L = b + 20; s = (e ** 2).sum() + 2 * sum((1 - h / (L + 1)) * (e[h:] * e[:-h]).sum() for h in range(1, L + 1)); return w, s ** .5 / B.sum()
for w in (1, 2, 5, 10, 20, 60):
    ref = rs(la * nt, w) / np.maximum(rs(nt, w), 1); x = ref - rs(lv_ * vv, w) / np.maximum(rs(vv, w), 1); x = np.where(U, x / sd, 0); x = np.clip(x, *np.percentile(x[U], [.5, 99.5])); print(f"arm over {w:2d} days std {x[U].std():.4f}", "  ".join("to d%d %5.2f±%.2f (%5.2f)" % (h, *beta(x, 1, h, U), beta(x, 1, h, U)[0] * x[U].std() * 100) for h in (1, 5, 10, 20, 40)), flush=True)
