"""Hysteresis loops: signed area between each stock's price path (against its industry) and its volume (against normal), rolling windows of days. 2005-2012."""
from dpan import *
U = ok & (yr >= 2005)[:, None]; r_ = np.where(np.isfinite(n + dd), np.clip(n + dd, -.15, .15), 0); ri = r_.copy()
for g_ in range(ind.max() + 1): c = ind == g_; m = ok[:, c]; ri[:, c] -= np.where(m.sum(1) >= 5, (r_[:, c] * m).sum(1) / np.maximum(m.sum(1), 1), np.nansum(r_ * ok, 1) / np.maximum(ok.sum(1), 1))[:, None]
x = np.cumsum(ri / np.where(np.isfinite(sd), sd, .02), 0); lv = np.log(np.where(vol > 0, vol, np.nan)); q = lv - pd.DataFrame(lv).rolling(60, min_periods=30).mean().shift().to_numpy(); q = q - np.nanmean(np.where(ok, q, np.nan), 1, keepdims=True); q = np.clip(np.nan_to_num(q), -2, 2)
rs = lambda a, w: np.vstack([np.full((w - 1, N), np.nan), np.cumsum(np.vstack([np.zeros((1, N)), a]), 0)[w:] - np.cumsum(np.vstack([np.zeros((1, N)), a]), 0)[:-w]])
def area(w):
    p = np.zeros((T, N)); p[1:] = x[:-1] * q[1:] - x[1:] * q[:-1]; A = .5 * rs(p, w - 1); lag = lambda a: np.vstack([np.full((w - 1, N), np.nan), a[:-(w - 1)]]); a_, b_ = rs(x, w) / w, rs(q, w) / w; return A + .5 * (b_ * (x - lag(x)) - a_ * (q - lag(q)))
H = ((1, 1), (2, 5), (6, 20), (2, 20)); M = {}
for w in (5, 10, 20, 40, 60): M[f"loop {w} days"] = area(w) / w
dx = np.vstack([np.zeros((1, N)), np.diff(x, axis=0)]); M["price after volume, 20d"] = rs(dx * np.vstack([np.zeros((1, N)), q[:-1]]), 20); M["volume after price, 20d"] = rs(np.vstack([np.zeros((1, N)), dx[:-1]]) * q, 20); M["same day, 20d"] = rs(dx * q, 20); M["plain 20-day return"] = rs(dx, 20); Q = {k: z(v) for k, v in M.items()}
for k, v in Q.items(): print(f"{k:26s}", "  ".join("d%d-%d %5.2f (%4.1f)" % (a, b, *slope(v, a, b, U)) for a, b in H), flush=True)
for k in ("loop 10 days", "loop 20 days", "loop 60 days", "price after volume, 20d", "volume after price, 20d"):
    s = np.sign(slope(Q[k], 2, 20, U)[0]); print(f"{k:26s} sign {s:+.0f}", line(trade(target(s * Q[k]), "close")), flush=True)
