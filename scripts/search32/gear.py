"""Torque passed on through the peer network: arms of a stock's 20 closest peers (correlation of industry-free returns, past 250 days). Also: is the next-day response earned overnight or in the day? Daily files, 2005-2012."""
from dpan import *
import modes
U = ok & (yr >= 2005)[:, None]; V = arms(); q = z(np.clip(V["D3"] / sd, -1.5, 1.5), U=ok); U &= np.isfinite(V["D3"])
Rx = modes.Rx; st = modes.st; Pn = np.full((T, N), np.nan); Pr = Pn.copy()
for a, b in zip(st, np.r_[st[1:], T]):
    if a < 120: continue
    c = np.flatnonzero(ok[max(a - 21, 0):b].any(0)); e = Rx[max(a - 250, 0):a][:, c]; e = e - e.mean(1, keepdims=True); e = (e - e.mean(0)) / np.maximum(e.std(0), 1e-4); C_ = e.T @ e / len(e); np.fill_diagonal(C_, -1); top = np.argpartition(-C_, 20, axis=1)[:, :20]; w = np.maximum(np.take_along_axis(C_, top, 1), 0); w /= np.maximum(w.sum(1, keepdims=True), 1e-9)
    for t in range(a, b): Pn[t, c] = (q[t, c][top] * w).sum(1); Pr[t, c] = (np.nan_to_num(ret_[t, c])[top] * w).sum(1)
P1 = z(Pn, U=U); own = np.where(U, q, 0); print("corr own arm, peers' arm", round(float(np.corrcoef(own[U], P1[U])[0, 1]), 3))
H = ((1, 1), (2, 5), (6, 10), (11, 20), (2, 10))
for k, x in {"own arm": own, "peers' arm": P1, "own minus peers": z(own - Pn, U=U), "peers' return today": z(Pr, U=U)}.items(): print(f"{k:22s}", "  ".join("d%d-%d %5.2f (%5.1f)" % (a, b, *slope(x, a, b, U)) for a, b in H), flush=True)
xs = lambda y: np.clip((y - np.nanmean(np.where(ok, y, np.nan), 1, keepdims=True)) / sd, -8, 8); save = cs.copy()
for k, y in {"overnight": n, "in the day": dd}.items(): cs[:] = np.cumsum(np.nan_to_num(xs(y)), 0); print(f"own arm, {k:12s}", "  ".join("d%d-%d %5.2f (%5.1f)" % (a, b, *slope(own, a, b, U)) for a, b in H), flush=True)
