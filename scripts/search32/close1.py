"""Does the arm close? Cumulative move of the price, in units of the arm itself, after 1..60 days. Regression of forward return on arm, both in daily standard deviations. 2005-2012."""
from dpan import *
V = arms()
def beta(x, a, b, U):
    Yy = np.zeros((T, N)); Yy[:T - b] = cs[b:] - cs[a - 1:T - b + a - 1]; v = U.copy(); v[T - b:] = False; m = np.maximum(v.sum(1, keepdims=True), 1); q = np.where(v, x - np.where(v, x, 0).sum(1, keepdims=True) / m, 0); A, B = (q * Yy).sum(1), (q ** 2).sum(1); k = B > 0; A, B = A[k], B[k]; w = A.sum() / B.sum(); e = A - w * B; L = b + 4; s = (e ** 2).sum() + 2 * sum((1 - h / (L + 1)) * (e[h:] * e[:-h]).sum() for h in range(1, L + 1)); return w, s ** .5 / B.sum()
for k in ("D3", "D1", "D0"):
    U = ok & (yr >= 2005)[:, None] & np.isfinite(V[k]); x = np.where(U, V[k] / sd, 0); lo, hi = np.percentile(x[U], [.5, 99.5])
    for lab, y in (("clipped at .5%", np.clip(x, lo, hi)), ("clipped at 2%", np.clip(x, *np.percentile(x[U], [2, 98]))), ("clipped at 1.5 sd", np.clip(x, -1.5, 1.5))): print(k, f"{lab:18s} std {y[U].std():.4f}", "  ".join("to d%d %.2f±%.2f" % (h, *beta(y, 1, h, U)) for h in (1, 2, 3, 5, 10, 20, 40, 60)), flush=True)
