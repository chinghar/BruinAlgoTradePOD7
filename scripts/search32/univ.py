"""Is the closing law universal? Price move over 5 and 10 days per unit of arm, by kind of stock and day. Daily files without auction prints, 2005-2012, arm clipped at .5% tails."""
from dpan import *
V = arms(); U = ok & (yr >= 2005)[:, None] & np.isfinite(V["D3"]); x0 = np.where(U, V["D3"] / sd, 0); lo, hi = np.percentile(x0[U], [.5, 99.5]); x0 = np.clip(x0, lo, hi)
def beta(x, a, b, v0):
    Yy = np.zeros((T, N)); Yy[:T - b] = cs[b:] - cs[a - 1:T - b + a - 1]; v = v0.copy(); v[T - b:] = False; m = np.maximum(v.sum(1, keepdims=True), 1); q = np.where(v, x - np.where(v, x, 0).sum(1, keepdims=True) / m, 0); A, B = (q * Yy).sum(1), (q ** 2).sum(1); k = B > 0; A, B = A[k], B[k]; w = A.sum() / B.sum(); e = A - w * B; L = b + 4; s = (e ** 2).sum() + 2 * sum((1 - h / (L + 1)) * (e[h:] * e[:-h]).sum() for h in range(1, L + 1)); return w, s ** .5 / B.sum()
def grp(name, y, qs=5, labs=None):
    r_ = pd.DataFrame(np.where(U, y, np.nan)).rank(axis=1, pct=True).to_numpy() if labs is None else None
    for k in range(qs): v = U & (r_ > k / qs) & (r_ <= (k + 1) / qs) if labs is None else U & (y == labs[k]); print(f"{name:22s} {('group %d of %d' % (k + 1, qs)) if labs is None else str(labs[k]):14s} std {x0[v].std():.4f} n {v.sum():8d}", "  ".join("to d%d %.2f±%.2f" % (h, *beta(x0, 1, h, v)) for h in (1, 5, 10)), flush=True)
grp("all", np.ones((T, N)), 1, [1.0]); grp("market value", P["cap"].to_numpy()); grp("daily sd", sd); grp("share price", px); grp("dollar volume", av); grp("volume against normal", rel); grp("exchange", np.where(ex == 3, 3, 1), 2, [1, 3]); grp("sign of the arm", np.where(x0 > 0, 1, -1), 2, [-1, 1])
for y in range(2005, 2013): v = U & (yr == y)[:, None]; print(f"{'year':22s} {y:<14d} std {x0[v].std():.4f} n {v.sum():8d}", "  ".join("to d%d %.2f±%.2f" % (h, *beta(x0, 1, h, v)) for h in (1, 5, 10)), flush=True)
