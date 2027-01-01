"""How does the drift per unit of arm grow with the day's mass? Linear, root or log? 2005-2012, daily files."""
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()): from law import *
a = z(raw / sd); ret_ = np.clip((n + dd - np.nanmean(np.where(ok, n + dd, np.nan), 1, keepdims=True)) / sd, -8, 8); c = np.cumsum(np.nan_to_num(ret_), 0); u = ok & (yr >= 2005)[:, None] & np.isfinite(rel)
edges = [0, .5, .65, .8, .95, 1.1, 1.3, 1.6, 2, 2.6, 3.5, 5, 50]
def slope(h, sel):
    Yy = np.zeros((T, N)); Yy[:T - h] = c[h:] - c[:T - h]; v = u & sel; v[T - h:] = False; x = np.where(v, a, 0); nn = np.maximum(v.sum(1, keepdims=True), 1); x = np.where(v, a - x.sum(1, keepdims=True) / nn, 0); A = (x * Yy).sum(1); B = (x ** 2).sum(1); b = A.sum() / B.sum(); e = A - b * B; s = (e ** 2).sum() + 2 * sum((1 - q / (h + 6)) * (e[q:] * e[:-q]).sum() for q in range(1, h + 6)); return b * 100, b * B.sum() / s ** .5
rows = []
for lo, hi in zip(edges, edges[1:]):
    s = (rel > lo) & (rel <= hi); m = float(np.median(rel[u & s])); rows.append([m, np.log(m), int((u & s).sum()), *slope(5, s), *slope(10, s), *slope(20, s)])
o = pd.DataFrame(rows, columns="volume ln n d5 t5 d10 t10 d20 t20".split()); print(o.round(2).to_string())
for h in (5, 10, 20):
    w = o[f"t{h}"] ** 2 / o[f"d{h}"] ** 2; y = o[f"d{h}"]
    for lab, f in (("constant", np.ones(len(o))), ("linear mass", o.volume), ("root mass", o.volume ** .5), ("log mass from .5", np.log(np.maximum(o.volume / .5, 1))), ("log(1+mass)", np.log1p(o.volume))): b = (w * f * y).sum() / (w * f * f).sum(); print(h, f"{lab:18s} scale {b:5.2f} chi2 {((y - b * f) ** 2 * w).sum():6.1f} on {len(o) - 1}")
    X = np.c_[np.ones(len(o)), o.ln]; W = np.diag(w); b = np.linalg.solve(X.T @ W @ X, X.T @ W @ y); print(h, "a + b ln(mass):", b.round(2), "chi2", round(float(((y - X @ b) ** 2 * w).sum()), 1), "zero at mass", round(float(np.exp(-b[0] / b[1])), 2))
q = np.nan_to_num(np.clip(rel, .05, 20), nan=1.0)
for lab, f in (("flat", np.ones_like(q)), ("log from .5", np.log(np.maximum(q / .5, 1))), ("log(1+m)", np.log1p(q)), ("root", q ** .5), ("linear", np.minimum(q, 10))):
    for p in (1, 1.5): print(f"{lab:12s} size ~ 1/sd^{p}", line(trade(target(decay(a * f, 10), power=p), "close")), flush=True)
