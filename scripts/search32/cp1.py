"""Creep law on design years: d_y(t) = beta_y * (x(t) + kappa * sum_l exp(-(l-1)/tau) x(t-l)); one kappa and tau for all years of the strip. Shape, stability, and a book on years 2-4."""
import numpy as np, pandas as pd
exec(open("scratch/fu2.py").read().split("eq = [")[0])
idx = front(504880); x = d[d.id == 712879].sort_values(["fut", "date"]).copy(); x["r"] = x.groupby("fut").px.transform(lambda p: np.log(p / p.shift(1))).clip(-.2, .2); x["yr"] = x.expiration.dt.year - x.date.dt.year; D = x.pivot_table(index="date", columns="yr", values="r")[[1, 2, 3, 4, 5]]; idx = idx.reindex(D.index).fillna(0)
L = 15; X = np.column_stack([idx.shift(l) for l in range(L + 1)]); ok = np.isfinite(X).all(1); s = lambda a: a.mean() / a.std() * 252 ** .5
print("free kernel, strip mean years 2-4, as share of the first-day move"); m = D[[2, 3, 4]].mean(1); k = ok & m.notna().to_numpy()
for a, b in (("2008", "2010-06"), ("2010-07", "2012"), ("2008", "2012")):
    q = k & (D.index >= a) & (D.index <= pd.Timestamp(b) + pd.offsets.MonthEnd(0 if len(b) > 4 else 12)); c = np.linalg.lstsq(np.c_[np.ones(q.sum()), X[q]], m[q], rcond=None)[0][1:]; print(a, b, q.sum(), np.round(c / c[0], 2), "sum of lags 1-5", round(c[1:6].sum() / c[0], 2), "6-15", round(c[6:].sum() / c[0], 2))
def fit(t0, t1, cols):
    best = None
    for tau in (.5, 1, 1.5, 2, 3, 4, 6, 9):
        w = np.exp(-np.arange(L) / tau); c = X[t0:t1, 1:] @ w; A = np.c_[X[t0:t1, 0], c]; num = den = 0; e = 0
        for y in cols:
            z = D[y].to_numpy()[t0:t1]; g = np.isfinite(z) & np.isfinite(A).all(1); b = np.linalg.lstsq(A[g], z[g], rcond=None)[0]; e += ((z[g] - A[g] @ b) ** 2).sum(); num += b[1]; den += b[0]
        if best is None or e < best[0]: best = (e, tau, num / den)
    return best[1], best[2]
def run(cols, kind, cost, lag, win=500, start=250, thr=1.5):
    n = len(D); pos = {y: np.zeros(n) for y in cols}; be = {y: np.full(n, np.nan) for y in cols}; P = []; par = (2, .2)
    for t in range(start, n):
        a = max(L, t - win)
        if (t - start) % 21 == 0: par = fit(a, t, cols); P.append(par)
        w = np.exp(-np.arange(L) / par[0]); 
        for y in cols:
            z = D[y].to_numpy()[a:t]; u = X[a:t, 0]; g = np.isfinite(z) & np.isfinite(u); be[y][t] = (u[g] * z[g]).sum() / (u[g] ** 2).sum()
            # drift still to come after tonight, summed over the days ahead
            now = np.array([X[t, j] for j in range(L)]); f = be[y][t] * par[1] * sum(np.exp(-(i - 1) / par[0]) * now[j] for j in range(L) for i in range(j + 1, L + 1)) if kind == "creep" else {"lag1": be[y][t] * par[1] * X[t, 0], "own": np.nansum(D[y].to_numpy()[t - 4:t + 1]) * .2}[kind]
            p = pos[y][t - 1]; pos[y][t] = np.sign(f) if abs(f) > thr * cost else (p if p * f > 0 else 0)
    out = []
    for y in cols:
        q = pd.Series(pos[y], D.index).shift(lag).fillna(0); r = D[y] - pd.Series(be[y], D.index).shift(1) * idx; out.append(pd.DataFrame({"g": q.shift(1) * r, "t": q.diff().abs().shift(1)}))
    g = sum(o.g.fillna(0) for o in out).iloc[start + 2:] / len(cols); tr = sum(o.t.fillna(0) for o in out).iloc[start + 2:] / len(cols); return g, tr, P
for cols in ([2, 3, 4], [1, 2, 3, 4]):
    for kind in ("creep", "lag1", "own"):
        for lag in (0, 1):
            g, tr, P = run(cols, kind, .0010, lag); n = lambda c: g - c * tr; y = n(.001).groupby(g.index.year).sum() * 100; print(cols, kind, "lag", lag, f"gross {s(g):+.2f} 10bp {s(n(.001)):+.2f} 20bp {s(n(.002)):+.2f} 30bp {s(n(.003)):+.2f} ret10 {n(.001).mean()*25200:+.1f}% turn/yr {tr.mean()*252:.0f}", y.round(1).to_dict(), ("tau,kappa " + str([(a, round(b, 2)) for a, b in P[::9]])) if kind == "creep" else "")
for thr in (.5, 1, 2, 3): g, tr, _ = run([2, 3, 4], "creep", .0010, 0, thr=thr); print("threshold", thr, round(s(g - .001 * tr), 2), round(s(g - .002 * tr), 2), "turn", round(tr.mean() * 252))
