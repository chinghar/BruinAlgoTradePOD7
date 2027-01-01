"""Stress transfer: do reports and shocks of peers in the last weeks forecast straddle returns of a company? US common stocks, 1998-2012."""
import numpy as np, pandas as pd, scipy.sparse as sp, sys
from netspec.edge import quake as q, heat
D, names, M = q.moves(1997, 2012); E = q.reports(D, names); X = q.states(D, names, M, E); T, N = len(D), len(names)
rc = np.clip(M["r"], -.5, .5); e = np.nan_to_num(rc - M["m"][:, None]); sd = np.exp(X["h252"]) / 252 ** .5
two = e.copy(); two[:-1] += e[1:]
i, j = E.i.to_numpy(), E.j.to_numpy(); ok = (i > 1) & (i < T - 2); i, j = i[ok], j[ok]
u = np.log(np.maximum(np.abs(two[i, j]) / sd[i - 1, j], .05) / X["quake"][i - 1, j]); signed = two[i, j] / sd[i - 1, j]
ok = np.isfinite(u) & np.isfinite(signed); i, j, u, signed = i[ok], j[ok], np.clip(u[ok], -4, 2), np.clip(signed[ok], -12, 12)
# one number per report: surprise in size against the stock's own habit, known two days after the report
S, C, G = np.zeros((T, N), "float32"), np.zeros((T, N), "float32"), np.zeros((T, N), "float32"); S[i + 2, j] = u; C[i + 2, j] = 1; G[i + 2, j] = signed
cum = lambda A, n: (lambda c: c - np.vstack([np.zeros((n, N), c.dtype), c[:-n]]))(np.cumsum(A.astype("float64"), 0))
Sw, Cw, Gw = cum(S, 40), cum(C, 40), cum(G, 40); mS = Sw.sum(1) / np.maximum(Cw.sum(1), 1)

cols = {"qs": Sw / np.maximum(Cw, 1), "has": (Cw > 0) * 1.}
net = heat.load_network(); P = {k: np.full((T, N), np.nan, "float32") for k in ("pq", "pn", "psg", "pabs", "pshock", "pq_far")}
new = np.maximum(X["shock"], 0)
for y in sorted(set(D.year)):
    t = np.flatnonzero(D.year == y); live = np.flatnonzero(np.isfinite(X["h63"][t]).any(0)); W = sp.csr_matrix(heat.weights(names[live], D[t[0]], *net)).astype("float64")
    B = lambda A: A[np.ix_(t, live)]
    cnt = (W @ B(Cw).T).T; ex = (W @ (B(Sw) - mS[t][:, None] * B(Cw)).T).T; sg = (W @ B(Gw).T).T
    hv = np.isfinite(B(X["h63"])).astype(float); tot = (W @ hv.T).T
    P["pq"][np.ix_(t, live)] = ex / (cnt + .1 * np.maximum(tot, 1e-9)); P["pn"][np.ix_(t, live)] = cnt / np.maximum(tot, 1e-9); P["psg"][np.ix_(t, live)] = sg / (cnt + .1 * np.maximum(tot, 1e-9)); P["pshock"][np.ix_(t, live)] = np.where(tot > 0, (W @ B(new).T).T / np.maximum(tot, 1e-9), np.nan)
Z = pd.read_parquet("data/v2/raw/quake_panels/design.parquet"); ti, ji = D.searchsorted(Z.date) - 1, np.searchsorted(names, Z.permno)
for k in ("pq", "pn", "psg", "pshock"): Z[k] = P[k][ti, ji]
Z["mS"] = mS[ti]; Z["left"] = Z.n; Z = Z[Z.y.abs() < 20].dropna(subset=["iv", "h63", "h252", "month", "year"]); b, _ = q.budget(Z, (Z.date < "2004-01-01").to_numpy()); F = q.forces(Z, b)
Z = pd.concat([Z, F.add_prefix("f_")], axis=1); Z.to_parquet("scratch/st1.parquet")
def fm(Q, x, y="y"):
    o = []
    for t, g in Q.groupby("t"):
        if len(g) < 40: continue
        A = g[x].to_numpy(float); A = A - A.mean(0); o.append(np.linalg.lstsq(A, (g[y] - g[y].mean()).clip(-1, 3).to_numpy(float), rcond=None)[0])
    o = np.array(o); n = len(o); m = o.mean(0); u = o - m; v = (u ** 2).mean(0)
    for l in range(1, 21): v += 2 * (1 - l / 21) * (u[l:] * u[:-l]).mean(0)
    return m, m / np.sqrt(v / n), n
FF = list("f_" + c for c in F.columns)
for nm, sel in (("due", Z.due), ("not due", ~Z.due)):
    for a, c in (("1998", "2005-12-31"), ("2006", "2012-12-31")):
        Q = Z[sel & (Z.date >= a) & (Z.date <= c)].dropna(subset=["pq", "pshock"]).copy()
        for k in ("pq", "pshock", "psg"): Q[k] = Q[k] / Q[k].std()
        for X_ in (["pq"], ["pq", "pshock", "psg"], ["pq", "pshock", "psg"] + FF):
            m, t_, n = fm(Q, X_); print(nm, a, len(Q), n, " ".join(f"{x} {100*u:+.2f}({w:+.1f})" for x, u, w in zip(X_, m, t_)))
        Q["gap"] = Q.rv - Q.iv; m, t_, n = fm(Q, ["pq", "pshock", "psg"] + FF, "gap"); print("   realised-implied", f"pq {m[0]:+.4f}({t_[0]:+.1f}) pshock {m[1]:+.4f}({t_[1]:+.1f})")
