"""Collision law for every stock: opening-auction price against the last close, mass = trades before the open (zero allowed). Limit orders in the opening auction. Fees and impact charged. 2006-2012."""
import sys; exec(open(__file__.replace("collall", "coll")).read().split("q = pd.DataFrame")[0]); import numpy as np, pandas as pd
from netspec.edge import kick; ladder = kick.ladder
ex = A["ex"]; big = np.exp(P["cap"].to_numpy()) > 3e6; op1 = np.where(ex == 3, 66.0, np.where(big, 13.4, 17.0)); cl1 = np.where(ex == 3, np.where(big, 10.2, 12.5), np.where(big, 4.5, 7.4)); imp = (op1 + cl1) / 1e4 / np.sqrt(.01 * av); mk = np.nanmedian(np.where(ok, day, np.nan), 1)
u = ok & P["open"].to_numpy() & np.isfinite(night) & np.isfinite(day) & np.isfinite(av) & (A["px"] >= 5) & np.isfinite(sd); lg = np.log1p(night); Gt = np.where(u, lg - np.nanmedian(np.where(u, lg, np.nan), 1, keepdims=True), np.nan)
# peers: gap against the 10 most correlated stocks
Q = {"days": D, "ids": ids, "ok": P["ok"], "R": ((1 + P["night"]) * (1 + P["day"]) - 1)}; Gp = kick.peers(Q, X={"on": pd.DataFrame(Gt, D, ids)}, moves=("on",), lim=.15)["on"].to_numpy(); pm = Gt - Gp
mass = np.where(np.nan_to_num(A["nb"]) >= 1, np.nan_to_num(mb), 0); L = np.log10(np.clip(mass, 10 ** -5., .1)); Gc = np.clip(Gt, -.12, .12); Gq = np.where(np.isfinite(Gp), np.clip(Gp, -.12, .12), Gc); yy = np.clip(dx, -.12, .12)
bins = [-5, -4.4, -3.7, -3, -2.3, -1.6, -1]; W = lambda l: np.stack([np.interp(l, bins, np.eye(len(bins))[k]) for k in range(len(bins))], -1)
q = pd.DataFrame({"t": np.nonzero(u)[0], "g": Gc[u], "gp": Gq[u], "y": yy[u], "L": L[u], "ex": ex[u], "yr": np.broadcast_to(yr[:, None], (T, N))[u]}); q = q[q.yr >= 2005]; q["b"] = pd.cut(q.L, [-5.1, -4.99, -4, -3.3, -2.6, -2, -1.5, -.9], labels=["none", "<.01%", ".01-.05%", ".05-.25%", ".25-1%", "1-3%", ">3%"])
f = lambda a, c: -(a.y * a[c]).sum() / (a[c] ** 2).sum(); print("share of the overnight move given back by the close, by mass traded before the open"); print(pd.DataFrame({"stock-days": q.groupby("b").size(), "all": q.groupby("b").apply(f, "g"), "against peers": q.groupby("b").apply(f, "gp"), **{str(y): q[q.yr == y].groupby("b").apply(f, "g") for y in range(2005, 2013)}, "NYSE": q[q.ex != 3].groupby("b").apply(f, "g"), "Nasdaq": q[q.ex == 3].groupby("b").apply(f, "g")}).round(3).to_string())
def fitp(names):
    pred = np.full((T, N), np.nan)
    for y in range(2006, 2013):
        tr = u & (yr < y)[:, None]; w = 1 / sd[tr]; X = np.concatenate([names[k][tr][:, None] * (W(L[tr]) if k != "flat" else 1) for k in names], 1) * w[:, None]; b = np.linalg.solve(X.T @ X + 1e-6 * np.trace(X.T @ X) * np.eye(X.shape[1]), X.T @ np.clip(dx[tr] * w, -5, 5)); te = u & (yr == y)[:, None]; pred[te] = np.concatenate([names[k][te][:, None] * (W(L[te]) if k != "flat" else 1) for k in names], 1) @ b
    return pred
def run(f, capital, risk, nyse=False, fac=True):
    rows = []; ind = pd.cut(P["sic"].fillna(9999), [0, 1499, 2099, 2829, 2836, 3569, 3579, 3669, 3999, 4899, 4999, 5999, 6199, 6799, 7369, 7379, 9999], labels=False).to_numpy()
    for t in np.flatnonzero(yr >= 2006):
        j = np.flatnonzero(np.isfinite(f[t]) & np.isfinite(imp[t]) & ((ex[t] != 3) if nyse else True)); n = len(j)
        if n < 5: continue
        fee = 2e-4 + .005 / A["px"][t, j]; lim = np.minimum(.03 * capital, .005 * av[t, j]); m = f[t, j].copy(); q = ladder(m, np.zeros(n), fee, imp[t, j], risk * (1.1 * sd[t, j]) ** 2 / capital, -lim, lim, leave=0.0)
        if fac:                                                                     # two passes: charge names in crowded industries
            for _ in range(3): I = np.bincount(ind[j], q, 16); m2 = f[t, j] - risk * 8e-5 * I[ind[j]] / capital * 4 - risk * 1.5e-4 * q.sum() / capital; q = .5 * q + .5 * ladder(m2, np.zeros(n), fee, imp[t, j], risk * (1.1 * sd[t, j]) ** 2 / capital, -lim, lim, leave=0.0)
        c = fee @ np.abs(q) + (imp[t, j] * np.abs(q) ** 1.5).sum(); h = -q.sum(); rows.append((D[t], (q @ day[t, j] + h * mk[t]) / capital, (c + 1e-4 * abs(h)) / capital, np.abs(q).sum() / capital, (np.abs(q) > 100).sum(), h / capital))
    o = pd.DataFrame(rows, columns="d gross cost lev n hedge".split()).set_index("d"); o["net"] = o.gross - o.cost; return o
s = lambda x: round(bt.sharpe(x, 252), 2)
F = {"flat reversal": fitp({"flat": Gc}), "collision law": fitp({"g": Gc}), "collision law + peers": fitp({"g": Gc, "p": Gq})}
for lab, f in F.items():
    for cap0, risk, ny in ((1e6, 6., False), (1e7, 6., False), (1e7, 6., True)):
        o = run(f, cap0, risk, ny); h = o.groupby(o.index.year); m = o.net.groupby(o.index + pd.offsets.MonthEnd(0)).sum(); print(f"{lab:22s} ${cap0 / 1e6:.0f}M {'NYSE only' if ny else 'all'}: gross {s(o.gross)} net {s(o.net)} monthly {round(bt.sharpe(m, 12), 2)} | vol {o.net.std() * 252 ** .5:.3f} | leverage {o.lev.mean():.2f} names {o.n.mean():.0f} | bps per $: gross {o.gross.sum() / o.lev.sum() * 1e4:.1f} cost {o.cost.sum() / o.lev.sum() * 1e4:.1f} | net by year", {y: s(x.net) for y, x in h}, flush=True)
