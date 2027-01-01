"""Rate strips as a stiff elastic rod: how fast do kinks of each wavelength relax, and does fading them pay after a quarter-tick? Euribor (Eurex 2007-, LIFFE 2009-), Short Sterling, Euroswiss, STIBOR. To 2012."""
import sys; sys.path[:0] = ["scratch"]
import numpy as np, pandas as pd
from lx2 import d
s = lambda a: a.mean() / a.std() * 252 ** .5
def panel(i):
    x = d[(d.id == i) & (d.expiration.dt.month % 3 == 0) & (d.ttm > 20)]; x = x[x.ex == x.groupby("ex").vol.sum().idxmax()].sort_values(["fut", "date"]).copy(); x["k"] = x.groupby("date").expiration.rank(method="dense").astype(int); return x
for nm, i in {"Euribor Eurex": 762473, "Euribor LIFFE": 762479, "Short Sterling": 762469, "Euroswiss": 762468, "STIBOR": 768919}.items():
    x = panel(i); px = x.pivot_table(index="date", columns="expiration", values="px") * 100; v = x.pivot_table(index="date", columns="k", values="vol"); q = np.sort(px.columns); n = (v.median() > 50).sum(); print(f"\n{nm}: {px.index[0].date()} to {px.index[-1].date()}, days {len(px)}, contracts with volume {n}, median volume", v.median().round().astype(int).tolist()[:16], "price step", np.round(np.median(np.unique(np.diff(np.unique((px.stack() * 1000).round())))) / 1000, 3))
    F = pd.DataFrame({q[j]: px[q[j - 1]] - 2 * px[q[j]] + px[q[j + 1]] for j in range(1, len(q) - 1)}); age = x.pivot_table(index="date", columns="expiration", values="k").reindex(columns=F.columns); ok = (age >= 2) & (age <= max(n, 7)); D = F.diff()
    dev = F - F.rolling(40, min_periods=20).mean(); print("fly: daily sd bp", round(D.where(ok).stack().std(), 2), "| level sd around its 40-day mean", round(dev.where(ok).stack().std(), 2), "| next-day give-back per bp", round((dev.where(ok) * D.shift(-1)).stack().sum() / (dev.where(ok) ** 2).stack().sum(), 3), "| a day later", round((dev.where(ok) * D.shift(-2)).stack().sum() / (dev.where(ok) ** 2).stack().sum(), 3))
    for thr in (.75, 1.5, 2.5):
        p = pd.DataFrame(0., F.index, F.columns); a, o = dev.to_numpy(), ok.to_numpy(); P = p.to_numpy().copy()
        for t in range(1, len(P)): P[t] = np.where(~o[t] | ~np.isfinite(a[t]), 0, np.where(np.abs(a[t]) > thr, -np.sign(a[t]), np.where(P[t - 1] * a[t] < 0, P[t - 1], 0)))
        P = pd.DataFrame(P, F.index, F.columns).shift(1); g = (P.shift(1) * D).sum(axis=1); c = P.diff().abs().sum(axis=1).shift(1) * .25; print(f"  enter at {thr} bp, a day late: gross {s(g):+.2f} net of .25 bp a side {s(g - c):+.2f}, gain per trade {g.sum() / max(1, P.diff().abs().sum().sum() / 2):.2f} bp, trades a year {P.diff().abs().sum().sum() / 2 / len(P) * 252:.0f}, by year", (g - c).groupby(g.index.year).sum().round(0).to_dict())
    Q = x[x.k <= max(n, 7)].pivot_table(index="date", columns="k", values="px").dropna() * 100
    if len(Q) > 200 and Q.shape[1] >= 6:
        K = Q.shape[1]; B = np.array([[np.cos(np.pi * m * (j + .5) / K) for j in range(K)] for m in range(K)]); A = pd.DataFrame((Q.sub(Q.mean(axis=1), axis=0)).to_numpy() @ B.T * 2 / K, Q.index); rate = {}
        for m in range(1, K): a = A[m] - A[m].rolling(60, min_periods=30).mean(); rate[m] = round(-(a * a.shift(-5).sub(a)).sum() / (a ** 2).sum(), 2)
        print("  share of a kink gone after 5 days, by half-waves along the strip:", rate)
