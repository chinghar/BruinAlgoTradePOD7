"""Do stock prices and options agree in the final test? Put-call parity at entry (call - put against stock - strike, one day in ten), the path of every European stock against the stock price stored with the options,
and stocks that stop trading before expiry. Points are gross points of the book. Usage: data2.py > reports_quake/data2.log"""
import numpy as np, pandas as pd, run2
from concurrent.futures import ThreadPoolExecutor
from netspec.edge import quake as q, quake_eu as eu

Z = run2.load("repaired"); years = range(2013, 2025); f, tx, _ = q.walk_from(Z, years, (Z.g == 0).to_numpy()); k = (Z.g > 0) & Z.fri.dt.year.isin(years); z = Z[k].copy(); z["f"], z["tx"] = f[k], tx[k]; del Z
w = q.book_by_edge(z, z.f, z.tx).attrs["w"].w; z["c"] = 0.; z.loc[w.index, "c"] = w * z.y[w.index] / q.FULL / z.fri[w.index].map(z.drop_duplicates("t").groupby("fri").t.nunique()) * 100; link = pd.read_parquet(q.RAW / "vol/link.parquet")


def parity(E, t, g):
    e = E[E["date"] == t]
    if g == 1:
        x = pd.read_parquet(eu.RAW / f"{t:%Y%m%d}.parquet"); x = x[x.fri == e.fri.iloc[0]].rename(columns={"s": "permno"}); on = ["permno", "x", "k"]
    else:
        x = pd.read_parquet(q.FAR / f"{t:%Y%m%d}.parquet"); x = x[x.fri == e.fri.iloc[0]].merge(link, on="secid"); x = x[(x.sdate <= t) & (x.edate >= t)]; on = ["permno", "secid", "k"]
    x = x[x.permno.isin(e.permno)]; m = x[x.cp == "C"].merge(x[x.cp == "P"], on=on, suffixes=("", "p")); m["m"] = (m.bid + m.ask + m.bidp + m.askp) / 2; m = m.merge(e[["permno", "mid", "lev"]], on="permno"); m = m[(m.m / m.mid - 1).abs() < 1e-4].drop_duplicates("permno"); S = m.lev * m.mid
    return pd.DataFrame({"permno": m.permno, "gap": ((m.bid + m.ask - m.bidp - m.askp) / 2 - (S - m.k)) / S})


for g, name in ((1, "Europe"), (2, "US others")):
    E = z[z.g == g]; T = list(map(pd.Timestamp, sorted(E["date"].unique())[::10]))
    with ThreadPoolExecutor(6) as ex:
        P = pd.concat(ex.map(lambda t: parity(E, t, g), T))
    n = P.groupby("permno").gap.agg(lambda v: (v.abs() > .05).mean()); bad = n.index[n > .3]
    print(f"{name}: gross points {E.c.sum():.1f}; {len(P)} straddles on {len(T)} days; parity gap in % of the stock price, 1, 50 and 99% quantiles", (P.gap.quantile([.01, .5, .99]) * 100).round(1).tolist(), f"; beyond 5%: {(P.gap.abs() > .05).mean() * 100:.2f}% of straddles; names beyond 5% on more than 30% of their days: {len(bad)}, their points {E.c[E.permno.isin(bad)].sum():.1f}")
    D, N, M = eu.moves(2010, 2023) if g == 1 else q.moves_others(2012, 2024); a, e, j = D.get_indexer(E["date"]), D.searchsorted(E.fri, side="right") - 1, np.searchsorted(N, E.permno); gone = ~np.isfinite(np.stack([M["px"][e - d, j] for d in range(3)])).any(0); print(f"  no stock price on the last three days: {gone.mean() * 100:.2f}% of straddles, {E.permno[gone].nunique()} names, points {E.c[gone].sum():.1f}")
    if g == 1:
        L = np.vstack([np.zeros(len(N)), np.cumsum(np.log1p(M["rx"]), 0)]); U = eu.underlying(); U = U[U.date.isin(D) & U.s.isin(N)]; A = np.full((len(D), len(N)), np.nan); px = pd.DataFrame(M["px"]).ffill(limit=5).to_numpy()
        for _, x in U.groupby("x"):
            A = np.where(np.isnan(A), np.log(x.pivot(index="date", columns="s", values="u").reindex(index=D, columns=N)).to_numpy(), A)
        path, opt = L[e + 1, j] - L[a + 1, j], A[e, j] - A[a, j]; ok = np.isfinite(opt); off = ok & (np.abs(path - opt) > .03); split = np.abs(path - np.log(px[e, j] / px[a, j])) > .01
        print(f"  price at expiry stored with the options: {ok.mean() * 100:.0f}% of straddles; path off by more than 3%: {off.sum() / ok.sum() * 100:.2f}%, without a split or distribution in Compustat {(off & ~split).sum() / ok.sum() * 100:.2f}%, points {E.c[off & ~split].sum():.1f}")
