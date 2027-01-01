"""Tide test: dates on which three or more insiders report (vesting, grants) repeat each year. Returns around the date predicted from last year's calendar. 2004-2012."""
import numpy as np, pandas as pd, sys
V = "data/v2/raw/vest/"
def panel(y0, y1, pmin=5, adv=5e6):
    x = pd.concat([pd.read_parquet(f"data/v2/raw/crsp_{y}.parquet", columns=["permno", "date", "prc", "ret", "vol", "shrout", "shrcd", "exchcd", "siccd"]) for y in range(y0, y1 + 1)]); x = x[x.shrcd.isin([10, 11]) & x.exchcd.isin([1, 2, 3])].drop_duplicates(["date", "permno"]); x["date"] = pd.to_datetime(x.date); x["dv"] = x.prc.abs() * x.vol; x["cap"] = x.prc.abs() * x.shrout * 1e3
    p = {k: x.pivot(index="date", columns="permno", values=v).astype("float32") for k, v in (("r", "ret"), ("px", "prc"), ("dv", "dv"), ("cap", "cap"), ("sic", "siccd"))}; p["px"] = p["px"].abs(); p["adv"] = p["dv"].rolling(20, min_periods=15).median().shift(); p["ok"] = (p["px"].shift() >= pmin) & (p["adv"] >= adv); return p
def clusters(D, ids, nmin=3, f="form4_2003_2012"):
    """N[t, i] = insiders reporting a transaction dated t; L[t, i] = first filing date index"""
    d = pd.read_parquet(V + f + ".parquet"); d = d[(d.rdate >= D[0]) & (d.rdate <= D[-1]) & (d.f0 >= d.rdate) & (d.f0 <= d.rdate + pd.Timedelta(days=10))]; L = pd.read_parquet(V + "link.parquet"); L["linkenddt"] = pd.to_datetime(L.linkenddt).fillna(pd.Timestamp("2050-01-01")); L["linkdt"] = pd.to_datetime(L.linkdt); m = d.merge(L[["cik", "permno", "linkdt", "linkenddt"]], on="cik"); m = m[(m.rdate >= m.linkdt) & (m.rdate <= m.linkenddt)]; m = m.groupby(["rdate", "permno"], as_index=False).n.max()
    i = D.searchsorted(m.rdate); j = ids.get_indexer(m.permno.astype(int)); k = (j >= 0) & (i < len(D)); N = np.zeros((len(D), len(ids)), "float32"); np.maximum.at(N, (i[k], j[k]), m.n.to_numpy()[k]); return N
def path(A, t, j, a=-10, b=20):
    T = len(A); o = []
    for h in range(a, b + 1): u = t + h; g = (u >= 0) & (u < T); o.append(np.where(g, A[np.clip(u, 0, T - 1), j], np.nan))
    return np.array(o).T
def show(lab, A, t, j, w=((-10, -6), (-5, -1), (0, 0), (1, 1), (2, 3), (4, 5), (6, 10), (11, 20))):
    X = path(A, t, j); o = []
    for a, b in w: s = pd.DataFrame({"t": t, "x": np.nansum(X[:, a + 10:b + 11], 1)}).groupby("t").x.agg(["mean", "size"]); W = np.sqrt(s["size"]); m = (s["mean"] * W).sum() / W.sum(); se = np.sqrt((W ** 2 * (s["mean"] - m) ** 2).sum()) / W.sum(); o.append(f"{m * 1e4:6.1f} ({m / se:4.1f})")
    print(f"{lab:38s} n={len(t):6d} " + " ".join(o), flush=True)
if __name__ == "__main__":
    P = panel(2003, 2012); D, ids = P["r"].index, P["r"].columns; ok = P["ok"].to_numpy(); r = P["r"].clip(-.25, .25); ind = P["sic"].ffill().iloc[-1].fillna(0) // 100; A = r.where(P["ok"]); A = (A.sub(A.mean(axis=1), axis=0)).to_numpy(); N = clusters(D, ids); yr = D.year.to_numpy()
    q = pd.read_parquet(V + "fundq_2003_2012.parquet"); q["datadate"] = pd.to_datetime(q.datadate); q = q.sort_values("datadate").drop_duplicates(["gvkey", "datadate"]); q["sbc"] = np.where(q.fqtr == 1, q.stkcoq, q.stkcoq)
    L = pd.read_parquet(V + "link.parquet"); q = q.merge(L[["gvkey", "permno"]].drop_duplicates(), on="gvkey"); q["av"] = q.datadate + pd.Timedelta(days=75); s = q.dropna(subset=["sbc"]).pivot_table(index="av", columns="permno", values="sbc", aggfunc="last").rolling(4, min_periods=2).mean() if False else q.dropna(subset=["sbc"]).sort_values("av").pivot_table(index="av", columns="permno", values="sbc", aggfunc="last"); s = s.reindex(s.index.union(D)).ffill(limit=300).reindex(index=D, columns=ids).to_numpy(float)
    days = s * 1e6 / P["adv"].to_numpy(); np.save("scratch/mp/sbcdays.npy", days.astype("float32"))                      # quarterly stock pay as days of volume
    print("mean excess return in bp (t) in windows: -10..-6, -5..-1, 0, +1, +2..3, +4..5, +6..10, +11..20")
    t, j = np.nonzero((N >= 3) & ok); show("actual cluster 3+", A, t, j); t, j = np.nonzero((N >= 6) & ok); show("actual cluster 6+", A, t, j)
    # predicted: the same calendar day last year had a cluster
    prev = np.array([D.searchsorted(x - pd.DateOffset(years=1)) for x in D]); valid = (D - pd.DateOffset(years=1)) >= D[0]
    for nm in (3, 6):
        C = np.zeros_like(ok); C[valid] = (N[prev[valid]] >= nm); first = C & ~np.vstack([np.zeros((1, C.shape[1]), bool), C[:-1]]) & ok
        t, j = np.nonzero(first); print("hit rate: cluster again within one day", round(float(np.mean([(N[max(a - 1, 0):a + 2, b] >= 3).any() for a, b in zip(t, j)])), 2)); show(f"predicted from last year, {nm}+", A, t, j)
        z = days[t, j]; f = np.isfinite(z); e = np.nanquantile(z[f], [.33, .67]); print("stock pay per quarter in days of volume, terciles", e.round(3))
        for lab, u in (("low stock pay", z <= e[0]), ("middle", (z > e[0]) & (z <= e[1])), ("high stock pay", z > e[1]), ("very high (top tenth)", z > np.nanquantile(z[f], .9))): show(f"  {lab}", A, t[u], j[u])
        for a, b in ((2004, 2006), (2007, 2009), (2010, 2012)): u = (z > e[1]) & (yr[t] >= a) & (yr[t] <= b); show(f"  high stock pay {a}-{b}", A, t[u], j[u])
