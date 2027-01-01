import numpy as np, pandas as pd
w = pd.read_parquet("scratch/cr1.parquet"); w = w.dropna(subset=["h63", "h252", "s63", "s252"]); w["mb"] = pd.cut(w.ttm, [0, 3, 5, 7, 10, 31], labels=False); w["lev"] = w.groupby(["wk", "mb"]).mid.rank(pct=True); w["lb"] = (w.lev * 4).clip(0, 3.99).astype(int); w["ly"] = np.log(w.mid)
def nw(x, L):
    x = np.asarray(x.dropna()); u = x - x.mean(); v = (u ** 2).mean() + sum(2 * (1 - l / (L + 1)) * (u[l:] * u[:-l]).mean() for l in range(1, L + 1)); return x.mean(), x.mean() / np.sqrt(v / len(x))
for h in (4, 8):
    r = f"r{h}"; Z = w.dropna(subset=[r]).copy(); Z["x"] = Z[r] - Z.groupby(["wk", "mb", "lb"])[r].transform("mean")
    for nm, Q in (("all", Z), ("IG", Z[Z.grade == "I"]), ("HY", Z[Z.grade == "H"])):
        for a, c in (("2005", "2008-06-30"), ("2009-06-30", "2012-12-31")):
            K = Q[(Q.wk >= a) & (Q.wk <= c)]; o = []
            for lab, s in (("0-5d", K["last"] <= 5), ("6-21d", K["last"].between(6, 21)), ("22-63d", K["last"].between(22, 63)), ("calm", K["last"] >= 250)):
                e = K[s]; e = e.groupby(["wk", "permno"]).x.mean().groupby(level=0).mean(); m, t = nw(e, h); o.append(f"{lab} {m*100:+.0f}bp({t:+.1f})")
            e = K[K["last"] <= 21]; e = e.groupby(["wk", "permno"])[["x", "month"]].mean(); up = e[e.month > 0].x.groupby(level=0).mean(); dn = e[e.month <= 0].x.groupby(level=0).mean(); o.append("up %+.0f(%.1f) down %+.0f(%.1f)" % sum(((100 * i, j) for i, j in (nw(up, h), nw(dn, h))), ())); print(h, nm, a[:4], len(K), " ".join(o))
# does the spread price squares where heat comes?
for a, c in (("2005", "2008-06-30"), ("2009-06-30", "2012-12-31")):
    K = w[(w.wk >= a) & (w.wk <= c)].dropna(subset=["r4"]); xs = ["h252", "dh", "dq", "shock", "ly", "month", "year"]; K = K.assign(dh=K.h63 - K.h252, dq=(K.s63 - K.s252) - (K.h63 - K.h252)); A = K[xs + ["r4"]].astype(float); A = A - A.groupby([K.wk, K.mb]).transform("mean"); A = A.clip(A.quantile(.005), A.quantile(.995), axis=1); o = []
    for t, i in K.groupby("wk").groups.items(): o.append(np.linalg.lstsq(A.loc[i, xs].to_numpy(), A.loc[i, "r4"].to_numpy(), rcond=None)[0])
    o = pd.DataFrame(o, columns=xs); sd = A[xs].std(); print(a, {x: "%+.1fbp(%+.1f)" % (nw(o[x], 4)[0] * sd[x] * 100, nw(o[x], 4)[1]) for x in xs})
