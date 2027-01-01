"""Features of monthly stock straddles known at the signal close, 1998-2012: heat (diffusive variance without earnings days), quakes (usual size of earnings moves, expected date inside the window), recent shocks, peers' states."""
import sys, pickle, pathlib; sys.path.insert(0, "src"); import numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from netspec.edge import volosc as v, data
H = pathlib.Path(__file__).parent; S = pickle.load(open(H / "strad.pkl", "rb")); names = np.array(sorted(set().union(*[s["x"].index for s in S.values()])))
d = data.crsp_daily(1997, 2012, ["permno", "date", "prc", "ret", "shrout", "shrcd"]).drop_duplicates(["permno", "date"]); mk = d[d.shrcd.isin([10, 11])].groupby("date").ret.median(); d = d[d.permno.isin(names)]; piv = lambda c: d.pivot(index="date", columns="permno", values=c).reindex(columns=names); R = piv("ret"); D = R.index; cap = (piv("prc").abs() * piv("shrout")).to_numpy(); r = R.to_numpy(); rc = np.clip(r, -.5, .5); e = rc - mk.reindex(D).to_numpy()[:, None]
a = pd.read_parquet("data/v2/raw/ibes/actu_1997_2024.parquet", columns=["ticker", "anndats", "anntims", "pends"]); a = a[a.anndats < "2013-01-01"]; lk = pd.read_parquet("data/v2/raw/ibes/ibcrsphist.parquet"); print(lk.columns.tolist(), a.head(2).to_string()); lk.columns = [c.lower() for c in lk.columns]
m = a.merge(lk[lk.score <= 2] if "score" in lk else lk, on="ticker"); m = m[(m.anndats >= m.sdate) & (m.anndats <= m.edate) & m.permno.isin(names)].drop_duplicates(["permno", "anndats"]); late = pd.to_timedelta(m.anntims.astype(str), errors="coerce") >= pd.Timedelta("16:00:00"); i0 = D.searchsorted(m.anndats); i0 = np.where(late.to_numpy() & (i0 < len(D)) & (D[np.minimum(i0, len(D) - 1)] == m.anndats.to_numpy()), i0 + 1, i0); m["i"] = i0; m = m[m.i < len(D)]; m["j"] = np.searchsorted(names, m.permno)
Q = np.zeros(r.shape, bool); Q[m.i, m.j] = True; Q2 = Q | np.vstack([np.zeros((1, Q.shape[1]), bool), Q[:-1]]) ; print("announcements", len(m), "after close", late.mean().round(2))
ro = lambda x, n, k: pd.DataFrame(x).rolling(n, min_periods=k).mean().to_numpy(); q = np.where(Q2, np.nan, rc ** 2); V = {n: np.sqrt(ro(np.where(np.isfinite(r), rc ** 2, np.nan), n, k) * 252) for n, k in ((5, 4), (21, 15), (63, 40), (252, 180))}; Vd = {n: np.sqrt(ro(q, n, k) * 252) for n, k in ((21, 10), (63, 30), (252, 150))}
z = np.abs(e) / (Vd[252] / 252 ** .5); mx = {n: pd.DataFrame(z).rolling(n, min_periods=3).max().to_numpy() for n in (5, 21, 63)}; kurt = pd.DataFrame(rc).rolling(252, min_periods=180).kurt().to_numpy(); mom = {n: pd.DataFrame(np.nan_to_num(rc)).rolling(n).sum().to_numpy() for n in (21, 252)}
big = np.where(np.nan_to_num(z) >= 4, 1., 0.); last = np.full(r.shape, 250.); c_ = np.full(r.shape[1], 250.)
for t in range(len(D)): c_ = np.where(big[t] > 0, 0, np.minimum(c_ + 1, 250)); last[t] = c_
# size of past earnings moves: root mean square of the two-day move around the last 8 announcements, in daily diffusive sd
qs = np.full(r.shape, np.nan); hist = [[] for _ in names]; nxt = np.full(r.shape, np.nan); ann = [np.array(sorted(g)) for g in [m.i[m.j == k].to_numpy() for k in range(len(names))]]
two = np.nan_to_num(e) + np.vstack([np.nan_to_num(e[1:]), np.zeros((1, e.shape[1]))])
for k, g in enumerate(ann):
    if len(g) == 0: continue
    u = np.abs(two[g, k]) / (Vd[252][np.maximum(g - 1, 0), k] / 252 ** .5)
    for t0, t1 in zip(range(len(g)), list(g[1:]) + [len(D)]): w = u[max(0, t0 - 7):t0 + 1]; w = w[np.isfinite(w)]; qs[min(g[t0] + 2, len(D)):t1 + 2, k] = np.sqrt((np.minimum(w, 12) ** 2).mean()) if len(w) >= 3 else np.nan
sig = {t: D.get_loc(t) for t in S}; rows = []; ivs = {}
for t, s in S.items():
    i = sig[t]; en, ex = D.get_loc(s["entry"]), D.get_loc(s["exit"]); nodes = s["x"].index.to_numpy(); j = np.searchsorted(names, nodes); P = s["P"]; has = P.sum(1) > 0; liv = np.log(v_) if (v_ := None) else s["x"].to_numpy() + np.log(pd.DataFrame(rc).iloc[max(0, i - 251):i + 1, j].std().to_numpy() * 252 ** .5); ivs[t] = pd.Series(liv, nodes)
    exp_ = np.zeros(len(j)); dist = np.full(len(j), 99.)
    for a_, k in enumerate(j):                                      # expected date: last year's date of the same quarter plus 364 days
        g = ann[k]; g = g[g <= i]
        if len(g) == 0: continue
        f = D[g] + pd.Timedelta(days=364); f = f[f > D[i]]; 
        if len(f): dd = (f[0] - D[en]).days; dist[a_] = dd; exp_[a_] = (dd >= -2) & (f[0] <= D[ex] - pd.Timedelta(days=1))
    act = np.array([((ann[k] > en) & (ann[k] <= ex)).any() for k in j]); n_ = ex - en; T = max((D[ex] - D[en]).days, 1) / 365; sd_ = Vd[252][i, j] / 252 ** .5; sd63 = Vd[63][i, j] / 252 ** .5; qz = np.where(np.isfinite(qs[i, j]), qs[i, j], np.nanmedian(qs[i, j])); iv2 = np.exp(2 * liv) * T
    bud = lambda s_: .5 * np.log(np.maximum((n_ - 1.5 * exp_) * s_ ** 2 + exp_ * (qz * sd_) ** 2, 1e-9) / iv2)
    prev = ivs.get(list(S)[max(0, list(S).index(t) - 1)]); div = (pd.Series(liv, nodes) - prev.reindex(nodes)).fillna(0).to_numpy() if prev is not None else np.zeros(len(j)); med = np.nanmedian(liv)
    F = dict(liv=liv, rest=s["F"]["rest"].to_numpy(), peer=s["F"]["peer"].to_numpy(), inertia=s["F"]["inertia"].to_numpy(), v5=np.log(V[5][i, j]) - liv, v21=np.log(V[21][i, j]) - liv, v63=np.log(V[63][i, j]) - liv, v252=np.log(V[252][i, j]) - liv, d21=np.log(Vd[21][i, j]) - liv, d63=np.log(Vd[63][i, j]) - liv, d252=np.log(Vd[252][i, j]) - liv, bud252=bud(sd_), bud63=bud(sd63), exp=exp_, dist=np.minimum(dist, 99), quake=qz, mx5=mx[5][i, j], mx21=mx[21][i, j], mx63=mx[63][i, j], last=last[i, j], kurt=kurt[i, j], mom21=mom[21][i, j], mom252=mom[252][i, j], size=np.log(cap[i, j]), hs=s["hs"].to_numpy(), med=np.full(len(j), med), mrv=np.full(len(j), np.nanmedian(np.log(V[21][i, j]))), div=div)
    for k in ("v5", "v21", "d252", "bud252", "mx21", "exp", "div", "liv"): y_ = np.nan_to_num(F[k]); F["p_" + k] = np.where(has, P @ y_, np.nan)
    f = pd.DataFrame(F); f["t"], f["entry"], f["permno"], f["act"] = t, s["entry"], nodes, act; f["y"], f["sc"], f["margin"] = s["y"].to_numpy(), s["sc"].to_numpy(), np.asarray(s["margin"]); rows.append(f)
Z = pd.concat(rows, ignore_index=True); Z.to_parquet(H / "strad_feat.parquet"); print(Z.shape, "expected flag right", (Z.exp == Z.act).mean().round(3), "share with earnings", Z.act.mean().round(2)); print(Z[["bud252", "bud63", "v252", "quake"]].describe().round(2).to_string())
