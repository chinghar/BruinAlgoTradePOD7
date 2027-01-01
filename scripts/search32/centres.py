"""Which centre does the price go to? Buyers' centre against sellers' centre (share-weighted), from the daily files 2005-2012; clock centre, crowd centre, centre of mass and last price from the size-by-time spectrum days and the 2012 ten-minute bins (all to 15:40)."""
from dpan import *
import pathlib
def clip(x, W): y = np.where(W & np.isfinite(x), x / sd, 0); return np.clip(y, *np.percentile(y[W], [.5, 99.5])) * W
def multi(xs, a, b, v0, L=None):
    Yy = np.zeros((T, N)); Yy[:T - b] = cs[b:] - cs[a - 1:T - b + a - 1]; v = v0.copy(); v[T - b:] = False; m = np.maximum(v.sum(1, keepdims=True), 1); Q = [np.where(v, x - np.where(v, x, 0).sum(1, keepdims=True) / m, 0) for x in xs]; M = np.array([[(p * q).sum() for q in Q] for p in Q]); w = np.linalg.solve(M, np.array([(p * Yy).sum() for p in Q])); e = np.where(v, Yy - sum(c * q for c, q in zip(w, Q)), 0); Sg = np.stack([(q * e).sum(1) for q in Q], 1); Sg = Sg[v.any(1)]; L = b + 4 if L is None else L; O_ = Sg.T @ Sg + sum((1 - h / (L + 1)) * (Sg[h:].T @ Sg[:-h] + Sg[:-h].T @ Sg[h:]) for h in range(1, L + 1)); Mi = np.linalg.inv(M); return w, np.sqrt(np.diag(Mi @ O_ @ Mi))
def out(lab, names, xs, v, L=None):
    print(lab, "std", {k: round(float(x[v].std()), 4) for k, x in zip(names, xs)})
    for h in (1, 5, 10): w, s = multi(xs, 1, h, v, L); print(f"   to day {h:2d}: " + "   ".join(f"{k} {a:6.3f}±{b:.3f}" for k, a, b in zip(names, w, s)), flush=True)
if __name__ == "__main__":
    V = arms(); I = daily(["buy_dv_lr", "sell_dv_lr"]); X2 = {c: np.full((T, N), np.nan) for c in ("buyvol_lr", "sellvol_lr")}
    for y in range(2004, 2013):
        a = pd.read_parquet(f"data/v2/raw/micro/x{y}.parquet", columns=["date", "permno", *X2]); i, j = D.get_indexer(a.date), ids.get_indexer(a.permno); k = (i >= 0) & (j >= 0)
        for c in X2: X2[c][i[k], j[k]] = a[c].astype(float).to_numpy()[k]
    bs = np.log((I["buy_dv_lr"] / X2["buyvol_lr"]) / (I["sell_dv_lr"] / X2["sellvol_lr"])); U = ok & (yr >= 2005)[:, None] & np.isfinite(V["D3"]) & np.isfinite(bs); out("buyers and sellers, 2005-2012", ["arm", "buyers' over sellers' centre"], [clip(V["D3"], U), clip(bs, U)], U); out("alone", ["buyers' over sellers' centre"], [clip(bs, U)], U)
    from spfeat import RAW as SP
    def block(f): d = rd(f); d = d[d.b < 5]; g_ = d.groupby(["permno", "b"]).apply(lambda q: pd.Series({"n": q.n.sum(), "P": (q.n * q.p).sum(), "v": q.v.sum(), "W": (q.v * q.vw).sum()})).reset_index() if False else None; d["P"] = d.n * d.p; d["W"] = d.v * d.vw; g_ = d.groupby(["permno", "b"])[["n", "P", "v", "W"]].sum().reset_index(); g_["m"] = g_.P / g_.n; L_ = {0: 90, 1: 120, 2: 120, 3: 30, 4: 10}; g_["L"] = g_.b.map(L_); g_["mL"] = g_.m * g_.L; o = g_.groupby("permno").agg(n=("n", "sum"), P=("P", "sum"), v=("v", "sum"), W=("W", "sum"), mL=("mL", "sum"), L=("L", "sum"), last=("m", "last")).reset_index(); o["clock"] = o.mL / o.L; o["crowd"] = o.P / o.n; o["mass"] = o.W / o.v; o["date"] = d.date.iloc[0]; return o
    with ThreadPoolExecutor(4) as ex_: o = pd.concat(ex_.map(block, [f for f in sorted(SP.glob("*.parquet")) if f.stat().st_size > 1000]), ignore_index=True)
    i, j = D.get_indexer(o.date), ids.get_indexer(o.permno.astype(int)); k = (i >= 0) & (j >= 0); C = {}
    for c in ("clock", "crowd", "mass", "last"): a = np.full((T, N), np.nan); a[i[k], j[k]] = o[c].to_numpy()[k]; C[c] = a
    W = ok & np.isfinite(C["clock"]) & (C["last"] > 0); W[:np.flatnonzero(yr >= 2005)[0]] = False; out(f"four centres, {len(np.unique(i[k]))} days", ["clock over crowd", "crowd over mass", "mass over last"], [clip(np.log(C["clock"] / C["crowd"]), W), clip(np.log(C["crowd"] / C["mass"]), W), clip(np.log(C["mass"] / C["last"]), W)], W, 2)
