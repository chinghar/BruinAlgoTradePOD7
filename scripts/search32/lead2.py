"""Is push minus catch more than time of day, volume and trade size? Half-hour blocks of every stored day; the return of each block is weighted in different ways."""
from w3 import *
def blocks():
    f_ = pathlib.Path(__file__).parent / "blocks.parquet"
    if f_.exists(): return pd.read_parquet(f_)
    P_ = []
    for fo in ("bins", "spec"):
        for f in sorted(pathlib.Path(f"data/v2/raw/{fo}").glob("*.parquet")):
            d = rd(f); c_p, c_w = ("p", "pv") if fo == "bins" else ("p", "vw"); d["k"] = d.b // 3 if fo == "bins" else d.b
            g = d.assign(a=d.n * d[c_p], w=d.v * d[c_w]).groupby(["permno", "k"])[["n", "v", "a", "w"]].sum().reset_index(); g["date"] = pd.Timestamp(f.stem); g["src"] = fo; P_.append(g)
    d = pd.concat(P_).drop_duplicates(["date", "permno", "k"]); d.to_parquet(f_); return d
d = blocks(); d["i"], d["j"] = D.get_indexer(d.date), ids.get_indexer(d.permno.astype(int)); d = d[(d.i >= 0) & (d.j >= 0) & d.k.between(0, 12) & (d.n > 0) & (d.v > 0)]; src = d.groupby("i").src.first(); days = np.unique(d.i); pos = pd.Series(range(len(days)), days); B = 13
def cube(c): a = np.zeros((len(days), N, B)); a[pos[d.i].to_numpy(), d.j.to_numpy(), d.k.astype(int).to_numpy()] = d[c].to_numpy(float); return a
n_, v_, a_, w_ = (cube(c) for c in ("n", "v", "a", "w")); full_ = (n_ > 0).sum(2) >= 12; lp = np.where(n_ > 0, np.log(np.where(n_ > 0, a_ / np.maximum(n_, 1), 1)), np.nan)
for b in range(1, B): lp[:, :, b] = np.where(np.isfinite(lp[:, :, b]), lp[:, :, b], lp[:, :, b - 1])
r_ = np.nan_to_num(np.diff(lp, axis=2)); Fn, Fv = np.cumsum(n_, 2) / np.maximum(n_.sum(2, keepdims=True), 1), np.cumsum(v_, 2) / np.maximum(v_.sum(2, keepdims=True), 1); g_ = (Fv - Fn)[:, :, :-1]
def up(x): a = np.full((T, N), np.nan); a[days] = np.where(full_, x, np.nan); return a
U = ok & np.isfinite(up(r_.sum(2))) & np.isfinite(sd)
def run(X, hs=(1, 5, 10), U_=None, lab=""):
    U_ = U if U_ is None else U_; C = {k: clip(up(x), U_) for k, x in X.items()}
    for h in hs: w, s = multi(list(C.values()), 1, h, U_, max(1, h // 4 + 1)); print(f"{lab} d{h:2d} " + "  ".join(f"{k} {a:.2f}±{b:.2f} (t {a / b:.1f}, {a * C[k][U_].std() * 100:.2f})" for k, a, b in zip(C, w, s)), flush=True)
if __name__ == "__main__":
    print("days", len(days), "stock-days", int(U.sum())); ga = np.abs(g_); m_ = full_[:, :, None]; prof = np.stack([np.where(m_, ga, 0).sum(1) / np.maximum(full_.sum(1), 1)[:, None]], 1); day = r_.sum(2); ins = np.nansum(np.where(v_ > 0, v_ * np.log(np.where((n_ > 0) & (v_ > 0), (a_ / np.maximum(n_, 1)) / (w_ / np.maximum(v_, 1)), 1)), 0), 2) / np.maximum(v_.sum(2), 1)
    dv = (r_ * np.maximum(g_, 0)).sum(2); ct = (r_ * np.minimum(g_, 0)).sum(2); pc = dv - ct; tod = {"open": r_[:, :, 0], "morn": r_[:, :, 1:4].sum(2), "mid": r_[:, :, 4:8].sum(2), "aft": r_[:, :, 8:11].sum(2), "end": r_[:, :, 11:].sum(2)}
    run({"push": dv, "catch": ct, "day": day}); run({"r|g|": pc, "day": day, "ins": ins}); run({"r|g|": pc, "profile": (r_ * prof).sum(2), "day": day, "ins": ins}); run({"r|g|": pc, **tod, "ins": ins}, hs=(1, 5))
    cl = np.where(full_, ga.mean(2), np.nan); cz = np.nan_to_num((cl - np.nanmean(cl, 1, keepdims=True))); ts = np.where(full_, np.log(np.maximum(v_.sum(2), 1) / np.maximum(n_.sum(2), 1)), np.nan); tz = np.nan_to_num(ts - np.nanmean(ts, 1, keepdims=True)); rv = np.log(np.maximum((w_.sum(2)) / np.maximum(adv[days], 1), .01)); rv = np.where(full_, rv, np.nan); rz = np.nan_to_num(rv - np.nanmean(rv, 1, keepdims=True)); run({"day x clump": day * cz, "day": day}); run({"day x clump": day * cz, "day x size": day * tz, "day x volume": day * rz, "day": day}); run({"r|g|": pc, "day x clump": day * cz, "day x size": day * tz, "day x volume": day * rz, "day": day, "ins": ins})
    for s_ in ("spec", "bins"): u = U.copy(); u[[i for i in days if src[i] != s_]] = False; run({"r|g|": pc, "profile": (r_ * prof).sum(2), "day": day, "ins": ins}, U_=u, lab=s_)
