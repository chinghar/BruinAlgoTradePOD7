"""Heat (usual daily move, relaxing to the stock's own long-run heat and to its peers') plus quakes (earnings moves due in the window). Constants from stock moves of 1998-2005 only; then read on straddles."""
from o2 import *
import pickle, statsmodels.api as sm
Z = pd.read_parquet(H / "strad_feat2.parquet"); S = pickle.load(open(H / "strad.pkl", "rb")); E, L = Z.yr <= 2005, Z.yr > 2005; liv = Z.liv
for n in (5, 21, 63, 126, 252): Z[f"h{n}"] = (Z[f"m{n}"] + liv)                    # log heat
Z["h21"] = Z.h21.fillna(Z.h63); Z["h5"] = Z.h5.fillna(Z.h21); Z["h252"] = Z.h252.fillna(Z.h63)
out = []
for t, s in S.items(): q = Z[Z.t == t]; P = s["P"]; has = P.sum(1) > 0; out.append(pd.DataFrame({f"ph{n}": np.where(has, P @ np.nan_to_num(q[f"h{n}"].to_numpy(), nan=q[f"h{n}"].mean()), np.nan) for n in (21, 63)}, index=q.index))
Z = Z.join(pd.concat(out)); Z["ph21"] = Z.ph21.fillna(Z.h21); Z["ph63"] = Z.ph63.fillna(Z.h63); Z["mh"] = Z.groupby("t").h21.transform("median"); Z["nq"] = Z.n_ - 1.5 * Z.exp; T_ = Z.n_ / 252
# next heat of the stock: realised volatility of windows without an expected earnings date, explained by heat only
def heat(tr, cols): X = sm.add_constant(tr[cols]); return sm.OLS(tr.rv + tr.liv, X, missing="drop").fit()
base = Z[E & (Z.exp == 0) & np.isfinite(Z.rv)]; sets = {"63 days": ["h63"], "21, 63, 252": ["h21", "h63", "h252"], "+ peers": ["h21", "h63", "h252", "ph21", "ph63"], "+ 5 days": ["h5", "h21", "h63", "h252", "ph21", "ph63"], "squares 21,63,252 + peers": ["s21", "s63", "s252", "ps21", "ph63"]}
for n in (21, 63, 252): Z[f"s{n}"] = Z[f"v{n}"] + liv
Z["ps21"] = Z.p_v21.fillna(0) * 0 + Z.ph21; base = Z[E & (Z.exp == 0) & np.isfinite(Z.rv)]; te = Z[L]
for lab, c in sets.items():
    f = heat(base.dropna(subset=c), c); h_ = f.predict(sm.add_constant(Z[c], has_constant="add")); Z["H_"] = h_; qz = np.exp(np.log(Z.quake) + Z.h252); dv = 252 ** .5
    for lab2, g in (("heat only", h_ - liv), ("heat + quakes", .5 * np.log((Z.nq * np.exp(2 * h_) / 252 + Z.exp * (Z.quake * np.exp(Z.h252) / dv) ** 2) / T_) - liv)):
        a, b = ic(g[E], Z[E]), ic(g[L], Z[L]); d = np.log(1 + g * 0); o = [book(Z[L], 1.0 * g[L], fr, hb) for fr, hb in ((0, 0), (.5, 1), (1, 1))]; print(f"{lab:26s} {lab2:14s} IC 98-05 {a[0]:.3f} (t {a[1]:.1f}) 06-12 {b[0]:.3f} (t {b[1]:.1f}) | gross {sh(o[0].gross):.2f} net {sh(o[1].net):.2f} full spread {sh(o[2].net):.2f} n {o[1].n.mean():.0f}", flush=True)
    print("      constants", f.params.round(3).to_dict(), "R2", round(f.rsquared, 3))
Z.to_parquet(H / "strad_feat3.parquet")
