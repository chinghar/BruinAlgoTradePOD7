"""Does the range gauge read heat better? Forecast of window volatility and skill on straddles."""
from q1 import *
O = pd.read_parquet(H / "hl_1997_2012.parquet"); 
for c in O: Z[c] = O[c].to_numpy()
for a, b in (("r252", "h252"), ("r63", "r252"), ("r21", "r63"), ("r5", "r21"), ("r1", "r5"), ("g252", "h252"), ("g63", "g252"), ("g21", "g63")): Z[a] = Z[a].fillna(Z[b])
def heatfit(HC, k=None, lhs="rv"): k = E & (Z.exp == 0).to_numpy() if k is None else k; f = sm.OLS(Z.loc[k, lhs], sm.add_constant(Z.loc[k, HC])).fit(); return f, f.predict(sm.add_constant(Z[HC], has_constant="add")).astype("float32")
def budget(h, hq="h252", iv="iv"): return (.5 * np.log((Z.nq * np.exp(2 * h) + Z.exp * (Z.quake * np.exp(Z[hq])) ** 2) / Z.n) - Z[iv]).astype("float32")
if __name__ == "__main__":
    for lab, c in {"moves": HC, "ranges": ["r21", "r63", "r252"], "ranges 5 speeds": ["r5", "r21", "r63", "r252"], "ranges + gaps": ["r5", "r21", "r63", "r252", "g21", "g63", "g252"], "ranges + gaps + moves": ["r5", "r21", "r63", "r252", "g21", "g63", "g252", "h21", "h63", "h252"], "all + peers": ["r5", "r21", "r63", "r252", "g21", "g63", "g252", "h21", "h63", "h252", "p_h21", "p_h63"]}.items():
        for lhs in ("rv", "ma"): f, h_ = heatfit(c, None, lhs); b = budget(h_); k2 = L & (Z.exp == 0).to_numpy(); print(f"{lab:24s} on {lhs}: R2 98-05 {f.rsquared:.3f} later {1 - np.var((Z[lhs] - h_)[k2]) / np.var(Z[lhs][k2]):.3f} | IC 98-05 %.3f t %.1f | 06-12 %.3f t %.1f" % (*ic(b[E], Z[E]), *ic(b[L], Z[L])), f.params.round(2).to_dict() if lhs == "rv" else "", flush=True)
