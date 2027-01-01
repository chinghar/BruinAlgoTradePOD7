"""Explicit equation (a few saturating terms, constants refitted each January by least squares on the past 8 years) against trees; no peers; known variables only; liquid straddles only."""
from q8 import *
import lightgbm as lgb
P = dict(objective="l2", learning_rate=.05, num_leaves=8, min_data_in_leaf=4000, feature_fraction=.6, bagging_fraction=.3, bagging_freq=1, lambda_l2=50, num_threads=7, verbose=-1, max_bin=63); Z["yc"] = Z.y.clip(-1, 2); Z["yd"] = Z.yc - gm("yc")
def bud(y, span, hc): k = (ty < y) & (ty >= y - span) & (Z.exp == 0).to_numpy(); h_ = sm.OLS(Z.rv[k], sm.add_constant(Z.loc[k, hc])).fit().predict(sm.add_constant(Z[hc], has_constant="add")); return (.5 * np.log((Z.nq * np.exp(2 * h_) + Z.exp * (Z.quake * np.exp(Z.h252)) ** 2) / Z.n) - Z.iv).astype("float32")
def basis(b):
    lf = Z.n * 7 / 5; X = {"b-": b.clip(-.8, 0), "b+": b.clip(0, .25), "aftershock": Z.af10.clip(0, 1.5), "quiet": (Z["last"] >= 249) * 1., "quake due": Z.exp, "quake due soon": Z.exp * (Z.nx <= 14), "just after expiry": ((Z.nx > lf) & (Z.nx <= lf + 12)) * 1., "no quake for long": (Z.nx > 60) * 1., "fall": -Z.ad.clip(-.4, 0), "rise": Z.ad.clip(0, .12), "year": Z.ad12.clip(-1, 1), "year, size of": Z.ad12.abs().clip(0, 1), "mass": Z["size"]}; X = pd.DataFrame(X).astype("float64"); return X - X.groupby(Z.t).transform("mean")
def walk(kind, F=None, span=8, hc=HC, first=2003):
    out, W = np.full(len(Z), np.nan), {}
    for y in range(first, 2013):
        k, v = (ty < y) & (ty >= y - span), ty == y; Z["b"] = bud(y, span, hc)
        if kind == "law": X = basis(Z.b).to_numpy(); A = X[k]; w = np.linalg.solve(A.T @ A, A.T @ Z.yd.to_numpy()[k]); out[v] = X[v] @ w; W[y] = w
        else: out[v] = np.mean([lgb.train({**P, "seed": s, **(kind if isinstance(kind, dict) else {})}, lgb.Dataset(Z.loc[k, F], Z.yd[k]), 250).predict(Z.loc[v, F]) for s in range(2)], 0)
    return out, W
seven = ["b", "af10", "last", "nx", "ad", "ad12", "size"]
if __name__ == "__main__":
    law, W = walk("law"); rows2("explicit law", law); W = pd.DataFrame(W, index=list(basis(Z.b).columns)); print(W.round(3).to_string()); rows2("explicit law x .8", law, .8)
    Z["v21"], Z["v63"], Z["v252"] = Z.s21 - Z.iv, Z.s63 - Z.iv, Z.s252 - Z.iv
    np_, _ = walk("t", seven, hc=["h21", "h63", "h252"]); rows2("seven, no peers", np_); g1, _ = walk("t", ["v252"]); rows2("known: gap by squares", g1); g2, _ = walk("t", ["v21", "v63", "v252", "iv", "size", "ad", "ad12"]); rows2("known: squares x3, size..", g2)
    K = np.load(H / "q7.npz"); s8 = K["seven_8"]; np.savez(H / "q9.npz", law=law, nopeer=np_, g1=g1, g2=g2)
    for lab, kk in (("half-spread <= 5%", Z.hs <= .05), ("half-spread <= 3%", Z.hs <= .03), ("volume in both legs", Z.v > 0), ("open interest >= 100", Z.o >= 100), ("500 largest", Z.groupby("t")["size"].rank(ascending=False) <= 500)): q = np.where(kk, s8, np.nan); rows2(lab, q); rows2("   law", np.where(kk, law, np.nan))
