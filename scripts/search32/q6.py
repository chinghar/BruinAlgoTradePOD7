"""Forward choice of physical forces: each half teaches the other; trees with few leaves."""
from q1 import *
for c in pd.read_parquet(H / "hl_1997_2012.parquet"): Z[c] = pd.read_parquet(H / "hl_1997_2012.parquet", columns=[c])[c].to_numpy()
Z["y"], Z["sc"] = Z.y20, Z.sc20; Z["yc"] = Z.y.clip(-1, 2); Z["yd"] = Z.yc - gm("yc"); Z["r5"] = (Z.r5.fillna(Z.r21) - Z.iv).fillna(0); Z["r21_"] = (Z.r21 - Z.iv).fillna(0); Z["wake"] = (Z.h5 - Z.h63); Z["cond"] = Z.p_h21 - Z.h21; Z["ivp"] = Z.iv - gm("iv"); P = dict(objective="l2", learning_rate=.05, num_leaves=8, min_data_in_leaf=4000, feature_fraction=.6, bagging_fraction=.3, bagging_freq=1, lambda_l2=50, num_threads=7, verbose=-1, max_bin=63)
def both(F, n=250):
    o = []
    for a, b in ((E, L), (L, E)): m = lgb.train({**P, "seed": 0}, lgb.Dataset(Z.loc[a, F], Z.yd[a]), n); pr = m.predict(Z.loc[b, F]); q = Z[b]; o += [ic(pr, q)[0], sh(book(q, .6 * pr).net), sh(book(q, .6 * pr, 1, 1).net)]
    return o
base = ["b", "af10", "last", "nx", "ad"]; r0 = both(base); print("taught early, read late: IC, net, full | taught late, read early"); print("five forces", np.round(r0, 3), flush=True)
for c in ["size", "ad12", "p_h21", "cond", "wake", "iv", "h252", "gs", "r5", "r21_", "r1", "quake", "exp", "n", "hs", "aq10", "as10", "mx5", "af3", "af40", "p_af10", "p_mx5", "o", "v"]: print(f"+ {c:7s}", np.round(both(base + [c]), 3), flush=True)
