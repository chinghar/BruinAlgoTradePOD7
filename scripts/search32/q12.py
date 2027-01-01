"""What the trees know that the six-term law does not: trees on the law's residual (taught 98-05 read 06-12 and back), gain by feature pair; then physical refinements of the law."""
from q10 import *
import lightgbm as lgb
six = ["b", "aftershock", "quake due", "none due", "fall", "far"]; b = bud(2013, 15, HC); Z["b"] = b
def res(k): A = terms(b, six).to_numpy(); w = np.linalg.solve(A[k].T @ A[k], A[k].T @ Z.yd.to_numpy()[k]); return A @ w
ALL = ["b", "iv", "h5", "h21", "h63", "h252", "s21", "s63", "p_h21", "p_af10", "af3", "af10", "af40", "aq10", "as10", "last", "mx5", "ad", "ad12", "size", "quake", "nx", "n", "hs", "v", "o"]; P = dict(objective="l2", learning_rate=.05, num_leaves=8, min_data_in_leaf=4000, feature_fraction=.6, bagging_fraction=.3, bagging_freq=1, lambda_l2=50, num_threads=7, verbose=-1, max_bin=63, seed=0); im = {}
for nm, a, v in (("late", E, L), ("early", L, E)):
    w = res(a); r = (Z.yd - w).to_numpy(); m = lgb.train(P, lgb.Dataset(Z.loc[a, ALL], r[a]), 200); p = m.predict(Z.loc[v, ALL]); print("read on", nm, "IC law %.3f" % ic(w[v], Z[v])[0], "law + trees on residual %.3f" % ic(w[v] + p, Z[v])[0], "residual alone %.3f t %.1f" % ic(p, Z[v])); im[nm] = pd.Series(m.feature_importance("gain"), ALL)
    solo = {}
    for c in ALL: m1 = lgb.train({**P, "num_leaves": 4, "feature_fraction": 1.}, lgb.Dataset(Z.loc[a, [c]], r[a]), 40); solo[c] = ic(m1.predict(Z.loc[v, [c]]), Z[v].assign(y=r[v]))[0]
    im[nm + " alone IC"] = pd.Series(solo) * 1000
I = pd.DataFrame(im); I[["late", "early"]] = I[["late", "early"]] / I[["late", "early"]].sum() * 100; print(I.round(1).sort_values("late", ascending=False).T.to_string())
