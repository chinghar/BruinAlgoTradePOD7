"""Response table: how the volatility that comes and the volatility that is priced respond to usual motion, shocks, scheduled quakes, displacement; and the straddle return on the same forces with no option data at all."""
from q1 import *
F = pd.DataFrame({"heat 5d": Z.h5, "heat 21d": Z.h21, "heat 63d": Z.h63, "heat 252d": Z.h252, "peers' heat 21d": Z.p_h21, "peers' heat 63d": Z.p_h63, "shock memory": Z.af10.clip(0, 1.5), "quake due": Z.exp, "none due": (Z.nx > 60) * 1., "fall": -Z.ad.clip(-.4, 0), "far": Z.ad12.abs().clip(0, 1)}).astype("float64"); F = F - F.groupby(Z.t).transform("mean")
def reg(y, X_, k): y = y[k].to_numpy(float); A = X_.to_numpy()[k]; V = np.linalg.inv(A.T @ A); w = V @ (A.T @ y); S_ = pd.DataFrame(A * (y - A @ w)[:, None]).groupby(Z.fri.to_numpy()[k]).sum().to_numpy(); return w, w / np.sqrt(np.diag(V @ (S_.T @ S_) @ V)), 1 - ((y - A @ w) ** 2).sum() / (y ** 2).sum()
dm = lambda c: Z[c] - gm(c)
for lab, k in (("98-05", E), ("06-12", L)):
    o = {}
    for nm, y in (("comes", dm("rv")), ("priced", dm("iv")), ("comes-priced", dm("rv") - dm("iv")), ("straddle", Z.yd)): w, t, r = reg(y, F, k); o[nm] = w.round(3); o[nm + " t"] = t.round(1); print(lab, nm, "R2 %.3f" % r)
    print(pd.DataFrame(o, index=F.columns).T.to_string())
G = pd.DataFrame({"heat change (21d-252d)": Z.h21 - Z.h252, "squares change (21d-252d)": Z.s21 - Z.s252}).astype("float64"); G = G - G.groupby(Z.t).transform("mean")
for lab, k in (("98-05", E), ("06-12", L)):
    for cols in (["squares change (21d-252d)"], ["heat change (21d-252d)"], list(G.columns)): w, t, r = reg(Z.yd, G[cols], k); print(lab, {c: f"{a:.3f} ({b:.1f})" for c, a, b in zip(cols, w, t)})
