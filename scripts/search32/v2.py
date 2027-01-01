"""Horse race on design years: the six terms of the law against the known predictors (gap by squares at three spans, change in variance, last cycle's straddle return, implied level, size, past returns, largest move, spread). Standard errors by expiry cycle."""
from q10 import *
ten = ["b", "aftershock", "quake due", "none due", "fall", "far"]; b = bud(2013, 15, HC); X = terms(b, ten)
# known predictors
pr = Z.groupby(["permno", "fri"]).yc.mean().reset_index(); fr = np.sort(Z.fri.unique()); pr["i"] = np.searchsorted(fr, pr.fri); q = pr[["permno", "i", "yc"]].rename(columns={"yc": "lag1"}); q["i"] += 1; Z["i"] = np.searchsorted(fr, Z.fri); Z["lag1"] = Z[["permno", "i"]].merge(q, on=["permno", "i"], how="left").lag1.to_numpy()
m6 = [pr[["permno", "i", "yc"]].assign(i=pr.i + k).set_index(["permno", "i"]).yc for k in range(2, 13)]; mm = pd.concat(m6, axis=1).mean(axis=1).rename("mom").reset_index(); Z["mom"] = Z[["permno", "i"]].merge(mm, on=["permno", "i"], how="left").mom.to_numpy()
K = pd.DataFrame({"HV252-IV": Z.s252 - Z.iv, "HV63-IV": Z.s63 - Z.iv, "HV21-IV": Z.s21 - Z.iv, "change in variance": Z.s21 - Z.s252, "last straddle": Z.lag1.clip(-1, 2), "straddle 2-12": Z.mom.clip(-1, 1), "IV level": Z.iv, "size": Z["size"], "month return": Z.ad, "year return": Z.ad12, "largest move": Z.mx5.clip(0, 12), "spread": Z.hs}); K = K - K.groupby(Z.t).transform("mean"); K = K.fillna(0)
def pooled(X_, k): A = X_.to_numpy(float)[k]; y = Z.yd.to_numpy()[k]; w = np.linalg.solve(A.T @ A, A.T @ y); S_ = pd.DataFrame(A * (y - A @ w)[:, None]).groupby(Z.fri.to_numpy()[k]).sum().to_numpy(); V = np.linalg.inv(A.T @ A); return w, w / np.sqrt(np.diag(V @ (S_.T @ S_) @ V)), 1 - ((y - A @ w) ** 2).sum() / (y ** 2).sum()
def show(lab, X_):
    a, b_ = pooled(X_, E), pooled(X_, L); print(lab, "R2 %.4f %.4f" % (a[2], b_[2])); print(pd.DataFrame({"98-05": a[0], "t": a[1], "06-12": b_[0], "t ": b_[1]}, index=X_.columns).round(3).T.to_string())
show("law", X); show("known", K); show("both", pd.concat([X, K.drop(columns=["HV21-IV"])], axis=1))
