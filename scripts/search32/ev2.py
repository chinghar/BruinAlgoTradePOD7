"""Where the aftershock profit comes from: implied, realised and usual-motion volatility of the same window by days since the last shock, all against the day's average stock with the same long-run heat."""
from q1 import *
c = [0, 1, 2, 3, 5, 10, 21, 42, 126, 249, 251]; Z["g"] = pd.cut(Z["last"], [-1] + c[1:], labels=["0-1", "2", "3", "4-5", "6-10", "11-21", "22-42", "43-126", "127-249", "none"])
Z["hq"] = Z.groupby("t").h252.transform(lambda x: pd.qcut(x.rank(method="first"), 20, labels=False)); S_ = lambda col: Z[col] - Z.groupby(["t", "hq"])[col].transform("mean")
for a, b in {"iv_": "iv", "rv_": "rv", "ma_": "ma", "h_": "hh", "s21_": "s21", "h21_": "h21", "h5_": "h5"}.items(): Z[a] = S_(b)
Z["y_"] = S_("yc"); Z["gap"] = Z.rv_ - Z.iv_
for lab, k in (("98-05", E), ("06-12", L)):
    print(lab, "log volatility against stocks of the same long-run heat, by days since the last 4-sd day"); print((Z[k].groupby("g", observed=True)[["iv_", "rv_", "ma_", "h_", "h21_", "h5_", "s21_", "gap", "y_"]].mean() * 100).round(1).rename(columns={"iv_": "implied", "rv_": "realised", "ma_": "usual motion", "h_": "heat forecast", "h21_": "heat 21d", "h5_": "heat 5d", "s21_": "squares 21d", "gap": "realised-implied", "y_": "straddle return"}).T.to_string())
X1 = pd.DataFrame({c: Z[c] for c in HC + ["af10", "exp"]}); X1["last<=10"] = (Z["last"] <= 10) * 1.
for lab, k in (("98-05", E), ("06-12", L)):
    for lhs in ("rv", "ma", "iv"): f = sm.OLS(Z.loc[k, lhs] - Z[k].groupby("t")[lhs].transform("mean"), (X1[k] - X1[k].groupby(Z.t[k]).transform("mean"))[HC + ["af10", "exp"]]).fit(cov_type="cluster", cov_kwds={"groups": Z.fri[k].astype("int64").to_numpy()}); print(lab, lhs, "R2 %.3f" % f.rsquared, {c: f"{f.params[c]:.3f} ({f.tvalues[c]:.0f})" for c in f.params.index})
