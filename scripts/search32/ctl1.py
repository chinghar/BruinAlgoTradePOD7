"""CONTROL for lx8: a hidden law of known strength is planted in next-day returns; does the learner find it? Ceiling test: walk-forward ridge and boosted trees on every daily-close and calendar feature, 8 national indices 1988-2012. What Sharpe could any law on these data reach?"""
import sys; sys.path[:0] = ["scratch"]
import numpy as np, pandas as pd, lightgbm as lgb, time
from lx5 import C, N
t0 = time.time(); sd = C.rolling(60, min_periods=30).std(); Z = (C / sd).clip(-5, 5); m = Z.mean(axis=1); i = C.index; per = i.to_period("M"); one = pd.Series(1, i); fwd = one.groupby(per).cumsum(); back = one[::-1].groupby(per[::-1]).cumsum()[::-1]; lp = C.fillna(0).cumsum()
wed = pd.Series(i.day, i); fri = (i.weekday == 4) & (i.day >= 15) & (i.day <= 21); e = pd.Series(np.where(fri, np.arange(len(i)), np.nan), i); tof = e.bfill() - np.arange(len(i)); gap = pd.Series(i[1:].append(pd.DatetimeIndex([i[-1] + pd.Timedelta(days=1)])) - i, i).dt.days
# the calendar is that of tomorrow, the day whose return is forecast
cal = pd.DataFrame({"fwd": fwd.shift(-1), "back": back.shift(-1), "wd": pd.Series(i.weekday, i).shift(-1), "mon": pd.Series(i.month, i).shift(-1), "tof": (tof - 1).clip(-1, 25), "gap": gap.clip(1, 5)}, i)
def feats(n):
    f = {f"o{l}": Z[n].shift(l) for l in range(8)} | {f"m{l}": m.shift(l) for l in range(8)} | {f"oc{k}": Z[n].rolling(k).sum() / k ** .5 for k in (5, 10, 21, 63, 126, 252)} | {f"mc{k}": m.rolling(k).sum() / k ** .5 for k in (5, 10, 21, 63, 126, 252)}
    f |= {"vr": sd[n] / C[n].rolling(250).std(), "v5": C[n].rolling(5).std() / sd[n], "hi": (lp[n] - lp[n].rolling(250).max()) / sd[n] / 16, "lo": (lp[n] - lp[n].rolling(250).min()) / sd[n] / 16, "disp": Z.std(axis=1), "disp21": Z.std(axis=1).rolling(21).mean()}; return pd.DataFrame(f).join(cal)
X = pd.concat({n: feats(n) for n in N}, names=["n", "date"]).astype("float32"); s = lambda a: a.mean() / a.std() * 252 ** .5
def law(rv):
    a = -Z.shift(1) * np.sign(sd / C.rolling(250).std() - 1)              # hidden: fades the move of two days ago when volatility is high, follows it when low
    a = a.sub(a.mean(axis=1), axis=0) if rv else a * 0 + a.mean(axis=1).to_numpy()[:, None]; return a / a.stack().std()
def wf(h, rv, amp):
    L = law(rv); R0 = C.shift(-1) + amp * sd * L.fillna(0)
    Y = (R0 / sd).clip(-5, 5)
    if rv: Y = Y.sub(Y.mean(axis=1), axis=0)
    y = Y.unstack().rename_axis(["n", "date"]).reindex(X.index); d = X.index.get_level_values("date"); out = {"ridge": [], "trees": []}; A = ((X - X.mean()) / X.std()).fillna(0).clip(-4, 4).to_numpy("float64"); D = pd.get_dummies(X[["fwd", "back", "wd", "mon"]].where(X[["fwd", "back"]].max(axis=1) < 40).clip(upper=11).astype("Int64").astype(str)).to_numpy("float64"); A = np.c_[A, D]
    for a in range(1994, 2013, 2):
        tr = (d < pd.Timestamp(a, 1, 1) - pd.Timedelta(days=2 * h)) & y.notna().to_numpy() & X.oc252.notna().to_numpy(); te = (d.year >= a) & (d.year < a + 2); G = A[tr].T @ A[tr] + 3000 * np.eye(A.shape[1]); b = np.linalg.solve(G, A[tr].T @ y[tr].to_numpy()); out["ridge"].append(pd.Series(A[te] @ b, X.index[te]))
        k = lgb.train(dict(objective="l2", learning_rate=.03, num_leaves=15, min_data_in_leaf=800, feature_fraction=.5, bagging_fraction=.6, bagging_freq=1, lambda_l2=50, verbose=-1, num_threads=6, seed=1), lgb.Dataset(X[tr], y[tr]), 150); out["trees"].append(pd.Series(k.predict(X[te]), X.index[te]))
    R1 = (R0 / sd).clip(-6, 6)
    for q, o in out.items():
        w = pd.concat(o).unstack("n")[N]; w = w.sub(w.mean(axis=1), axis=0) if rv else w - w.expanding(250).mean().shift(1).fillna(0) * 0; w = w.rolling(h).mean() if h > 1 else w; w = w / w.abs().mean(axis=1).rolling(250, min_periods=60).mean().shift(1).to_numpy()[:, None]; w = w.clip(-3, 3); g = (w * R1).sum(axis=1) / 8; c = (w.diff().abs() * (2e-4 / sd)).sum(axis=1) / 8; n = (g - c)["1995":]; g = g["1995":]; f = lambda z: " ".join(f"{s(z[str(p):str(p + 2)]):+.1f}" for p in range(1995, 2013, 3)); print(f"planted {amp:.2f} sd {'relative' if rv else 'market  '} {q}: gross {s(g):+.2f} net of 2 bp {s(n):+.2f} by 3 years [{f(n)}]  {time.time() - t0:.0f}s", flush=True)
for rv in (1, 0):
    for amp in (.03, .06): g = (law(rv) * ((C.shift(-1) + amp * sd * law(rv).fillna(0)) / sd).clip(-6, 6)).sum(axis=1)["1995":]; print(f"true law, planted {amp}: gross {s(g):+.2f}"); wf(1, rv, amp)
