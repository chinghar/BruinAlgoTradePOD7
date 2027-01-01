"""Past moves only: linear, additive curves (stumps), pairs, full trees. Then the fitted curve of each scale, in units of next-week move per coin volatility."""
import sys; sys.path[:0] = ["scratch"]
import io, contextlib, numpy as np, pandas as pd, lightgbm as lgb
with contextlib.redirect_stdout(io.StringIO()):
    sys.argv = ["x", "9"]; exec(open("scratch/cc3.py").read().split("J = [")[0].replace("def run(C, seed=1):", "def run(C, seed=1, leaves=15, rounds=120, ridge=False):").replace("num_leaves=15", "num_leaves=leaves").replace("y[tr]), 120)", "y[tr]), rounds)"))
PM = G["past moves"]; MODE = sys.stdin.read().strip() if not sys.stdin.isatty() else "all"
def ridge(C):
    M = X[C].clip(-6, 6).fillna(0); M = M - M.groupby(level=0).transform("mean"); out = []
    for a in pd.date_range("2020-10-01", "2022-10-01", freq="3MS"):
        a0, a1 = a.value // 10 ** 6, (a + pd.DateOffset(months=3)).value // 10 ** 6; tr = (dt < a0 - (h + 1) * H8) & y.notna().to_numpy(); te = (dt >= a0) & (dt < a1); A = M[tr].to_numpy(float); out.append(pd.Series(M[te].to_numpy(float) @ np.linalg.solve(A.T @ A + 2000 * np.eye(len(C)), A.T @ y[tr].to_numpy(float)), X.index[te]))
    return pd.concat(out)
def score(pred):
    w = pred.unstack(); w = rk(w) / sd.reindex(w.index)[w.columns]; w = rk(w).fillna(0).rolling(h, min_periods=1).mean(); w = w.div(w.abs().sum(axis=1), axis=0).shift(1).fillna(0); p = (w.shift(1) * E.reindex(w.index)[w.columns]).sum(axis=1) - (w.shift(1) * F.reindex(w.index)[w.columns].fillna(0)).sum(axis=1); c = (w.diff().abs() * cost.reindex(w.index)[w.columns].fillna(13e-4)).sum(axis=1).shift(1).fillna(0); z = (p - c).set_axis(pd.to_datetime(w.index, unit="ms")); return f"net {s(z):+.2f} [{half(z)}]"
print("linear      ", score(ridge(PM)))
for nm, lv_, rd_ in (("curves only ", 2, 500), ("pairs       ", 3, 300), ("full trees  ", 15, 120)): p, u, c = run(PM, leaves=lv_, rounds=rd_); z = (p + u - c).dropna(); print(nm, f"net {s(z):+.2f} [{half(z)}]", flush=True)
tr = y.notna().to_numpy(); g = lgb.train(dict(objective="l2", learning_rate=.03, num_leaves=2, min_data_in_leaf=400, bagging_fraction=.6, bagging_freq=1, lambda_l2=50, verbose=-1, num_threads=4, seed=1), lgb.Dataset(X.loc[tr, PM], y[tr]), 600); sub = X.loc[tr, PM].sample(60000, random_state=1); C = pd.DataFrame(g.predict(sub, pred_contrib=True)[:, :-1], sub.index, PM); imp = C.std().sort_values(ascending=False)
print("curves over 2020-2022 (x = value in sd, deciles), strongest first")
for k in imp.index[:9]: q = pd.qcut(sub[k], 10, duplicates="drop"); print(f"  {k:4s} sd {imp[k]:.3f} | x " + " ".join(f"{v:+.1f}" for v in sub[k].groupby(q).median()) + " | y " + " ".join(f"{v * 100:+.0f}" for v in C[k].groupby(q).mean()))
