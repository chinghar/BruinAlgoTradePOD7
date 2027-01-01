"""Which group of features carries the coin ceiling besides funding? Learner without, and with only, each group. 7-day horizon, entry one bar later, net of costs, by half-year; price part shown apart from funding income."""
import sys; sys.path[:0] = ["scratch"]
import io, contextlib, numpy as np, pandas as pd, lightgbm as lgb
with contextlib.redirect_stdout(io.StringIO()): from cc2 import *
G = {"funding and gap": ["b", "b9", "b63", "db", "fu", "f3", "f21", "f90", "df"], "past moves": [k for k in f if k[0] in "zc"] + ["hi", "lo"], "volume": ["v1", "v3", "v21", "lv", "sh", "dsh"], "volatility, age": ["vr", "vl", "sd", "age"]}; h = 21; ALL = list(X.columns)
y = (rk(R.where(L | L.shift(1, fill_value=False))).shift(-1).rolling(h).sum().shift(-(h - 1)) / sd / h ** .5).clip(-5, 5).stack().reindex(X.index)
def run(C, seed=1):
    out = []
    for a in pd.date_range("2020-10-01", "2022-10-01", freq="3MS"):
        a0, a1 = a.value // 10 ** 6, (a + pd.DateOffset(months=3)).value // 10 ** 6; tr = (dt < a0 - (h + 1) * H8) & y.notna().to_numpy(); te = (dt >= a0) & (dt < a1); g = lgb.train(dict(objective="l2", learning_rate=.03, num_leaves=15, min_data_in_leaf=400, feature_fraction=.5, bagging_fraction=.6, bagging_freq=1, lambda_l2=50, verbose=-1, num_threads=4, seed=seed), lgb.Dataset(X.loc[tr, C], y[tr]), 120); out.append(pd.Series(g.predict(X.loc[te, C]), X.index[te]))
    w = pd.concat(out).unstack(); w = rk(w) / sd.reindex(w.index)[w.columns]; w = rk(w).fillna(0).rolling(h, min_periods=1).mean(); w = w.div(w.abs().sum(axis=1), axis=0).shift(1).fillna(0); p = (w.shift(1) * E.reindex(w.index)[w.columns]).sum(axis=1); u = -(w.shift(1) * F.reindex(w.index)[w.columns].fillna(0)).sum(axis=1); c = (w.diff().abs() * cost.reindex(w.index)[w.columns].fillna(13e-4)).sum(axis=1).shift(1).fillna(0); i = pd.to_datetime(w.index, unit="ms"); return [a.set_axis(i) for a in (p, u, c)]
J = [("everything", ALL)] + [("without " + k, [c for c in ALL if c not in v]) for k, v in G.items()] + [("only " + k, [c for c in ALL if c in v]) for k, v in G.items()]
for k, C in J[int(sys.argv[1])::2]: p, u, c = run(C); print(f"{k:28s} net {s(p + u - c):+.2f} price only {s(p - c):+.2f} | net by half-year {half((p + u - c).dropna())}", flush=True)
