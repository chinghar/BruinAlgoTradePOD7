"""Do European index options say anything about tomorrow's index future? Open interest as a potential well, depth to which a volatility shock sinks into the term structure, and a learner on all of it. 2002-2012."""
import sys, glob; sys.path[:0] = ["scratch"]
import numpy as np, pandas as pd, lightgbm as lgb
from lx2 import R, M, O
K = pd.read_parquet(O + "cash_long.parquet").pivot_table(index="date", columns="name", values="c").reindex(R.index); N = ["ESTX50", "DAX", "CAC", "FTSE", "AEX", "SMI", "OMX", "BEL", "MIB"]
C = pd.DataFrame({n: np.log(K[n]).diff() if n != "MIB" else R[n] for n in N}).clip(-.15, .15); F = C.copy(); F["2007":] = R[N]["2007":]; sd = C.rolling(60, min_periods=30).std(); Y = (F.shift(-1) / sd).clip(-6, 6)
iv = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(O + "iv_*.parquet"))]); iv["name"] = iv.id.map(M); iv = iv[iv.name.isin(N)]; A = iv.groupby(["name", "date", "days"]).iv.mean().unstack("days"); V = {k: A[k].unstack("name").reindex(R.index)[[n for n in N if n in A.index.get_level_values(0)]].reindex(columns=N).ffill(limit=2) for k in (30, 91, 182, 365)}
oi = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(O + "oi_*.parquet"))]); oi["name"] = oi.id.map(M); oi = oi[oi.name.isin(N)]; oi["ttm"] = (oi.expiration - oi.date).dt.days
def agg(lo, hi, num, den): z = oi[oi.ttm.between(lo, hi)].groupby(["date", "name"])[["g_c", "g_p", "f_c", "f_p", "d_c", "d_p", "oi_c", "oi_p", "v_c", "v_p", "vd_c", "vd_p", "vv_c", "vv_p"]].sum(); return (z.eval(num) / z.eval(den).replace(0, np.nan)).unstack("name").reindex(index=R.index, columns=N)
d1 = lambda x: x.diff(); rel = lambda x: x / x.rolling(60, min_periods=30).std(); ls = {k: np.log(v) for k, v in V.items()}; rv = (C ** 2).rolling(21).mean() * 252
S = {"well force, last week": agg(1, 7, "f_c+f_p", "g_c+g_p"), "well force, 8-35 days": agg(8, 35, "f_c+f_p", "g_c+g_p"), "call minus put gamma": agg(1, 35, "g_c-g_p", "g_c+g_p"), "traded delta": agg(1, 70, "vd_c+vd_p", "vd_c-vd_p"), "put share of volume": agg(1, 70, "v_p", "v_c+v_p"), "held delta": agg(1, 200, "d_c+d_p", "d_c-d_p"), "traded vega, puts": agg(1, 200, "vv_p", "vv_c+vv_p"),
     "front vol jump": rel(d1(ls[30])), "back vol jump": rel(d1(ls[365])), "premium of variance": np.log(V[30] ** 2 / rv), "slope 365-30": ls[365] - ls[30]}
b = lambda y, x: (y * x).rolling(120, min_periods=60).sum() / (x * x).rolling(120, min_periods=60).sum(); S["depth: back jump beyond front"] = rel(d1(ls[365]) - b(d1(ls[365]), d1(ls[30])).shift(1) * d1(ls[30])); S["front jump beyond index move"] = rel(d1(ls[30]) - b(d1(ls[30]), C).shift(1) * C); S["held delta, 5-day change"] = S["held delta"].diff(5); S["slope, 5-day change"] = S["slope 365-30"].diff(5)
s = lambda a: a.mean() / a.std() * 252 ** .5 if len(a) > 50 else np.nan; P = (("2002", "2004"), ("2005", "2007"), ("2008", "2009"), ("2010", "2012"))
def book(x, Y, rv):
    k = x.notna() & Y.notna(); x, Y = x.where(k), Y.where(k)
    if rv: x, Y = x.sub(x.mean(axis=1), axis=0), Y.sub(Y.mean(axis=1), axis=0); x = x - x.rolling(250, min_periods=60).mean().shift(1)
    else: x = x - x.rolling(250, min_periods=60).mean().shift(1)
    w = x.div(x.abs().rolling(250, min_periods=60).mean().shift(1)).clip(-3, 3); g = (w * Y).sum(axis=1)[k.sum(axis=1) >= 3] / 8; return f"{s(g):+.2f} [" + " ".join(f"{s(g[a:z]):+.1f}" for a, z in P) + "]"
print("gross Sharpe, signal as is: market next day | a day later | country against rest next day | a day later")
for n, x in S.items(): print(f"{n:30s}", book(x, Y, 0), "|", book(x, Y.shift(-1), 0), "|", book(x, Y, 1), "|", book(x, Y.shift(-1), 1))
X = pd.concat({n: pd.DataFrame({k: v[n] for k, v in S.items()} | {"r1": C[n] / sd[n], "r5": C[n].rolling(5).sum() / sd[n] / 2.2, "r21": C[n].rolling(21).sum() / sd[n] / 4.6}) for n in N}, names=["n", "date"]).astype("float32"); dt = X.index.get_level_values("date"); X.columns = [f"c{j}" for j in range(X.shape[1])]
for h in (1, 5):
    for q in (0, 1):
        T = (F.shift(-1).rolling(h).sum().shift(-(h - 1)) / sd / h ** .5).clip(-5, 5); T = T.sub(T.mean(axis=1), axis=0) if q else T; y = T.unstack().rename_axis(["n", "date"]).reindex(X.index); out = []
        for a in range(2005, 2013):
            tr = (dt < pd.Timestamp(a, 1, 1) - pd.Timedelta(days=2 * h)) & y.notna().to_numpy(); te = dt.year == a; k = lgb.train(dict(objective="l2", learning_rate=.03, num_leaves=12, min_data_in_leaf=400, feature_fraction=.5, bagging_fraction=.6, bagging_freq=1, lambda_l2=50, verbose=-1, num_threads=6, seed=1), lgb.Dataset(X[tr], y[tr]), 120); out.append(pd.Series(k.predict(X[te]), X.index[te]))
        w = pd.concat(out).unstack("n")[N]; w = w.sub(w.mean(axis=1), axis=0) if q else w; w = w.rolling(h).mean(); w = (w / w.abs().mean(axis=1).rolling(120, min_periods=30).mean().shift(1).to_numpy()[:, None]).clip(-3, 3); g = (w * Y).sum(axis=1) / 8; c = (w.diff().abs() * (2e-4 / sd)).sum(axis=1) / 8; n = (g - c)["2005-03":]; print(f"learner h {h} {'relative' if q else 'market'}: gross {s(g):+.2f} net {s(n):+.2f} [" + " ".join(f"{s(n[a:z]):+.1f}" for a, z in P[1:]) + "]")
