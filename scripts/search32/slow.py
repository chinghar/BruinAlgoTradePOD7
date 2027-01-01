"""The same rarely used measures, averaged over 20 days: does any of them work slowly, so that little trading is needed? 2005-2012."""
import numpy as np, pandas as pd, gc
from pathlib import Path
src = open(Path(__file__).parent / "scan.py").read().split("out = []")[0].replace("return d.loc[w, [\"date\", \"permno\", \"y_night\", \"y_day\"]], X[w]", "return d[['date','permno','cprc','total_dollar_m']], X"); exec(src)
X = []; 
for y in range(2005, 2013):
    k, F = year(y); m = F.groupby(k.permno.values).transform(lambda v: v.rolling(20, min_periods=12).mean()).astype("float32"); w = (k.date.dt.year == y); dts = np.sort(k.date[w].unique())[::5]; w &= k.date.isin(dts) & (k.cprc >= 5); X.append(pd.concat([k.loc[w, ["date", "permno"]], m[w]], axis=1)); print(y, int(w.sum()), end=" ", flush=True); del k, F, m; gc.collect()
X = pd.concat(X, ignore_index=True); X.to_parquet(S / "slow.parquet"); names = [c for c in X if c not in ("date", "permno")]
L = lambda f: pd.read_parquet(S / f"{f}.parquet"); lp, me, dv, r = L("lp"), L("me"), L("dv"), L("r"); cum = r.sub(r.where(dv.rolling(20).mean() > 2e7).mean(axis=1), axis=0).fillna(0).cumsum()
st = lambda a: a.stack().rename("v"); ctl = {"sz": np.log(me), "turn": np.log(dv.rolling(20).mean() / me), "vol": r.rolling(60, min_periods=40).std(), "r5": lp - lp.shift(5), "r20": lp - lp.shift(20), "r250": lp.shift(20) - lp.shift(250), "lpr": None}; Y = {"5d": cum.shift(-5) - cum, "20d": cum.shift(-20) - cum, "d2-20": cum.shift(-20) - cum.shift(-1)}
ix = pd.to_datetime(lp.index); pos = pd.Series(range(len(ix)), index=ix); cp = pd.Series(range(len(lp.columns)), index=lp.columns); i = pos.reindex(X.date).values; j = cp.reindex(X.permno).values; good = np.isfinite(i) & np.isfinite(j); X = X[good].reset_index(drop=True); i, j = i[good].astype(int), j[good].astype(int)
for k, a in {**ctl, **Y}.items():
    if a is not None: X[k] = a.values[i, j]
C = ["sz", "turn", "vol", "r5", "r20", "r250"]; res = []
for nme in names:
    b = []
    for t, g in X.groupby("date"):
        g = g[[nme] + C + list(Y)].dropna()
        if len(g) < 300: continue
        A = np.c_[g[[nme] + C].rank(pct=True).sub(.5).values, np.ones(len(g))]; b.append(np.linalg.lstsq(A, g[list(Y)].values.clip(-.4, .4), rcond=None)[0][0])
    b = np.array(b) * 1e4; row = [nme]
    for h in range(3):
        v = b[:, h]; q = 1 if h == 0 else 4; e = v - v.mean(); s2 = (e @ e) / len(v) + 2 * sum((1 - a / (q + 1)) * (e[a:] @ e[:-a]) / len(v) for a in range(1, q + 1)); row += [v.mean(), v.mean() / (s2 / len(v)) ** .5]
    res.append(row)
q = pd.DataFrame(res, columns=["measure", "5d bp", "t5", "20d bp", "t20", "d2-20 bp", "t"]).sort_values("t20"); pd.set_option("display.width", 200); pd.set_option("display.max_rows", 100); print("\n", q.round(1).to_string(index=False))
