import numpy as np, pandas as pd
from pathlib import Path
S = Path(__file__).parent; X = pd.read_parquet(S / "slow.parquet"); names = [c for c in X if c not in ("date", "permno")]
L = lambda f: pd.read_parquet(S / f"{f}.parquet"); lp, me, dv, r = L("lp"), L("me"), L("dv"), L("r"); liq = dv.rolling(20).mean() > 20; cum = r.sub(r.where(liq).mean(axis=1), axis=0).fillna(0).cumsum()
ctl = {"sz": np.log(me), "turn": np.log(dv.rolling(20).mean() / me), "vol": r.rolling(60, min_periods=40).std(), "r5": lp - lp.shift(5), "r20": lp - lp.shift(20), "r250": lp.shift(20) - lp.shift(250)}; Y = {"5d": cum.shift(-5) - cum, "20d": cum.shift(-20) - cum, "d2-20": cum.shift(-20) - cum.shift(-1)}
ix = pd.to_datetime(lp.index); i = pd.Series(range(len(ix)), index=ix).reindex(X.date).values; j = pd.Series(range(len(lp.columns)), index=lp.columns).reindex(X.permno).values; good = np.isfinite(i) & np.isfinite(j); X = X[good].reset_index(drop=True); i, j = i[good].astype(int), j[good].astype(int)
for k, a in {**ctl, **Y}.items(): X[k] = a.values[i, j]
assert X["20d"].std() > .01
C = list(ctl); G = [g for _, g in X.groupby("date")]; res = []; pd.set_option("display.width", 220); pd.set_option("display.max_rows", 100)
def nw(v, q): e = v - v.mean(); s2 = (e @ e) / len(v) + 2 * sum((1 - a / (q + 1)) * (e[a:] @ e[:-a]) / len(v) for a in range(1, q + 1)); return v.mean() / (s2 / len(v)) ** .5
for n in names:
    b = []
    for g in G:
        g = g[[n] + C + list(Y)].dropna()
        if len(g) < 300: b.append([np.nan] * 3); continue
        A = np.c_[g[[n] + C].rank(pct=True).sub(.5).values, np.ones(len(g))]; b.append(np.linalg.lstsq(A, g[list(Y)].values.clip(-.4, .4), rcond=None)[0][0])
    b = np.array(b) * 1e4; k = np.isfinite(b[:, 0]); h = len(b) // 2; res.append([n, b[k, 0].mean(), nw(b[k, 0], 1), b[k, 1].mean(), nw(b[k, 1], 4), b[k, 2].mean(), nw(b[k, 2], 4), np.nanmean(b[:h, 1]), np.nanmean(b[h:, 1])])
print(pd.DataFrame(res, columns=["measure, 20-day average", "5d bp", "t5", "20d bp", "t20", "d2-20 bp", "t", "20d first half", "second half"]).sort_values("t20").round(1).to_string(index=False))
