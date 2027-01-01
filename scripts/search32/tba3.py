"""Customer flow as a push on one mortgage coupon: does the price move come back, by window, 2011-2015? FN30 3.0-4.5."""
import numpy as np, pandas as pd, statsmodels.api as sm
from pathlib import Path
O = Path(__file__).parent; d = pd.read_parquet(O / "tba_dev.parquet"); d = d[(d.ag == "01F") & (d.term == "6") & d.cp.isin([3., 3.5, 4., 4.5]) & d.w.between(16, 33)]
d["per"] = d.sd.dt.to_period("M"); s = d.groupby(["c", "per"]).agg(s=("sd", lambda x: x.mode().iloc[0]), n=("nd", "sum")).reset_index(); d = d.merge(s, on=["c", "per"]); d = d[d.n > 200]; days = pd.DatetimeIndex(sorted(d.d.unique())); pos = pd.Series(range(len(days)), days); d["t"] = d.d.map(pos); d["ts"] = np.searchsorted(days, pd.DatetimeIndex(d.s)); d = d[d.ts - d.t >= 3]
f = d.groupby(["cp", "t"]).s.min().rename("front").reset_index(); d = d.merge(f, on=["cp", "t"]); d = d[d.s == d.front]; d["fl"] = d.cbuy.fillna(0) - d.csell.fillna(0)
P = d.pivot_table(index=["t", "w"], columns="cp", values="pd") * 32; Q = d.pivot_table(index=["t", "w"], columns="cp", values="fl")
# average path within the day around every clock: does a move in one half hour reverse in the next ones (all coupons together and coupon against neighbours)?
lvl = P.mean(axis=1).unstack("w"); tw = (P[3.5] - .5 * P[3.] - .5 * P[4.]).unstack("w"); tw2 = (P[4.] - .5 * P[3.5] - .5 * P[4.5]).unstack("w")
for lab, x in (("level", lvl), ("3.5 fly", tw), ("4.0 fly", tw2)):
    r = x.diff(axis=1); out = []
    for w in range(17, 32):
        a, b = r[w], x[min(w + 3, 33)] - x[w]; z = pd.concat([a, b], axis=1).dropna(); z = z[(z.iloc[:, 0].abs() < 12) & (z.iloc[:, 1].abs() < 20)]; m = sm.OLS(z.iloc[:, 1], sm.add_constant(z.iloc[:, 0])).fit(); out.append(f"{w // 2}:{'30' if w % 2 else '00'} {m.params.iloc[1]:.2f}({m.tvalues.iloc[1]:.1f})")
    print(lab, "slope of next 90 min on this half hour:", " ".join(out))
fl = Q.groupby("t").sum(); print("customer net buying per day, $M:", fl.describe().round(0).loc[["mean", "std"]].to_string())
B = pd.read_parquet(O / "tba_B.parquet"); print(B.shape)
