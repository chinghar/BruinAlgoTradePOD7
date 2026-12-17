"""E02: monthly books on Ken French 49 industries and factors (seasonality, momentum, reversal, factor momentum)."""
import itertools
import numpy as np, pandas as pd
from netspec.edge import data, bt, xs

ind = data.kf("49_Industry_Portfolios")
ff = data.kf("F-F_Research_Data_Factors").join(data.kf("F-F_Momentum_Factor")).join(data.kf("F-F_ST_Reversal_Factor"))
ff5 = data.kf("F-F_Research_Data_5_Factors_2x3")
ff = ff.join(ff5[["RMW", "CMA"]])
ff.columns = [c.strip() for c in ff.columns]
res = []

def evaluate(name, params, w_fn, R, bps_list=(10, 20)):
    for seg_name, Rs in zip(["early", "late"], data.segments(R)):
        w = w_fn(Rs)
        for bps in bps_list:
            o = bt.run(w, Rs, bps)
            o = o[w.abs().sum(1).shift(1).reindex(o.index).fillna(0).values > 0] if False else o
            o = o.loc[o.index[w.abs().sum(axis=1).values[:-1] > 0]]
            F = ff.reindex(o.index)
            facs = ["Mkt-RF", "SMB", "HML", "Mom"] + (["RMW", "CMA"] if F["RMW"].notna().all() else [])
            a, t, be = bt.alpha(o["net"], F[facs], 6)
            rec = o["net"][o.index > o.index.max() - pd.DateOffset(years=5)]
            res.append(dict(name=name, **params, seg=seg_name, bps=bps, n=len(o), sr_g=bt.sharpe(o["gross"], 12),
                            sr=bt.sharpe(o["net"], 12), ann=o["net"].mean() * 12, to=o["turnover"].mean(),
                            alpha_ann=a * 12, alpha_t=t, ret5=float(rec.sum()), facs=len(facs)))

for yrs, q in itertools.product([5, 10, 20], [0.2, 0.33]):
    evaluate("ind_seas", dict(p1=yrs, p2=q), lambda R: xs.ls_quantile(xs.same_month(R, yrs), q), ind)
for (look, skip), q in itertools.product([(12, 1), (6, 1), (3, 0), (1, 0)], [0.2]):
    evaluate("ind_mom", dict(p1=look, p2=skip), lambda R: xs.ls_quantile(xs.mom(R, look, skip), q), ind)
fac = ff[["SMB", "HML", "RMW", "CMA", "ST_Rev"]].dropna()
for look in [1, 3, 6, 12]:
    evaluate("fac_tsmom", dict(p1=look, p2=0), lambda R: xs.ts_sign(xs.mom(R, look, 0)) / R.shape[1], fac)
df = pd.DataFrame(res)
pd.set_option("display.width", 220)
print(df[df.bps == 10].round(3).to_string(index=False))
bt.log({"id": "E02", "family": "D7/G6 monthly KF", "desc": "49-industry same-month seasonality (5/10/20y, quintile/tercile), industry momentum/reversal, factor TS momentum (SMB,HML,RMW,CMA,ST_Rev); alpha on FF3+Mom(+RMW,CMA when available) NW6; cost on portfolio-weight changes only",
        "n_configs": int(len(df) / 4), "results": df.round(4).to_dict("records")})
