"""E01: calendar timing of the US market (turn of month, pre-holiday). Grid logged as one entry."""
import itertools, json
import numpy as np, pandas as pd
from netspec.edge import data, bt, calendar as cal

f = data.kf("F-F_Research_Data_Factors_daily")
res = []
for seg_name, seg in zip(["early", "late"], data.segments(f)):
    mx, rf = seg["Mkt-RF"], seg["RF"]
    configs = [("tom", b, a) for b, a in itertools.product([1, 2, 3], [1, 2, 3, 4, 5])] + [("prehol", 0, 0), ("always", 0, 0)]
    for kind, b, a in configs:
        pos = {"tom": lambda: cal.tom_position(seg.index, b, a), "prehol": lambda: cal.preholiday_position(seg.index),
               "always": lambda: pd.Series(1.0, index=seg.index)}[kind]()
        for bps in [2, 10]:
            s = cal.daily_strategy(pos, mx, rf, bps)
            al, t, be = bt.alpha(s["ex"], mx.rename("mkt").to_frame(), 5)
            m = s["ex"].resample("ME").sum()
            rec = s["ex"][s.index > s.index.max() - pd.DateOffset(years=5)]
            res.append(dict(seg=seg_name, kind=kind, before=b, after=a, bps=bps, frac=float(pos.mean()),
                            sr=bt.sharpe(s["ex"], 252), ann_ex=float(s["ex"].mean() * 252),
                            alpha_ann=al * 252, alpha_t=t, beta=be["mkt"], sr_recent5=bt.sharpe(rec, 252),
                            ret_recent5=float(rec.sum())))
df = pd.DataFrame(res)
pd.set_option("display.width", 200)
print(df[df.bps == 10].round(3).to_string(index=False))
bt.log({"id": "E01", "family": "D7 calendar", "desc": "market timing: TOM windows (before 1-3, after 1-5), pre-holiday; vs cash; alpha on Mkt-RF NW5",
        "n_configs": int(len(df) / 2), "costs_bps": [2, 10], "segments": ["1926-1972", "1997-2026"],
        "results": df.round(4).to_dict("records")})
