"""Elastic or plastic? After a big one-day move, does the share of trading done at the new level (centre of mass against the close) tell fading from lasting? 2005-2012."""
import numpy as np, pandas as pd
from pathlib import Path
S = Path(__file__).parent; d = pd.read_parquet(S / "dip.parquet"); pd.set_option("display.width", 220); d = d.sort_values(["permno", "t"]); g = d.groupby("permno"); d["r"] = d.ret - d.ret.groupby(d.date).transform("mean"); sd = g.r.transform(lambda x: x.rolling(60, min_periods=30).std().shift(1)).clip(lower=.006); d["z"] = d.r / sd; sg = np.sign(d.z)
pc = d.cprc / (1 + d.ret); d["phi"] = (np.log(d.vw / pc) / np.log(d.cprc / pc)).clip(-1, 2); d["phic"] = (np.log(d.av / pc) / np.log(d.cprc / pc)).clip(-1, 2); d["lag"] = -(d.D) * sg * 1e4; d["gapshare"] = (d.night / d.ret).clip(-1, 2); d["lv"] = np.log(d.total_dollar_m / g.total_dollar_m.transform(lambda x: x.rolling(40, min_periods=20).median().shift(1)))
e = d[(d.z.abs() > 3)].copy(); s = np.sign(e.z)
for h in ("y_night", "y_day", "y1", "y2_5", "y6_20"): e[h] = s * (e[h] - 0) * 1e4
m = {h: d[h].groupby(d.date).mean() * 1e4 for h in ("y_night", "y_day", "y1", "y2_5", "y6_20")}
for h in m: e[h] = e[h] - s * e.date.map(m[h])
print("events", len(e), "a year", len(e) / 8)
def show(n, k):
    o = []
    for b, a in e.groupby(k):
        by = a.groupby("date")[["y_night", "y_day", "y1", "y2_5", "y6_20"]].mean(); o.append([n, b, len(a), *(f"{a[h].mean():6.1f} ({by[h].mean() / by[h].std() * len(by) ** .5:4.1f})" for h in by)])
    print(pd.DataFrame(o, columns=["split", "bin", "n", "next night", "next day", "day 1", "days 2-5", "days 6-20"]).to_string(index=False))
show("direction", np.sign(e.z)); show("mass moved (VWAP share of move)", pd.qcut(e.phi, 5, labels=False)); show("heavy trades ahead of light ones", pd.qcut(e.lag, 5, labels=False)); show("overnight share", pd.qcut(e.gapshare, 5, labels=False)); show("volume", pd.qcut(e.lv, 5, labels=False))
e["score"] = e.phi.rank(pct=True) + e.lag.rank(pct=True) + e.lv.rank(pct=True); show("all three", pd.qcut(e.score, 10, labels=False)); show("all three x sign", pd.qcut(e.score, 5, labels=False).astype(str) + np.where(e.z > 0, " up", " down"))
