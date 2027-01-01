"""US common stocks 1997-2012 (design years only): daily panels for the cheap screens."""
import numpy as np, pandas as pd, sys
from pathlib import Path
OUT = Path(__file__).parent
fr = []
for y in range(1997, 2013):
    d = pd.read_parquet(f"data/v2/raw/crsp_{y}.parquet", columns=["permno", "date", "prc", "ret", "vol", "shrout"])
    d["prc"] = d.prc.abs(); d["me"] = d.prc * d.shrout / 1e3
    fr.append(d)
d = pd.concat(fr, ignore_index=True); del fr
# keep stocks that are ever among the 1700 largest at a year's end or middle
q = d[d.date.dt.month.isin([1, 4, 7, 10])]; k = q.groupby([q.date.dt.to_period("Q"), q.permno]).me.mean()
keep = k[k.groupby(level=0).rank(ascending=False) <= 1700].index.get_level_values(1).unique()
d = d[d.permno.isin(keep)]; print(len(keep), len(d))
piv = lambda c: d.pivot(index="date", columns="permno", values=c).astype("float32")
P, R, V, S = piv("prc"), piv("ret"), piv("vol"), piv("shrout")
# adjustment factor for splits, from return against price change (dividends left out)
f = (1 + R) * P.shift(1) / P; f = f.where((f - 1).abs() > .04, 1.0).fillna(1.0)
adj = np.log(P.ffill()) + np.log(f.astype("float64")).cumsum().astype("float32")  # split-adjusted log price
TO = (V / (S * 1000)).where(S > 0); ME = P * S / 1e3
for n, x in (("lp", adj.where(P.notna())), ("r", R), ("to", TO), ("me", ME), ("prc", P), ("dv", P * V / 1e6)):
    x.to_parquet(OUT / f"{n}.parquet")
print(P.shape, P.index[0], P.index[-1])
