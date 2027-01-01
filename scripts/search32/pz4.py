"""Size in basis points of the calendar-spread move in bond futures at the two days where it is largest (8 days and 1 day before the last trading day). To 2012."""
import sys; sys.path[:0] = ["scratch"]
import numpy as np, pandas as pd
from lx2 import d
rows = []
for i, nm in {762474: "BUND", 762475: "BOBL", 762476: "SCHATZ"}.items():
    x = d[d.id == i]; x = x[x.ex == x.groupby("ex").vol.sum().idxmax()].sort_values(["fut", "date"]).copy(); x["r"] = x.groupby("fut").px.transform(lambda p: np.log(p / p.shift(1))) * 1e4; E = np.sort(x.expiration.unique()); P = x.pivot_table(index="date", columns="expiration", values="r")
    for a, b in zip(E[:-1], E[1:]):
        t = P.index[P[a].notna()]
        if len(t) < 40: continue
        c = (P[a] - P[b]).reindex(t); rows += [{"c": nm, "k": k, "bp": c.iloc[k - 1]} for k in (-8, -1, 0)] + [{"c": nm, "k": "usual", "bp": v} for v in c.iloc[-60:-15]]
r = pd.DataFrame(rows); g = r.groupby(["c", "k"]).bp; print(pd.DataFrame({"n": g.count(), "mean bp": g.mean(), "sd bp": g.std(), "median": g.median()}).round(2).to_string())
