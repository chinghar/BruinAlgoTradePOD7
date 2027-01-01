"""Roll speed in bond futures, done apart: what was missing in pz1, and the answer."""
import sys; sys.path[:0] = ["scratch"]
import numpy as np, pandas as pd
from lx2 import d
from lx6 import strip
rows = []
for i, nm in {762474: "BUND", 762475: "BOBL", 762476: "SCHATZ"}.items():
    x = d[d.id == i].copy(); x = x[x.ex == x.groupby("ex").vol.sum().idxmax()]; x["k"] = x.groupby("date").expiration.rank(method="dense"); near = x[x.k == 1].drop_duplicates("date").set_index("date").ttm; print(nm, "days to expiry of the nearest contract: min", near.min(), "share of days within 3-10:", round(near.between(3, 10).mean(), 3), "volume of 1st and 2nd contract by days left"); v = x.pivot_table(index="date", columns="k", values="vol").fillna(0); print("   ", (v[2] / (v[1] + v[2])).groupby(near).median().round(2).loc[:16].to_dict())
    r = strip(i)[0][1]; q = x[x.k <= 2].sort_values(["fut", "date"]); q["r"] = q.groupby("fut").px.transform(lambda p: np.log(p / p.shift(1))); q = q.pivot_table(index="date", columns="k", values="r"); z = pd.DataFrame({"sh": v[2] / (v[1] + v[2]), "ttm": near, "f5": (r.rolling(5).sum().shift(-6) / r.rolling(60, min_periods=30).std() / 5 ** .5).reindex(v.index), "c5": (q[1] - q[2]).rolling(5).sum().shift(-5)}); z = z[z.ttm.between(4, 11)]; z["ex"] = z.sh - z.groupby("ttm").sh.transform(lambda a: a.expanding().mean().shift(1)); z["name"] = nm; rows.append(z.reset_index())
z = pd.concat(rows); print("missing share", z.isna().mean().round(2).to_dict()); e = z.groupby(["name", pd.Grouper(key="date", freq="ME")])[["ex", "f5", "c5"]].mean(); a = e[["ex", "f5"]].dropna(); b = e[["ex", "c5"]].dropna(); print("rolls", len(a), "corr(early roll, next 5 days)", round(a.corr().iloc[0, 1], 3), "t", round(a.corr().iloc[0, 1] * len(a) ** .5, 1), "| rolls", len(b), "with calendar spread", round(b.corr().iloc[0, 1], 3) if len(b) > 5 else None)
