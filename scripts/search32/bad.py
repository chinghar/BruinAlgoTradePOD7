import sys; sys.path[:0] = ["src", "scripts/quake"]; import numpy as np, pandas as pd; from netspec.edge import quake_eu as eu
s = 504012
for y in (2016, 2017, 2018):
    d = eu.stocks(y); d = d[d.s == s].sort_values("date"); print(y, d.x.unique(), d.cur.unique(), len(d), "px range", d.px.min(), d.px.max(), "abs r > 10%:", int((d.r.abs() > .1).sum()), "af", d.af.unique()[:5])
d = eu.stocks(2017); d = d[d.s == s].sort_values("date"); d["g"] = d.px / d.px.shift() - 1; print(d[(d.date >= "2017-09-10") & (d.date <= "2017-10-10")].round(4).to_string())
for f in ("20170915", "20170918", "20170919", "20170920", "20170921", "20170922"):
    x = pd.read_parquet(eu.RAW / f"{f}.parquet"); x = x[x.s == s]; print(f, "underlying in the option file by exchange", x.groupby("x").u.median().round(3).to_dict(), "strikes", sorted(x.k.unique())[:6])
