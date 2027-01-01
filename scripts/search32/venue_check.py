import sys; sys.path[:0] = ["src"]; import numpy as np, pandas as pd; from netspec.edge import quake_eu as eu
ch = tot = 0
for y in range(2006, 2024):
    a = pd.read_parquet(eu.RAW / f"stock_{y}.parquet")[["s", "x", "cur"]].drop_duplicates("s"); b = eu.stocks(y)[["s", "x", "cur"]].drop_duplicates("s"); m = a.merge(b, on="s", suffixes=("", "_new")); ch += ((m.x != m.x_new) | (m.cur != m.cur_new)).sum(); tot += len(m)
print("stock-years with another venue than before:", ch, "of", tot)
for a, b in ((2004, 2012), (2010, 2023)):
    D, n, M = eu.moves(a, b); r = np.abs(M["rx"]); print(a, b, "days", len(D), "names", len(n), "moves replaced by rule 2:", int(M["wrong"].sum()), "moves beyond 50%:", int((r > .5).sum()), "beyond 100%:", int((r > 1).sum()))
d = eu.stocks(2017); d = d[d.s == 504012]; print("504012 in 2017: venue", d.x.unique(), "range", d.px.min(), d.px.max())
