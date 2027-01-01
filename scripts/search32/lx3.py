"""At what hour are the futures and cash closes taken? Regress each return on the S&P 500 of the same, the previous and the next day: a close at 17:30 in Frankfurt leaves half of the US day for tomorrow."""
import sys; sys.path[:0] = ["src", "scratch"]
import numpy as np, pandas as pd, os
from lx2 import R, P, O
f = O + "spx.parquet"
if not os.path.exists(f):
    from podseven.data import connect
    pd.read_sql("select date, sprtrn::float8 r from crsp.dsi where date between '1997-01-01' and '2012-12-31'", connect().connection.connection, parse_dates=["date"]).to_parquet(f)
s = pd.read_parquet(f).set_index("date").r.reindex(R.index).fillna(0); c = np.log(P["c"]).diff().clip(-.2, .2)
def b(y, a, z):
    k = y.notna() & (y.index >= a) & (y.index <= z); k &= k.shift(1, fill_value=False); X = np.c_[np.ones(k.sum()), s[k], s.shift(1)[k]]; o = np.linalg.lstsq(X, y[k], rcond=None)[0]; return f"{o[1]:+.2f} {o[2]:+.2f}"
for nm, T in (("futures", R), ("cash", c)):
    print(nm, "coefficient on S&P same day, day before"); print(pd.DataFrame({(a[:4] + "-" + z[:4]): {n: b(T[n], a, z) for n in T if T[n][a:z].notna().sum() > 150} for a, z in (("2002", "2003-10-31"), ("2003-11", "2005-12-31"), ("2006", "2007-12-31"), ("2008", "2009-12-31"), ("2010", "2012-12-31"))}).to_string())
print("futures minus cash, same-day correlation by period"); print(pd.DataFrame({y: {n: R[n][str(y)].corr(c[n][str(y)]) for n in R} for y in range(2002, 2013)}).round(2).to_string())
