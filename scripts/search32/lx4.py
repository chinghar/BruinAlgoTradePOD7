"""Official index closes (Compustat) against futures settlements and OptionMetrics cash closes: same-day correlation, and which one leads."""
import sys; sys.path[:0] = ["scratch"]
import numpy as np, pandas as pd
from lx2 import R, P, O
L = pd.read_parquet(O + "cash_long.parquet"); K = L.pivot_table(index="date", columns="name", values="c")
def ret(x): x = np.log(x.dropna()); return x.diff().clip(-.2, .2)
m = {"ESTX50": "ESTX50", "DAX": "DAX", "CAC": "CAC", "FTSE": "FTSE", "OMX": "OMX", "AEX": "AEX", "SMI": "SMI", "MIB": "BCI", "IBEX": "IBEX", "BEL": "BEL", "HEX": "HEX25", "MDAX": "MDAX", "STX50": "STX50"}
C = pd.DataFrame({k: ret(K[v]) for k, v in m.items()}).reindex(R.index); c = pd.DataFrame({k: ret(P["c"][k]) for k in m}).reindex(R.index)
T = {}
for k in m:
    a, b, o = R[k], C[k], c[k]; T[k] = {"fut~comp": a.corr(b), "fut(t+1)~comp": a.shift(-1).corr(b), "fut~comp(t+1)": a.corr(b.shift(-1)), "fut~om": a.corr(o), "comp~om": b.corr(o), "comp(t+1)~om": b.shift(-1).corr(o), "comp~om(t+1)": b.corr(o.shift(-1))}
print(pd.DataFrame(T).T.round(3).to_string())
print("fut~comp by year"); print(pd.DataFrame({y: {k: R[k][str(y)].corr(C[k][str(y)]) for k in m} for y in range(2002, 2013)}).round(3).to_string())
s = pd.read_parquet(O + "spx.parquet").set_index("date").r.reindex(R.index).fillna(0)
def b(y, a, z):
    k = y.notna() & (y.index >= a) & (y.index <= z); k &= k.shift(1, fill_value=False); X = np.c_[np.ones(k.sum()), s[k], s.shift(1)[k]]; o = np.linalg.lstsq(X, y[k], rcond=None)[0]; return f"{o[1]:+.2f} {o[2]:+.2f}"
print("official closes on S&P same day, day before"); print(pd.DataFrame({(a[:4] + "-" + z[:4]): {n: b(C[n], a, z) for n in C if C[n][a:z].notna().sum() > 150} for a, z in (("2002", "2003-10-31"), ("2003-11", "2005-12-31"), ("2006", "2007-12-31"), ("2008", "2009-12-31"), ("2010", "2012-12-31"))}).to_string())
