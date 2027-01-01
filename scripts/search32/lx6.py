"""Atlas for bond, rate and volatility futures, 2007-2012: own lags, neighbours on the curve, and cross effects with shares. Gross Sharpe a year for a unit bet."""
import sys; sys.path[:0] = ["scratch"]
import numpy as np, pandas as pd
from lx2 import d, R, O
def strip(i, lo=5, hi=4000, rank=None, diff=False, ppy=4):
    """Returns by rank of contract (1 = nearest with more than `lo` days), contract by contract."""
    x = d[d.id == i]; x = x[x.ex == x.groupby("ex").vol.sum().idxmax()].sort_values(["fut", "date"]).copy(); g = x.groupby("fut").px; x["r"] = x.px - g.shift(1) if diff else np.log(x.px / g.shift(1)); x = x[x.ttm.between(lo, hi)]; 
    if ppy == 4: x = x[x.expiration.dt.month % 3 == 0]
    x["k"] = x.groupby("date").expiration.rank(method="dense"); return x.pivot_table(index="date", columns="k", values="r"), x.pivot_table(index="date", columns="k", values="px"), x.pivot_table(index="date", columns="k", values="vol")
if __name__ == "__main__":
    B = pd.DataFrame({n: strip(i)[0][1] for n, i in {"SCHATZ": 762476, "BOBL": 762475, "BUND": 762474, "GILT": 762472}.items()}); E = strip(762473, diff=True)[0]; L = strip(762479, diff=True)[0]; SS = strip(762469, diff=True)[0]; V, VP, VV = strip(707860, ppy=12)
    print("days", {k: len(x) for k, x in dict(B=B, E=E, L=L, SS=SS, V=V).items()}); print("daily sd: bonds bp", (B.std() * 1e4).round(1).to_dict(), "| Euribor (Eurex) bp by quarter", (E.std() * 100).round(1).to_dict(), "| VSTOXX %", (V.std() * 100).round(1).to_dict(), "volume by month", VV.median().to_dict(), "first year with volume", VV[1].groupby(VV.index.year).median().to_dict())
    X = B.copy(); X["EQ"] = R["ESTX50"]; X["E4"] = E[4]; X["E8"] = E[8]; X["V1"] = V[1]; X["V4"] = V[4]; X = X["2007-02":]; sd = X.rolling(60, min_periods=30).std(); Z = X / sd; s = lambda a: a.mean() / a.std() * 252 ** .5; h = "2010-01"
    X["BU-BO"] = Z.BUND - Z.BOBL; X["BO-SC"] = Z.BOBL - Z.SCHATZ; X["FLY"] = Z.BUND - 2 * Z.BOBL + Z.SCHATZ; X["V1-V4"] = Z.V1 - Z.V4; sd = X.rolling(60, min_periods=30).std(); Z = (X / sd).clip(-5, 5)
    print("gross Sharpe, tomorrow's move on own past (+ goes on), halves"); 
    for n in Z: print(f"{n:7s}", " ".join(f"r{k} {s((Z[n].rolling(k).sum() / k**.5 * Z[n].shift(-1)).dropna()):+.2f}[{s((Z[n].rolling(k).sum() / k**.5 * Z[n].shift(-1)).dropna()[:'2009']):+.1f} {s((Z[n].rolling(k).sum() / k**.5 * Z[n].shift(-1)).dropna()[h:]):+.1f}]" for k in (1, 2, 5, 10, 21, 63)))
    print("gross Sharpe, tomorrow's move of the column on today's move of the row"); print(pd.DataFrame({b: {a: s((Z[a] * Z[b].shift(-1)).dropna()) for a in Z} for b in Z}).round(1).to_string())
    print("drift, Sharpe a year", s(X).round(2).to_dict())
