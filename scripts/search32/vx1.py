"""Volatility futures with a long history: forward volatility of Euro Stoxx 50 and DAX from option term structures 2002-2012, checked against traded VSTOXX futures. Then the plain trades: short, slope-timed, calendar spread."""
import sys, glob; sys.path[:0] = ["scratch"]
import numpy as np, pandas as pd
from lx2 import R, M, O
from lx6 import strip
iv = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(O + "iv_*.parquet"))]); iv["name"] = iv.id.map(M); A = iv.groupby(["name", "date", "days"]).iv.mean().unstack("days")
def forward(n):
    """Log forward volatility (30 days wide) at a fixed expiry, and its one-day change, for start times of 15 to 150 days."""
    a = A.loc[n].dropna(subset=[30, 60, 91]); dd = a.index; k = np.array(a.columns, float); W = (a.to_numpy() ** 2) * k; gap = np.r_[1, np.diff(dd).astype("timedelta64[D]").astype(int)]
    def f(i, tau): w = W[i]; g = np.isfinite(w); x = np.r_[0, k[g]]; y = np.r_[0, w[g]]; v = np.interp(tau + 30, x, y) - np.interp(tau, x, y); return .5 * np.log(max(v, 1e-6) / 30)
    L, D = {}, {}
    for tau in (15, 30, 45, 60, 90, 120, 150): L[tau] = [f(i, tau) for i in range(len(dd))]; D[tau] = [np.nan] + [f(i, tau - gap[i]) - f(i - 1, tau) if gap[i] < 6 else np.nan for i in range(1, len(dd))]
    return pd.DataFrame(L, dd), pd.DataFrame(D, dd).clip(-.6, .6), np.log(a[30])
if __name__ == "__main__":
    s = lambda a: a.mean() / a.std() * 252 ** .5; LV, DV, sp = forward("ESTX50"); LD, DD, sd_ = forward("DAX"); V, VP, VV = strip(707860, ppy=12); print("real VSTOXX futures against rebuilt ones, daily changes, 2010-12:", {k: {t: round(V[k]["2010":].corr(DV[t]), 2) for t in (15, 30, 45, 60, 90)} for k in (1, 2, 3, 4)}, "| sd real", (V["2010":].std() * 100).round(1).to_dict(), "rebuilt", (DV["2010":].std() * 100).round(1).to_dict())
    print("DAX against ESTX50 rebuilt", round(DV[30].corr(DD[30]), 2)); P = (("2002", "2004"), ("2005", "2006"), ("2007", "2008"), ("2009", "2010"), ("2011", "2012")); f = lambda g: f"{s(g):+.2f} [" + " ".join(f"{s(g[a:b]):+.1f}" for a, b in P) + "]"
    for nm, L, D, S0, eq in (("ESTX50", LV, DV, sp, "ESTX50"), ("DAX", LD, DD, sd_, "DAX")):
        r = R[eq].reindex(D.index); beta = lambda y: (y * r).rolling(120, min_periods=60).sum() / (r * r).rolling(120, min_periods=60).sum(); h = {t: D[t] - beta(D[t]).shift(1) * r for t in D}; slope = L[45] - S0
        print(nm, "short forward vol, gross Sharpe:", {t: f(-D[t].dropna()) for t in (30, 90)}); print("   index-hedged:", {t: f(-h[t].dropna()) for t in (30, 90)}); q = np.sign(slope).shift(1); print("   slope-timed, hedged", f((-q * h[30]).dropna()), "| slope-timed calendar 30 against 120, hedged", f((-q * (h[30] - .55 * h[120])).dropna())); print("   one day late", f((-q.shift(1) * h[30]).dropna()), "| turnover of the sign a year", round(q.diff().abs().mean() / 2 * 252, 0))
    r = R["ESTX50"]; y = V[1]; b = (y * r).rolling(120, min_periods=60).sum() / (r * r).rolling(120, min_periods=60).sum(); hh = (y - b.shift(1) * r)["2009-07":].dropna(); print("real front VSTOXX future, short, hedged, 2009-07 on:", round(s(-hh), 2), "unhedged", round(s(-y["2009-07":].dropna()), 2))
