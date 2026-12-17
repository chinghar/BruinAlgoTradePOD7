"""Stock-level monthly books from the panel. All signals use data up to month-end t; book held over t+1."""
import numpy as np
import pandas as pd

from . import data, bt


def wide(p, col):
    return p.pivot(index="month", columns="permno", values=col)


def nyse_pct(p):
    """Each stock's market-cap percentile against NYSE stocks that month (0..1)."""
    out = []
    for m, g in p.groupby("month"):
        bp = np.sort(g.loc[g["exch"] == 1, "me"].dropna().values)
        out.append(pd.Series(np.searchsorted(bp, g["me"].values) / max(len(bp), 1), index=g.index))
    return pd.concat(out).reindex(p.index)


def factors_monthly():
    f = data.kf("F-F_Research_Data_Factors").join(data.kf("F-F_Momentum_Factor")).join(data.kf("F-F_ST_Reversal_Factor"))
    f = f.join(data.kf("F-F_Research_Data_5_Factors_2x3")[["RMW", "CMA"]])
    f.columns = [c.strip() for c in f.columns]
    return f


def book(S, elig, q, wts=None):
    """Long top q, short bottom q of S among eligible stocks; equal weight or by `wts`; $1 per leg."""
    S = S.where(elig)
    rk = S.rank(axis=1, pct=True)
    hi, lo = (rk > 1 - q).astype(float), (rk <= q).astype(float)
    if wts is not None:
        hi, lo = hi * wts.fillna(0), lo * wts.fillna(0)
    return (hi.div(hi.sum(1), axis=0) - lo.div(lo.sum(1), axis=0)).fillna(0.0)


def evaluate(w, R, F, bps, facs=("Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom", "ST_Rev"), recent_years=5):
    o = bt.run(w, R, bps)
    o = o[o.index > w.index[w.abs().sum(axis=1) > 0][0]]
    a, t, be = bt.alpha(o["net"], F.reindex(o.index)[list(facs)], 6)
    rec = o["net"][o.index > o.index.max() - pd.DateOffset(years=recent_years)]
    return dict(n=len(o), sr_g=bt.sharpe(o["gross"], 12), sr=bt.sharpe(o["net"], 12), ann=o["net"].mean() * 12,
                to=o["turnover"].mean(), alpha_ann=a * 12, alpha_t=t, ret5=float(rec.sum()), betas=be), o
