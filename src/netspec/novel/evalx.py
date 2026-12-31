"""Daily evaluation of a weight frame W (decided at close t with data <= t).

Execution at the close of t+lag (lag=1: next day's close, rule 5); held to the following close. 10 bps one-way.
Alpha: net daily return on FF5 + Mom + ST_Rev, Newey-West 10 lags."""
import numpy as np
import pandas as pd

from ..edge import bt

FACS = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom", "ST_Rev"]


def norm_gross(W, g=2.0):
    s = W.abs().sum(1).replace(0, np.nan)
    return W.div(s, axis=0).mul(g).fillna(0.0)


def run(W, R, F, lag=1, bps=10.0, start=None):
    Wl = W.shift(lag).fillna(0.0)
    o = bt.run(Wl, R.reindex(columns=W.columns).fillna(0.0), bps)
    first = Wl.index[Wl.abs().sum(1) > 0]
    if len(first) == 0:
        return dict(n=0), o
    o = o[o.index > (start or first[0])]
    a, t, be = bt.alpha(o["net"], F.reindex(o.index)[FACS], 10)
    rec = o["net"][o.index > o.index.max() - pd.DateOffset(years=5)]
    return dict(n=len(o), sr_g=bt.sharpe(o["gross"], 252), sr=bt.sharpe(o["net"], 252), ann=o["net"].mean() * 252,
                to=o["turnover"].mean(), alpha_ann=a * 252, alpha_t=t, ret5=float(rec.sum()),
                active=float((Wl.abs().sum(1) > 0).mean())), o


def summary(W, R, F, label, lags=(1, 2)):
    res = {}
    for L in lags:
        s, o = run(W, R, F, lag=L)
        res[f"lag{L}"] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()}
    print(label, res)
    return res
