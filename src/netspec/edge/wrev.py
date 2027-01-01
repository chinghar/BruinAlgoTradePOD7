"""Weekly industry-adjusted reversal on low-volume moves, gated by market volatility (E07/E08 family).
All inputs at week t use data through that week's last close; the book is held over week t+1."""
import numpy as np
import pandas as pd

from . import data, stocks


def frames(p):
    p = p.copy()
    p["sic2"] = (p["sic"] // 100).astype("Int64")
    W = {c: p.pivot(index="week", columns="permno", values=c) for c in ["ret", "r1", "prc", "me", "dv", "sic2", "exch"]}
    return W


def nyse_pct(W):
    me, ex = W["me"], W["exch"]
    out = pd.DataFrame(np.nan, index=me.index, columns=me.columns)
    for t in me.index:
        bp = np.sort(me.loc[t][ex.loc[t] == 1].dropna().values)
        row = me.loc[t]
        ok = row.notna()
        out.loc[t, ok[ok].index] = np.searchsorted(bp, row[ok].values) / max(len(bp), 1)
    return out


def universe(W, kind, pct=None):
    R, prc, me = W["ret"], W["prc"], W["me"]
    base = (prc >= 5) & R.notna()
    if kind == "crsp30":
        return base & me.ge(me.quantile(0.3, axis=1), axis=0)
    if kind == "nyse20":
        return base & (pct >= 0.2)
    if kind == "top1000":
        return base & (me.where(base).rank(axis=1, ascending=False) <= 1000)
    if kind == "top500":
        return base & (me.where(base).rank(axis=1, ascending=False) <= 500)
    raise ValueError(kind)


def signal(W, elig, lowvol=True, abv_cut=1.0, abv_win=20):
    R = W["ret"].where(elig)
    s = W["sic2"]
    long_ = R.stack().rename("r").to_frame().join(s.stack().rename("s"))
    ind = long_.groupby([long_.index.get_level_values(0), "s"])["r"].transform("mean")
    resid = (long_["r"] - ind).unstack().reindex(columns=R.columns)
    S = -resid
    if lowvol:
        abv = W["dv"] / W["dv"].shift(1).rolling(abv_win, min_periods=abv_win // 2).mean()
        S = S.where(abv < abv_cut)
    return S


def market_rv_ratio(index, win=21, base=52):
    d = data.kf("F-F_Research_Data_Factors_daily")
    d = d[d.index >= index.min() - pd.Timedelta(days=60)]
    rv = (d["Mkt-RF"] ** 2).rolling(win).mean().resample("W-FRI").last()
    rv.index = rv.index.normalize()
    return (rv / rv.expanding(base).median()).reindex(index)


def weekly_factors():
    f = (data.kf("F-F_Research_Data_Factors_daily").join(data.kf("F-F_Research_Data_5_Factors_2x3_daily")[["RMW", "CMA"]])
         .join(data.kf("F-F_Momentum_Factor_daily")).join(data.kf("F-F_ST_Reversal_Factor_daily")))
    f.columns = [c.strip() for c in f.columns]
    fw = (1 + f).resample("W-FRI").prod() - 1
    fw.index = fw.index.normalize()
    return fw


def skip_returns(W):
    """Week return from the close of its first trading day to its last close (enter one day late)."""
    return (1 + W["ret"]) / (1 + W["r1"].fillna(0)) - 1
