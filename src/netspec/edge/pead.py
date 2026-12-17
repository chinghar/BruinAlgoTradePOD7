"""Earnings surprise (SUE) signals from I/B/E/S, point-in-time.

known date kd = max(actdats, anndats + 1 business day if announced at/after 16:00 or time missing, else anndats).
At month-end t a surprise is usable if kd <= t - lag business days, and it stays in the signal for `keep` months
after the month in which it became usable. Surprise = actual - last next-quarter consensus (statsum fpi 6) dated before
anndats for that fiscal quarter; scaled by the month-end price at t."""
import numpy as np
import pandas as pd
from pandas.tseries.offsets import BDay

from . import ibes


def link():
    lk = pd.read_parquet(ibes.RAW / "ibcrsphist.parquet")
    return lk[lk["score"] <= 2][["ticker", "permno", "sdate", "edate"]]


def surprises(s, a, lk):
    q = s[s["fpi"] == "6"][["ticker", "statpers", "meanest", "fpedats"]]
    a = a.dropna(subset=["value"])
    m = a.merge(q, left_on=["ticker", "pends"], right_on=["ticker", "fpedats"])
    m = m[m["statpers"] < m["anndats"]].sort_values("statpers").groupby(["ticker", "pends", "anndats"]).last().reset_index()
    m["surp"] = m["value"] - m["meanest"]
    hh = pd.to_numeric(m["anntims"].astype(str).str[:2], errors="coerce")
    after = hh.isna() | (hh >= 16)
    ad = m["anndats"] + np.where(after, 1, 0) * BDay(1) if False else m["anndats"].where(~after, m["anndats"] + BDay(1))
    m["kd"] = pd.concat([ad, m["actdats"]], axis=1).max(axis=1)
    m = m.merge(lk, on="ticker")
    m = m[(m["anndats"] >= m["sdate"]) & (m["anndats"] <= m["edate"])]
    return m[["permno", "pends", "anndats", "kd", "surp", "value"]]


def sue_wide(m, months, permnos, P, lag=1, keep=3, skip=0):
    """Wide (month x permno) SUE using surprises usable by month-end t (kd <= t - lag bdays)."""
    m = m.copy()
    usable = m["kd"] + BDay(lag)
    m["month"] = usable + pd.offsets.MonthEnd(0)
    sp = m.sort_values("kd").groupby(["permno", "month"])["surp"].last().unstack(0)
    sp = sp.reindex(index=months, columns=permnos)
    sp = sp.ffill(limit=keep - 1) if keep > 1 else sp
    if skip:
        sp = sp.shift(skip)
    return sp / P
