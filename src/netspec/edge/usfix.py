"""Split-consistent US earnings inputs (reports_heat/INTL_RULES_DRAFT.md, step 0).

ibes.actu_epsus is unadjusted, ibes.statsum_epsus is split-adjusted, so their difference leaks later splits.
Here the consensus is the unadjusted ibes.statsumu_epsus, and events with a split between consensus and announcement are dropped."""
import numpy as np
import pandas as pd

from . import ibes, pead, seal


def pull(y0=1997, y1=2024):
    seal.check(f"{y0}-01-01", f"{y1}-12-31")
    from podseven.data import connect, query
    db = connect()
    s = query(db, f"""select ticker, statpers, fpi, meanest, medest, numest, stdev, fpedats from ibes.statsumu_epsus
                       where measure='EPS' and fpi='6' and statpers between '{y0}-01-01' and '{y1}-12-31'""",
                   date_cols=["statpers", "fpedats"])
    db.close()
    s.to_parquet(ibes.RAW / f"statsumu_{y0}_{y1}.parquet")
    return s


def split_days(P, R):
    """True where |price| moved by a factor the total return does not explain (split or stock dividend of about 20%+)."""
    f = (1 + R) * P.shift(1) / P
    return ((f > 1.2) | (f < 1 / 1.2)) & f.notna()


def drop_split_events(s, a, lk, split):
    """Remove actuals whose stock split after the consensus date used by pead.surprises, up to the announcement."""
    a = a.reset_index(drop=True)
    q = s[s["fpi"] == "6"][["ticker", "statpers", "fpedats"]]
    m = a.assign(row=a.index).merge(q, left_on=["ticker", "pends"], right_on=["ticker", "fpedats"])
    m = m[m["statpers"] < m["anndats"]].sort_values("statpers").groupby("row").last().reset_index()
    m = m.merge(lk, on="ticker")
    m = m[(m["anndats"] >= m["sdate"]) & (m["anndats"] <= m["edate"]) & m["permno"].isin(split.columns)]
    c = np.vstack([np.zeros(split.shape[1]), split.cumsum().to_numpy()])
    j = split.columns.get_indexer(m["permno"])
    n = c[split.index.searchsorted(m["anndats"], "right"), j] - c[split.index.searchsorted(m["statpers"], "right"), j]
    return a.drop(index=m.loc[n > 0, "row"].unique())
