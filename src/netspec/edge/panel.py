"""Monthly stock panel from CRSP daily (common stocks, NYSE/AMEX/NASDAQ), one share class per company.

Columns per (permno, month end): ret (with delisting return; missing performance delistings = -30%),
me (month-end market cap, $000), prc, dvol (mean daily $ volume), maxret, minret, vold (daily sd),
illiq (Amihud, mean |r|/$vol x 1e6), turn (mean daily volume/shares), nd (days), exch, sic,
r5 (last 5 trading days' return), zero (share of zero-return days). Sealed years are refused by the loader."""
import numpy as np
import pandas as pd

from . import data, seal

OUT = seal.ROOT / "data" / "v2" / "edge"
DELIST = {"late": ["crsp_dsedelist_dev.parquet", "crsp_dsedelist_val.parquet"], "sealed": ["crsp_dsedelist_holdout.parquet"]}


def _delist(seg):
    d = pd.concat([pd.read_parquet(data.CRSP_DIR / f) for f in DELIST[seg]]).drop_duplicates(["permno", "dlstdt"])
    miss = d["dlret"].isna() & d["dlstcd"].between(500, 599)
    d.loc[miss, "dlret"] = -0.30
    d["month"] = d["dlstdt"] + pd.offsets.MonthEnd(0)
    return d.dropna(subset=["dlret"]).groupby(["permno", "month"])["dlret"].first()


def build_year(y):
    d = data.crsp_daily(y, y)
    d = d[d["shrcd"].isin([10, 11]) & d["exchcd"].isin([1, 2, 3])].copy()
    d["prc"] = d["prc"].abs()
    d["dv"] = d["prc"] * d["vol"]
    d["month"] = d["date"] + pd.offsets.MonthEnd(0)
    d = d.sort_values(["permno", "date"])
    d["lr"] = np.log1p(d["ret"])
    g = d.groupby(["permno", "month"])
    out = pd.DataFrame({
        "ret": np.expm1(g["lr"].sum(min_count=1)),
        "prc": g["prc"].last(), "shrout": g["shrout"].last(), "permco": g["permco"].last(),
        "exch": g["exchcd"].last(), "sic": g["siccd"].last(),
        "dvol": g["dv"].mean(), "maxret": g["ret"].max(), "minret": g["ret"].min(), "vold": g["ret"].std(),
        "turn": (d["vol"] / d["shrout"].replace(0, np.nan) / 1e3).groupby([d["permno"], d["month"]]).mean(),
        "illiq": (d["ret"].abs() / d["dv"].replace(0, np.nan) * 1e6).groupby([d["permno"], d["month"]]).mean(),
        "nd": g["ret"].count(), "zero": (d["ret"] == 0).groupby([d["permno"], d["month"]]).mean(),
        "r5": np.expm1(d.groupby(["permno", "month"])["lr"].apply(lambda s: s.iloc[-5:].sum())),
    })
    out["me"] = out["prc"] * out["shrout"]
    return out


def build(seg="late", years=range(1997, 2025)):
    p = pd.concat([build_year(y) for y in years])
    dl = _delist(seg).reindex(p.index)
    p["ret"] = np.where(dl.notna(), (1 + p["ret"].fillna(0)) * (1 + dl) - 1, p["ret"])
    # one share class per company: keep the largest market cap permno of each permco each month
    p = p.reset_index()
    p = p.sort_values("me", ascending=False).drop_duplicates(["permco", "month"]).sort_values(["month", "permno"])
    p.to_parquet(OUT / f"panel_{seg}.parquet")
    return p


def load(seg="late"):
    p = pd.read_parquet(OUT / f"panel_{seg}.parquet")
    return p if seal.is_open() else p[(p["month"] < seal.LO) | (p["month"] > seal.HI)]
