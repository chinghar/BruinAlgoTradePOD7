"""Weekly stock panel (Friday-to-Friday, last trading day of each W-FRI week) from CRSP daily, one class per permco.
Columns: ret (incl. delisting), r1 (return of the week's first trading day), prc, me, dv (mean daily $vol in week), dv_prev (mean of prior 20 weeks' dv),
sic, exch. Built per year; sealed years refused by the loader."""
import numpy as np
import pandas as pd

from . import data, panel, seal

OUT = panel.OUT


def build_year(y):
    d = data.crsp_daily(y, y, cols=["permno", "permco", "date", "prc", "ret", "vol", "shrout", "shrcd", "exchcd", "siccd"])
    d = d[d["shrcd"].isin([10, 11]) & d["exchcd"].isin([1, 2, 3])].copy()
    d["prc"] = d["prc"].abs()
    d["dv"] = d["prc"] * d["vol"]
    d["week"] = d["date"].dt.to_period("W-FRI").dt.end_time.dt.normalize()
    d["lr"] = np.log1p(d["ret"])
    g = d.sort_values("date").groupby(["permno", "week"])
    return pd.DataFrame({"ret": np.expm1(g["lr"].sum(min_count=1)), "prc": g["prc"].last(), "shrout": g["shrout"].last(),
                         "permco": g["permco"].last(), "exch": g["exchcd"].last(), "sic": g["siccd"].last(),
                         "dv": g["dv"].mean(), "nd": g["ret"].count(), "r1": g["ret"].first()})


def build(seg="late", years=range(1997, 2025)):
    p = pd.concat([build_year(y) for y in years])
    # weeks spanning a year end come from two files: merge the pieces
    p["dvn"] = p["dv"] * p["nd"]
    p["lr"] = np.log1p(p["ret"])
    p["lr1"] = np.log1p(p["r1"])
    g = p.groupby(level=[0, 1], sort=False)
    p = pd.DataFrame({"ret": np.expm1(g["lr"].sum(min_count=1)), "prc": g["prc"].last(), "shrout": g["shrout"].last(),
                      "permco": g["permco"].last(), "exch": g["exch"].last(), "sic": g["sic"].last(),
                      "nd": g["nd"].sum(), "dv": g["dvn"].sum() / g["nd"].sum().replace(0, np.nan),
                      "r1": np.expm1(g["lr1"].first())})  # first trading day of the week
    d = pd.concat([pd.read_parquet(data.CRSP_DIR / f) for f in panel.DELIST[seg]]).drop_duplicates(["permno", "dlstdt"])
    miss = d["dlret"].isna() & d["dlstcd"].between(500, 599)
    d.loc[miss, "dlret"] = -0.30
    d["week"] = d["dlstdt"].dt.to_period("W-FRI").dt.end_time.dt.normalize()
    dl = d.dropna(subset=["dlret"]).groupby(["permno", "week"])["dlret"].first().reindex(p.index)
    p["ret"] = np.where(dl.notna(), (1 + p["ret"].fillna(0)) * (1 + dl) - 1, p["ret"])
    p["me"] = p["prc"] * p["shrout"]
    p = p.reset_index().sort_values("me", ascending=False).drop_duplicates(["permco", "week"]).sort_values(["week", "permno"])
    p.to_parquet(OUT / f"weekly_{seg}.parquet")
    return p


def load(seg="late"):
    p = pd.read_parquet(OUT / f"weekly_{seg}.parquet")
    return p if seal.is_open() else p[(p["week"] < seal.LO) | (p["week"] > seal.HI)]
