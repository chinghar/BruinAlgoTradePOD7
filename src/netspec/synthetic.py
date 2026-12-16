"""Seeded synthetic market for v2 tests: planted residual networks, optional mean-reverting signal.

make_market returns a daily frame shaped like data.load_daily's output and a daily factor frame
shaped like podseven.data.load_factors' output. Synthetic numbers say nothing about real markets.
"""
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from podseven.synthetic import FACTOR_COLS, SECTOR_SIC, _french_csv

from . import data as nd


def make_market(seed=0, n=200, start="2001-01-01", end="2004-12-31", n_groups=8, gsize=6, signal=True,
                kappa=0.15, sx=0.01, sg=0.014, se=0.008, dual_class=True):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(start, end)
    D = len(days)
    sec = rng.integers(0, len(SECTOR_SIC), n)
    grp = np.full(n, -1)
    for k in range(n_groups):
        mem = np.arange(k * gsize, (k + 1) * gsize)
        grp[mem] = k
        sec[mem] = k % len(SECTOR_SIC)  # a planted network sits inside one sector
    F = pd.DataFrame(rng.normal(0, 0.004, (D, len(FACTOR_COLS))), index=days, columns=FACTOR_COLS)
    F["Mkt-RF"] = rng.normal(3e-4, 0.01, D)
    F["RF"] = 1e-4
    sf = rng.normal(0, 0.006, (D, len(SECTOR_SIC)))
    gf = rng.normal(0, sg, (D, max(n_groups, 1)))
    bm, bs = rng.uniform(0.7, 1.3, n), rng.uniform(0.3, 1.0, n)
    r = (F["RF"].to_numpy()[:, None] + bm * F["Mkt-RF"].to_numpy()[:, None] + bs * sf[:, sec]
         + rng.normal(0, se, (D, n)))
    ing = grp >= 0
    r[:, ing] += gf[:, grp[ing]]
    if signal:  # OU deviation per member; its daily change is a mean-reverting relative move
        x = np.zeros((D, n))
        eta = rng.normal(0, sx, (D, n))
        for t in range(1, D):
            x[t] = (1 - kappa) * x[t - 1] + eta[t]
        r[:, ing] += np.diff(x, axis=0, prepend=0)[:, ing]
    permco = np.arange(n) + 50000
    if dual_class:  # stock n-1 is a second share class of stock n-2: same PERMCO, near-identical returns
        r[:, n - 1] = r[:, n - 2] + rng.normal(0, 0.001, D)
        permco[n - 1] = permco[n - 2]
    prc = rng.uniform(20, 60, n) * np.exp(np.cumsum(np.log1p(r), 0))
    vol = np.exp(rng.normal(np.log(2e5), 0.3, (D, n))) * np.where(ing, 5.0, rng.uniform(0.2, 3.0, n))
    if dual_class:
        vol[:, n - 1] = vol[:, n - 2] * 0.3
    dd, ii = np.meshgrid(np.arange(D), np.arange(n), indexing="ij")
    daily = pd.DataFrame({"permno": (10000 + ii).ravel().astype("int32"), "permco": permco[ii].ravel().astype("int32"),
                          "date": days[dd.ravel()], "prc": prc.ravel(), "ret": r.ravel(), "vol": vol.ravel(),
                          "shrout": np.where(ing, 1e3, 2e4)[ii].ravel(), "shrcd": 10.0, "exchcd": rng.choice([1.0, 3.0], n)[ii].ravel(),
                          "siccd": np.asarray(SECTOR_SIC, float)[sec][ii].ravel()})
    return {"daily": daily.sort_values(["permno", "date"], ignore_index=True), "factors": F,
            "truth": {"group": grp, "sector": sec}}


def write_raw(mkt, raw):
    """Write the market as the v2 raw files (per-year CRSP parquet, delistings, Ken French zips)."""
    raw = Path(raw)
    raw.mkdir(parents=True, exist_ok=True)
    d = mkt["daily"]
    for y in sorted(d.date.dt.year.unique()):
        d[d.date.dt.year == y].reset_index(drop=True).to_parquet(raw / f"crsp_{y}.parquet")
    pd.DataFrame({"permno": pd.Series(dtype="int32"), "dlstdt": pd.Series(dtype="datetime64[ns]"),
                  "dlret": pd.Series(dtype=float), "dlstcd": pd.Series(dtype=float)})\
        .to_parquet(raw / "crsp_dsedelist_holdout.parquet")
    f = mkt["factors"]
    for fname, cols in [("F-F_Research_Data_5_Factors_2x3_daily_CSV.zip", ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF"]),
                        ("F-F_Momentum_Factor_daily_CSV.zip", ["Mom"]),
                        ("F-F_ST_Reversal_Factor_daily_CSV.zip", ["ST_Rev"])]:
        with zipfile.ZipFile(raw / fname, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr(fname.replace("_CSV.zip", ".CSV"), _french_csv(f[cols], fname))


def quarters(mkt, p, F_list=None):
    """Quarter caches built from the synthetic market with the real data-layer functions."""
    d = nd.add_sector(mkt["daily"], mkt["factors"])
    cal = pd.DatetimeIndex(np.sort(d.loc[d.prc.notna(), "date"].unique()))
    if F_list is None:
        me = pd.Series(cal, index=cal).groupby([cal.year, cal.month]).max()
        me = pd.DatetimeIndex(me[me.index.get_level_values(1).isin(p["pool"]["formation_months"])].to_numpy())
        F_list = me[cal.searchsorted(me) >= p["residual"]["window_days"] - 1]
    ends = list(F_list[1:]) + [cal.max()]
    return [nd.build_quarter(d, F, Fn, p) for F, Fn in zip(F_list, ends)], d


def daily_ret(mkt):
    return mkt["daily"][["permno", "date", "prc", "ret"]]
