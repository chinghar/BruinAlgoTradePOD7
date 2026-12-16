"""v2 data layer (E13-E15, E4, E5): CRSP pull with PERMCO and VOL, daily panel, and one cache per
quarterly formation date holding the candidate pool and its residual returns.

Every dated read goes through guard.check, which refuses a range unless both ends lie in the open split.
"""
import argparse

import numpy as np
import pandas as pd

from podseven.data import apply_delisting, connect, ff12, load_factors, query

from . import ROOT, guard, load_params


def _raw(p):
    d = ROOT / p["data"]["raw"]
    d.mkdir(parents=True, exist_ok=True)
    return d


def _proc(p, split):
    d = ROOT / p["data"]["proc"] / split
    d.mkdir(parents=True, exist_ok=True)
    return d


# ---------------------------------------------------------------- pulls (E13)

def pull(db, p, split):
    """Per-year CRSP daily files and one delisting file for the open split's whole range."""
    lo, hi = guard.ranges(p)[split]
    guard.check(lo, hi, p)
    lib = p["data"]["crsp_library"]
    shrcd = ", ".join(str(int(x)) for x in p["data"]["shrcd"])
    for y in range(lo.year, hi.year + 1):
        path = _raw(p) / f"crsp_{y}.parquet"
        if path.exists():
            continue
        a, b = max(lo, pd.Timestamp(y, 1, 1)), min(hi, pd.Timestamp(y, 12, 31))
        guard.check(a, b, p)
        df = query(db, f"""
            select a.permno, a.permco, a.date, a.prc, a.ret, a.vol, a.shrout, b.shrcd, b.exchcd, b.siccd
            from {lib}.dsf a
            join {lib}.dsenames b
              on a.permno = b.permno
             and a.date between b.namedt and coalesce(b.nameendt, '9999-12-31')
            where a.date between '{a.date()}' and '{b.date()}'
              and b.shrcd in ({shrcd})""", ["date"])
        df.astype({"permno": "int32", "permco": "int32", "prc": "float64", "ret": "float64", "vol": "float64",
                   "shrout": "float64", "shrcd": "float32", "exchcd": "float32", "siccd": "float32"}).to_parquet(path)
        print(f"pulled {y}: {len(df):,} rows", flush=True)
    path = _raw(p) / f"crsp_dsedelist_{split}.parquet"
    if not path.exists():
        query(db, f"""select permno, dlstdt, dlret, dlstcd from {lib}.dsedelist
                      where dlstdt between '{lo.date()}' and '{hi.date()}'""", ["dlstdt"]).to_parquet(path)


# ---------------------------------------------------------------- panel (E15)

def load_daily(p, start, end, split):
    """Daily rows in [start, end] with delisting returns applied (v1 D2), from the v2 raw files."""
    start, end = guard.check(start, end, p)
    d = pd.concat([pd.read_parquet(_raw(p) / f"crsp_{y}.parquet") for y in range(start.year, end.year + 1)],
                  ignore_index=True)
    dl = pd.read_parquet(_raw(p) / f"crsp_dsedelist_{split}.parquet")
    dl = dl[(dl.dlstdt >= start) & (dl.dlstdt <= end)]
    d = apply_delisting(d, dl, {"delisting": {"missing_perf_dlret": p["data"]["missing_perf_dlret"]}})
    d["permco"] = d.groupby("permno").permco.ffill()
    return d[(d.date >= start) & (d.date <= end)].reset_index(drop=True)


def factors(p, start, end):
    """Daily FF5 + Mom + ST_Rev (decimals) in [start, end] (E14)."""
    start, end = guard.check(start, end, p)
    f = load_factors({"paths": {"raw": p["data"]["raw"]}}, end)
    return f[(f.index >= start) & (f.index <= end)]


def add_sector(d, ff):
    """Columns rx (excess return), mx (market excess), sx (leave-one-out VW FF12 sector excess return)."""
    d = d.sort_values(["permno", "date"]).reset_index(drop=True)
    d["sector"] = ff12(d.siccd)
    g = d.groupby("permno")
    mcap = (d.prc.abs() * d.shrout)
    d["mlag"] = mcap.groupby(d.permno).shift(1)
    ok = d.ret.notna() & d.mlag.notna() & d.exchcd.isin([1, 2, 3])
    d["wr"] = np.where(ok, d.mlag * d.ret, 0.0)
    d["wm"] = np.where(ok, d.mlag, 0.0)
    tot = d.groupby(["date", "sector"])[["wr", "wm"]].transform("sum")
    with np.errstate(divide="ignore", invalid="ignore"):
        sr = (tot.wr - d.wr) / (tot.wm - d.wm)
    rf = ff.RF.reindex(d.date).to_numpy()
    d["rx"] = d.ret - rf
    d["sx"] = np.where(np.isfinite(sr), sr, np.nan) - rf
    d["mx"] = ff["Mkt-RF"].reindex(d.date).to_numpy()
    del g
    return d.drop(columns=["wr", "wm", "mlag"])


# ---------------------------------------------------------------- formation dates and pool (E4, E5)

def formation_dates(cal, p, split):
    """Last trading day of each formation month whose following quarter overlaps the eval window."""
    s = p["splits"][split]
    cal = pd.DatetimeIndex(cal)
    me = pd.Series(cal, index=cal).groupby([cal.year, cal.month]).max()
    me = me[me.index.get_level_values(1).isin(p["pool"]["formation_months"])].to_numpy()
    me = pd.DatetimeIndex(me)
    es, ee = pd.Timestamp(s["eval_start"]), pd.Timestamp(s["eval_end"])
    first = me[me < es].max()
    return me[(me >= first) & (me < ee)]


def ols_betas(Y, S, m):
    """Per column: OLS of Y[:, i] on [1, m, S[:, i]]. Returns (a, bm, bs) arrays."""
    n = Y.shape[0]
    one = np.ones(n)
    sm, ss = m.sum(), S.sum(0)
    A = np.empty((Y.shape[1], 3, 3))
    A[:, 0, 0], A[:, 0, 1], A[:, 0, 2] = n, sm, ss
    A[:, 1, 1], A[:, 1, 2], A[:, 2, 2] = m @ m, m @ S, (S * S).sum(0)
    A[:, 1, 0], A[:, 2, 0], A[:, 2, 1] = A[:, 0, 1], A[:, 0, 2], A[:, 1, 2]
    b = np.stack([one @ Y, m @ Y, (S * Y).sum(0)], -1)
    beta = np.linalg.solve(A, b[..., None])[..., 0]
    return beta[:, 0], beta[:, 1], beta[:, 2]


def build_quarter(d, F, F_next, p):
    """Pool at F and residuals over [F-251 trading days, F_next] with formation betas (E4, E5)."""
    P = p["pool"]
    W = p["residual"]["window_days"]
    cal = np.sort(d.loc[d.prc.notna(), "date"].unique())
    iF = np.searchsorted(cal, np.datetime64(F))
    if iF >= len(cal) or cal[iF] != np.datetime64(F) or iF < W - 1:
        raise ValueError(f"formation {F.date()} lacks a full {W}-day window")
    days = cal[iF - W + 1: np.searchsorted(cal, np.datetime64(F_next), side="right")]
    win = days[:W]
    x = d[d.date.isin(days)]
    piv = lambda c: x.pivot(index="date", columns="permno", values=c).reindex(days)  # noqa: E731
    RX, SX, PRC = piv("rx"), piv("sx"), piv("prc")
    at = x[x.date == np.datetime64(F)].set_index("permno")
    dv = (x.prc.abs() * x.vol).where(x.date.isin(days[W - P["dollar_volume_days"]:W]))
    dvm = dv.groupby(x.permno).median()
    ok = (at.shrcd.isin(p["data"]["shrcd"]) & at.exchcd.isin(p["data"]["exchcd"]) & (at.prc.abs() > P["min_price"]))
    cand = at.index[ok]
    full = (RX.loc[win, cand].notna() & SX.loc[win, cand].notna()).sum() == W
    cand = full.index[full.to_numpy()]
    c = pd.DataFrame({"dv": dvm.reindex(cand), "exch": at.exchcd.reindex(cand), "permco": at.permco.reindex(cand),
                      "sector": ff12(at.siccd.reindex(cand))}, index=cand).dropna(subset=["dv"])
    keep = []
    for grp in P["exchange_groups"]:
        g = c[c.exch.isin(grp)]
        if len(g):
            keep.append(g[g.dv > np.percentile(g.dv, P["dollar_volume_pct"])])
    c = pd.concat(keep) if keep else c.iloc[:0]  # an empty pool is a valid outcome
    if P["one_per_permco"]:
        c = c.reset_index(names="permno").sort_values(["permco", "dv", "permno"], ascending=[True, False, True])
        c = c.drop_duplicates("permco").set_index("permno")
    c = c.sort_index()
    pool = c.index.to_numpy()
    Y, S = RX[pool].to_numpy(), SX[pool].to_numpy()
    m = x.groupby("date").mx.first().reindex(days).to_numpy()
    a, bm, bs = ols_betas(Y[:W], S[:W], m[:W])
    E = Y - a - bm * m[:, None] - bs * S
    return {"F": np.datetime64(F), "days": days, "n_win": W, "permno": pool.astype(np.int64),
            "sector": c.sector.to_numpy().astype(np.int16), "exch": c.exch.to_numpy().astype(np.int16),
            "dv": c.dv.to_numpy(), "resid": E.astype(np.float32), "beta_m": bm, "beta_s": bs,
            "alive": PRC[pool].notna().to_numpy()}


def build_split(p, split, add_betas=False):
    """Quarter caches and the compact daily return file used for holding returns."""
    lo, hi = guard.ranges(p)[split]
    out = _proc(p, split)
    ff = factors(p, lo, hi)
    yrs = [y for y in range(lo.year, hi.year + 1) if (_raw(p) / f"crsp_{y}.parquet").exists()]
    if not yrs or yrs != list(range(yrs[0], yrs[-1] + 1)):
        raise FileNotFoundError(f"raw CRSP years for {split} missing or not contiguous: {yrs}")
    cal_all = []
    for y in yrs:
        c = pd.read_parquet(_raw(p) / f"crsp_{y}.parquet", columns=["date", "prc"])
        cal_all.append(c.loc[c.prc.notna(), "date"].unique())
    cal = pd.DatetimeIndex(np.sort(np.concatenate(cal_all)))
    Fs = formation_dates(cal, p, split)
    ends = list(Fs[1:]) + [min(pd.Timestamp(p["splits"][split]["eval_end"]), cal.max())]
    pool_ids = set()
    cache = {}
    for F, Fn in zip(Fs, ends):
        path = out / f"q_{pd.Timestamp(F).date()}.npz"
        start = cal[cal.searchsorted(F) - p["residual"]["window_days"] - 1]
        if not path.exists():
            need = range(start.year, pd.Timestamp(Fn).year + 1)
            key = (start.year, pd.Timestamp(Fn).year)
            if cache.get("key") != key:
                cache = {"key": key, "d": add_sector(load_daily(p, pd.Timestamp(need[0], 1, 1) if need[0] > lo.year
                                                                 else lo, min(pd.Timestamp(need[-1], 12, 31), hi),
                                                                 split), ff)}
            q = build_quarter(cache["d"], pd.Timestamp(F), pd.Timestamp(Fn), p)
            np.savez_compressed(path, **q)
            print(f"quarter {pd.Timestamp(F).date()}: pool {len(q['permno'])}", flush=True)
        elif add_betas and "beta_m" not in np.load(path).files:  # add betas; every stored array must reproduce
            key = (start.year, pd.Timestamp(Fn).year)
            if cache.get("key") != key:
                need = range(start.year, pd.Timestamp(Fn).year + 1)
                cache = {"key": key, "d": add_sector(load_daily(p, pd.Timestamp(need[0], 1, 1) if need[0] > lo.year
                                                                 else lo, min(pd.Timestamp(need[-1], 12, 31), hi),
                                                                 split), ff)}
            q = build_quarter(cache["d"], pd.Timestamp(F), pd.Timestamp(Fn), p)
            old = dict(np.load(path))
            for k, v in old.items():
                assert np.array_equal(v, q[k], equal_nan=v.dtype.kind == "f"), f"{path.name}: {k} changed"
            np.savez_compressed(path, **q)
            print(f"betas added {pd.Timestamp(F).date()}", flush=True)
        pool_ids |= set(np.load(path)["permno"].tolist())
    dpath = out / "daily_ret.parquet"
    if not dpath.exists():
        parts = []
        for y in yrs:
            a, b = max(lo, pd.Timestamp(y, 1, 1)), min(hi, pd.Timestamp(y, 12, 31))
            x = load_daily(p, a, b, split)
            parts.append(x.loc[x.permno.isin(pool_ids), ["permno", "date", "prc", "ret"]])
        dd = pd.concat(parts, ignore_index=True)
        cal_rows = pd.DataFrame({"permno": -1, "date": cal, "prc": 1.0, "ret": 0.0})  # full trading calendar
        pd.concat([dd, cal_rows], ignore_index=True).to_parquet(dpath)


def load_quarters(p, split):
    lo, hi = guard.ranges(p)[split]
    guard.check(lo, hi, p)
    files = sorted((_proc(p, split)).glob("q_*.npz"))
    return [dict(np.load(f)) for f in files]


def load_daily_ret(p, split):
    lo, hi = guard.ranges(p)[split]
    guard.check(lo, hi, p)
    return pd.read_parquet(_proc(p, split) / "daily_ret.parquet")


def main(argv=None):
    ap = argparse.ArgumentParser(description="v2 DEV data: pull CRSP and build quarter caches")
    ap.add_argument("step", choices=["pull", "build", "betas"])
    a = ap.parse_args(argv)
    p = load_params()
    if a.step == "pull":
        db = connect()
        pull(db, p, "dev")
        db.close()
    else:
        build_split(p, "dev", add_betas=a.step == "betas")


if __name__ == "__main__":
    main()
