"""Peer gaps in the ETF network (reports_etf/PREREG.md). Forecasts and book are shared with coins.py."""
import numpy as np
import pandas as pd

from . import data, perp, seal

RAW = seal.ROOT / "data" / "v2" / "raw" / "etf"
WIN = [(0, 1), (1, 5), (5, 21), (21, 63), (63, 252)]
FULL = [f"gap{b}" for _, b in WIN] + [f"wave{b}" for _, b in WIN]
OWN = [f"own{b}" for _, b in WIN]
BAD = r"ULTRA|SHORT\b|BEAR|BULL|INVERSE|LEVERAG|[23]X|VIX|VOLATILITY|DAILY|\bETN|RYDEX INV"


def pull(y0, y1):
    from podseven.data import connect, query
    seal.check(f"{y0}-01-01", f"{y1}-12-31")
    RAW.mkdir(parents=True, exist_ok=True)
    db = connect()
    n = query(db, f"select permno, namedt, nameendt, ticker, comnam from crsp.dsenames where shrcd = 73 and nameendt >= '{y0}-01-01' and namedt <= '{y1}-12-31'", ["namedt", "nameendt"])
    n.to_parquet(RAW / f"names_{y0}_{y1}.parquet")
    query(db, f"""select permno, date, prc, openprc, bid, ask, vol, ret from crsp.dsf where date between '{y0}-01-01' and '{y1}-12-31'
        and permno in (select distinct permno from crsp.dsenames where shrcd = 73 and nameendt >= '{y0}-01-01' and namedt <= '{y1}-12-31')""", ["date"]).to_parquet(RAW / f"dsf_{y0}_{y1}.parquet")
    db.close()


def load(y0, y1):
    n, d = pd.read_parquet(RAW / f"names_{y0}_{y1}.parquet"), pd.read_parquet(RAW / f"dsf_{y0}_{y1}.parquet").drop_duplicates(["permno", "date"])
    bad = n[n.comnam.fillna("").str.upper().str.contains(BAD, regex=True)].permno.unique()
    d = d[~d.permno.isin(bad) & d.permno.isin(n.permno)].sort_values(["permno", "date"])
    p = d.prc.abs()
    ok = (d.bid > 0) & (d.ask >= d.bid) & ((d.ask - d.bid) / (d.ask + d.bid) < .02)
    k = ((d.bid + d.ask) / 2 / p).where(ok, 1.0)
    d["r"] = np.log1p((1 + d.ret) * k / k.groupby(d.permno).shift() - 1)
    d["hs"], d["dv"], d["px"] = ((d.ask - d.bid) / (d.ask + d.bid)).where(ok), p * d.vol, p
    q = (d.openprc.abs() / p).where(d.openprc.abs() > 0)
    q = q.where((q - 1).abs() < .25)
    d["oo"] = (1 + d.ret) * q / q.groupby(d.permno).shift() - 1  # opening to opening, dividends included
    return {c: d.pivot(index="date", columns="permno", values=c) for c in ("r", "hs", "dv", "px", "oo")}


def panel(W):
    r, ix = W["r"], W["r"].index
    med = lambda z: z.rolling(60, min_periods=55).median()
    dv, hs, vol = med(W["dv"]), med(W["hs"]), r.rolling(60, min_periods=60).std()
    ok = r.notna() & (r.notna().rolling(252).sum() >= 250) & (dv >= 1e7) & (hs <= 1e-3) & (W["px"] >= 5) & (vol > .02 / 252 ** .5)
    cr = r.fillna(0).cumsum()
    rows, risk = [], {}
    for i in range(252, len(ix)):
        c = np.flatnonzero(ok.iloc[i].to_numpy())
        if len(c) < 15:
            continue
        s, R = vol.iloc[i, c].to_numpy(), r.iloc[i - 59:i + 1, c].to_numpy()
        N = perp.network(pd.DataFrame(R), 10, 55)
        d = {"t": ix[i], "coin": r.columns[c], "s": s, "dv": dv.iloc[i, c].to_numpy(), "cost": 2 * hs.iloc[i, c].to_numpy() + 1e-4, "paid": 0.0}
        for a, b in WIN:
            z = np.clip((cr.iloc[i - a, c].to_numpy() - cr.iloc[i - b, c].to_numpy()) / (s * (b - a) ** .5), -3, 3)
            d[f"own{b}"], d[f"gap{b}"], d[f"wave{b}"] = z - z.mean(), z - N @ z, N @ z - z.mean()
        d = pd.DataFrame(d)
        if i + 2 < len(ix):
            x = W["oo"].iloc[i + 2, c].fillna(np.expm1(r.iloc[i + 2, c])).to_numpy(float)
            d["ret"], d["dead"] = np.nan_to_num(x), ~np.isfinite(x)
        rows.append(d)
        Z = (R - R.mean(0)) / R.std(0)
        lam, V = np.linalg.eigh(Z.T @ Z / len(Z))
        A = V[:, -3:] * np.sqrt(lam[-3:])
        psi = np.clip(1 - (A ** 2).sum(1), .1, None)
        risk[ix[i]] = A / np.sqrt(psi)[:, None], s * np.sqrt(psi)
    P = pd.concat(rows, ignore_index=True)
    y = P.ret / P.s
    P["y"] = (y - y.groupby(P.t).transform("mean")).clip(-5, 5)
    return P, risk


def factors(P):
    k = data.kf("F-F_Research_Data_5_Factors_2x3_daily").join(data.kf("F-F_Momentum_Factor_daily")).join(data.kf("F-F_ST_Reversal_Factor_daily"))
    k = k.drop(columns="RF").fillna(0.0).rename(columns=str.strip)
    k["ETFS"] = P.groupby("t").ret.mean()
    k = k[k.index >= P.t.min()].fillna(0.0)
    return k.groupby(k.index + pd.offsets.MonthEnd(0)).sum()
