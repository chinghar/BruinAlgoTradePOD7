"""Pre-merger SPAC shares as a Brownian ratchet above their cash trust (reports_ratchet/PREREG.md)."""
import numpy as np
import pandas as pd

from . import data, seal

RAW = seal.ROOT / "data" / "v2" / "raw" / "spac"
ESCAPE, BROKEN, CAP, EARLY = 0.05, 0.85, 0.05, 10


def pull(y0, y1):
    from podseven.data import connect, query
    seal.check(f"{y0}-01-01", f"{y1}-12-31")
    RAW.mkdir(parents=True, exist_ok=True)
    db = connect()
    n = query(db, f"""select permno, namedt, nameendt, shrcd, siccd, naics, ticker, comnam from crsp.dsenames where permno in (select permno from crsp.dsenames group by permno having min(namedt) >= '2003-01-01')
        and namedt <= '{y1}-12-31' order by permno, namedt""", ["namedt", "nameendt"])
    n["blank"] = (n.comnam.fillna("").str.contains(r"\bACQ(?:UISITION)?S?\b") | (n.siccd == 6770) | n.naics.astype(str).str.slice(0, 6).isin(["523910", "525990", "561499"])) & n.shrcd.isin([10, 11, 12])
    ids = n.groupby("permno").first().query("blank").index
    n[n.permno.isin(ids)].to_parquet(RAW / f"names_{y1}.parquet")
    s = ",".join(str(int(i)) for i in ids)
    query(db, f"select permno, date, prc, vol, ret, bid, ask from crsp.dsf where date between '{y0}-01-01' and '{y1}-12-31' and permno in ({s})", ["date"]).to_parquet(RAW / f"dsf_{y1}.parquet")
    query(db, f"select permno, dlstdt, dlret, dlstcd from crsp.dsedelist where permno in ({s}) and dlstdt <= '{y1}-12-31' and dlstcd >= 200", ["dlstdt"]).to_parquet(RAW / f"delist_{y1}.parquet")
    db.close()


def load(y1):
    """Days x names for identified SPACs: midpoint, midpoint return, half-spread, dollar volume, wall, spell flags."""
    n, d, x = (pd.read_parquet(RAW / f"{k}_{y1}.parquet") for k in ("names", "dsf", "delist"))
    d = d.drop_duplicates(["permno", "date"])
    p = d.prc.abs()
    ok = (d.bid > 0) & (d.ask >= d.bid) & ((d.ask - d.bid) < 0.1 * p) & (((d.ask + d.bid) / 2 / p - 1).abs() < 0.05)
    d["mid"], d["hs"] = np.where(ok, (d.bid + d.ask) / 2, p), np.where(ok, (d.ask - d.bid) / (d.ask + d.bid), np.nan)
    d["dv"], d["adj"] = p * d.vol.clip(lower=0), d.mid / p
    W = {k: d.pivot(index="date", columns="permno", values=k) for k in ("mid", "hs", "dv", "ret", "adj")}
    days = W["mid"].index
    rf = data.kf("F-F_Research_Data_5_Factors_2x3_daily")["RF"].reindex(days).fillna(0)
    R = ((1 + W["ret"]) * W["adj"] / W["adj"].shift(1).fillna(1.0) - 1).to_numpy()
    n = n.sort_values(["permno", "namedt"])
    first_bad = n[~n.blank | (n.comnam != n.groupby("permno").comnam.transform("first"))].groupby("permno").namedt.min()
    x = x.set_index("permno")
    out, cols = [], []
    for j, k in enumerate(W["mid"].columns):
        m = W["mid"][k].to_numpy()
        i = np.flatnonzero(np.isfinite(m))
        if len(i) < 40:
            continue
        a, h = i[0], m[i[:20]]
        u, new = np.median(h), days[a].year >= 2010
        U = next((c for c in ((10,) if new else (6, 8, 10)) if 0.88 <= u / c <= 1.06), None)
        if U is None or np.diff(np.log(h)).std() >= 0.01:
            continue
        end = i[-1]
        merger = k in first_bad.index and first_bad[k] <= days[end]
        if merger:
            end = max(days.searchsorted(first_bad[k]) - 1, a)
        r = R[:, j].copy()
        if not merger and k in x.index:
            q = x.dlret[k] if np.isfinite(x.dlret[k]) else (0.0 if x.dlstcd[k] < 500 else -0.3)
            r[end] = (1 + np.nan_to_num(r[end])) * (1 + q) - 1
        gone = merger or k in x.index
        # deals paid out as a CRSP merger delisting count as mergers too; liquidations (400s) are held to the payout
        early = merger or (k in x.index and x.dlstcd[k] < 400)
        g = (1 + (0.79 if new else 0.65) * rf.to_numpy())
        g[:a + 1] = 1.0
        wall = (10.0 if new else 0.97 * U) * np.cumprod(g)
        out.append(dict(mid=m, r=r, hs=W["hs"][k].to_numpy(), dv=W["dv"][k].to_numpy(), wall=wall, a=a, end=end if gone else len(days), last=end - EARLY if early else (end if gone else len(days))))
        cols.append(k)
    Z = {k: np.column_stack([o[k] for o in out]) for k in ("mid", "r", "hs", "dv", "wall")}
    Z["mid"], Z["hs"] = pd.DataFrame(Z["mid"]).ffill(limit=5).to_numpy(), pd.DataFrame(Z["hs"]).ffill(limit=5).fillna(0.005).to_numpy()
    return dict(Z, days=days, ids=np.array(cols), rf=rf.to_numpy(), a=np.array([o["a"] for o in out]), end=np.array([o["end"] for o in out]), last=np.array([o["last"] for o in out]))


def holdings(M, ratchet=True):
    """Decision at the close of each day from that day's data. The planned exit before a merger uses its public closing date."""
    n, m = M["mid"].shape
    dv = pd.DataFrame(M["dv"]).fillna(0).rolling(20, min_periods=15).median().to_numpy()
    H, held, broken = np.zeros((n, m), bool), np.zeros(m, bool), np.zeros(m, bool)
    for i in range(n):
        up = (i >= M["a"] + 20) & (i + 1 < M["last"])
        gap = np.log(M["mid"][i] / M["wall"][i])
        broken |= (i >= M["a"]) & (gap < np.log(BROKEN))
        up &= ~broken
        enter = up & (dv[i] >= 250e3) & np.isfinite(gap)
        if ratchet:
            enter &= gap < -2 * (M["hs"][i] + 5e-4)
            held &= ~(gap > ESCAPE)
        held = (held | enter) & up
        H[i] = held
    return H


def backtest(M, H, a, b, mult=1.0):
    """Decide at close i, trade at close i+1, earn from i+2. Monthly returns in excess of T-bills; also the daily net series."""
    days, r, w, rows = M["days"], np.nan_to_num(M["r"]), np.zeros(H.shape[1]), []
    c = mult * (M["hs"] + 5e-4)
    T = np.where(H, np.minimum(CAP, 1 / np.maximum(H.sum(1, keepdims=True), 1)), 0.0)
    for i in range(1, len(days)):
        g = (w * (r[i] - M["rf"][i])).sum()
        w = np.where(i >= M["end"], 0.0, w * (1 + r[i]))
        # trade only entries, exits and drifts beyond a fifth of the target
        tgt = T[i - 1] * (i < M["end"])
        tgt = np.where((np.abs(tgt - w) < 0.2 * tgt) & (tgt > 0), w, tgt)
        dw = np.abs(tgt - w)
        rows.append((days[i], g, g - (dw * c[i]).sum(), dw.sum(), (dw * c[i]).sum(), (tgt > 0).sum(), tgt.sum()))
        w = tgt
    o = pd.DataFrame(rows, columns=["date", "gross", "net", "to", "cost", "n", "inv"]).set_index("date")
    o = o[(o.index >= pd.Timestamp(a)) & (o.index <= pd.Timestamp(b))]
    q = o.index + pd.offsets.MonthEnd(0)
    m = o[["gross", "net", "to", "cost"]].groupby(q).sum().assign(n=o.n.groupby(q).mean(), inv=o.inv.groupby(q).mean(), univ=0.0)
    m["entry"] = m.index - pd.offsets.MonthEnd(1)
    m.index.name = "exit"
    return m


def lo_sharpe(x, q=12, lags=6):
    """Annual Sharpe ratio corrected for autocorrelation of monthly returns (Lo 2002)."""
    x = pd.Series(x)
    s = q + 2 * sum((q - k) * x.autocorr(k) for k in range(1, lags + 1))
    return x.mean() / x.std() * q / np.sqrt(max(s, 1e-9))
