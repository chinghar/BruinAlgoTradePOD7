"""Takeover targets found as trapped particles: a kick, then a price far colder than its past and its TNIC neighbours (reports_trap/PREREG.md)."""
import numpy as np
import pandas as pd

from podseven.data import links_on
from podseven.graph import tnic_year_in_force

from . import data, heat, seal

KICK, WAIT, FRESH, COLD, BREAK, HOLD, CAP = np.log(1.10), 11, 60, 0.1, 0.4, 252, 0.05
DECIMAL = pd.Timestamp("2001-04-09")


def delist_file():
    for d in ("data/v2/raw", "data/raw"):
        f = seal.ROOT / d / "crsp_dsedelist_to2024.parquet"
        if f.exists():
            return f


def load(y0, y1):
    """Wide daily frames of common stocks: return with delisting, price, dollar volume, last day of life."""
    d = data.crsp_daily(y0, y1, ["permno", "date", "prc", "ret", "vol", "shrcd"]).drop_duplicates(["permno", "date"])
    d = d[d.shrcd.isin([10, 11])]
    d["prc"] = d.prc.abs()
    d["dv"] = d.prc * d.vol.clip(lower=0)
    R, P, V = (d.pivot(index="date", columns="permno", values=c).astype("float32") for c in ("ret", "prc", "dv"))
    x = pd.read_parquet(delist_file())
    x = x[(x.dlstcd >= 200) & x.permno.isin(R.columns) & (x.dlstdt <= R.index[-1])]
    x["dlret"] = x.dlret.where(x.dlret.notna() & (x.dlret > -1.01), np.where(x.dlstcd < 400, 0.0, -0.3))
    X = R.to_numpy(copy=True)
    last = np.where(R.notna().any(), len(R) - 1 - R.notna().to_numpy()[::-1].argmax(0), -1)
    dead = np.full(R.shape[1], len(R))
    for p, t, q in x[["permno", "dlstdt", "dlret"]].itertuples(index=False):
        j = R.columns.get_loc(p)
        i = min(max(R.index.searchsorted(t), last[j]), len(R) - 1)
        if i - last[j] <= 10:  # paid on the last trading day or the days right after it
            i = last[j]
        X[i, j] = (1 + np.nan_to_num(X[i, j])) * (1 + q) - 1
        dead[j] = i
    return dict(days=R.index, ids=R.columns.to_numpy(), r=X, p=P.ffill(limit=5).to_numpy(), dv=V.to_numpy(), dead=dead)


def signals(M):
    """Days x names booleans and the variances behind them. Everything on row i uses rows up to i only."""
    r = pd.DataFrame(np.log1p(np.clip(M["r"], -0.99, None)))
    # the delisting payment is not yet known when the last signal is formed; the stock is gone by then, so it cannot trigger an entry
    v10 = r.rolling(10, min_periods=8).var()
    ref = r.rolling(120, min_periods=80).var().shift(11)
    k = r >= KICK
    idx = pd.DataFrame(np.where(k, np.arange(len(r))[:, None], np.nan)).ffill()
    age = np.arange(len(r))[:, None] - idx.to_numpy()
    vref = ref.where(k).ffill().to_numpy()
    live = (M["p"] >= 5) & (pd.DataFrame(M["dv"]).rolling(10, min_periods=8).median().to_numpy() >= 1e6) & (((r == 0) | r.isna()).rolling(10).mean().to_numpy() <= 0.5)
    v = v10.to_numpy()
    fresh = (age >= WAIT) & (age <= FRESH) & live & (vref > 0) & (v > 0)
    return dict(v=v, vref=vref, live=live, fresh=fresh, own=fresh & (v <= COLD * vref))


def bath(M, Z):
    """For own signals: variance over the median variance of the TNIC peers that day (nan elsewhere)."""
    tnic, ccm, p = heat.load_network()
    out, pos = np.full(Z["own"].shape, np.nan), pd.Series(np.arange(len(M["ids"])), M["ids"])
    month, g2p, adj, year = None, None, None, None
    for i in np.flatnonzero(Z["own"].any(1)):
        t = M["days"][i]
        if (t.year, t.month) != month:
            month = (t.year, t.month)
            g2p = links_on(ccm, t, p)
            g2p = g2p[g2p.isin(pos.index)]
            p2g = pd.Series(g2p.index, g2p.to_numpy())
        if tnic_year_in_force(t) != year:
            year = tnic_year_in_force(t)
            adj = tnic[year].groupby("gvkey1").gvkey2.apply(np.array).to_dict() if year in tnic else {}
        ok = Z["live"][i] & (Z["v"][i] > 0)
        market = np.median(Z["v"][i][ok])
        for j in np.flatnonzero(Z["own"][i]):
            nb = adj.get(p2g.get(M["ids"][j]), [])
            q = pos[g2p.reindex(nb).dropna().astype(int)].to_numpy() if len(nb) else np.array([], int)
            q = q[ok[q] & (q != j)]
            out[i, j] = Z["v"][i, j] / (np.median(Z["v"][i][q]) if len(q) >= 3 else market)
    return out


def cold(Z, B, own, bath):
    return Z["own"] & (Z["v"] <= own * Z["vref"]) & (np.nan_to_num(B, nan=np.inf) <= bath)


def positions(M, Z, enter, trap=True):
    """Boolean holdings decided at the close of each row. trap: leave when the variance rises (or after HOLD days); else leave when the kick is older than FRESH."""
    n, m = enter.shape
    H, held, since = np.zeros((n, m), bool), np.zeros(m, bool), np.zeros(m)
    for i in range(n):
        alive = i < M["dead"]
        if trap:
            hot = ~(Z["v"][i] <= BREAK * Z["vref"][i])
            held = held & ~hot & (i - since < HOLD)
        else:
            held = held & Z["fresh"][i]
        new = enter[i] & ~held
        since[new] = i
        held = (held | new) & alive
        H[i] = held
    return H


def backtest(M, H, a, b, mult=1.0):
    """Decide at close i, trade at close i+1, earn from i+2. Monthly returns in excess of the T-bill rate."""
    days, r = M["days"], np.nan_to_num(M["r"])
    rf = data.kf("F-F_Research_Data_5_Factors_2x3_daily")["RF"].reindex(days).fillna(0).to_numpy()
    N = H.sum(1, keepdims=True)
    T = np.where(H, np.minimum(CAP, 1 / np.maximum(N, 1)), 0.0)
    w, rows = np.zeros(H.shape[1]), []
    c = mult * np.where(days < DECIMAL, 25e-4, 10e-4)
    for i in range(1, len(days)):
        g = (w * (r[i] - rf[i])).sum()
        w = w * (1 + r[i])
        w = np.where(i >= M["dead"], 0.0, w)  # paid out in cash, no trade needed
        tgt = np.where(i < M["dead"], T[i - 1], 0.0)
        dw = np.abs(tgt - w).sum()
        rows.append((days[i], g, g - c[i] * dw, dw, c[i] * dw, N[i - 1, 0], tgt.sum()))
        w = tgt
    o = pd.DataFrame(rows, columns=["date", "gross", "net", "to", "cost", "n", "inv"]).set_index("date")
    live = pd.DataFrame((M["p"] >= 5) & (M["dv"] >= 1e6), days).shift(1, fill_value=False).to_numpy()
    o["univ"] = (np.where(live, r, 0).sum(1) / np.maximum(live.sum(1), 1))[1:]
    q = o.index + pd.offsets.MonthEnd(0)
    m = o[["gross", "net", "to", "cost"]].groupby(q).sum()
    m["univ"] = np.expm1(np.log1p(o.univ).groupby(q).sum())
    m["n"], m["inv"] = o.n.groupby(q).mean(), o.inv.groupby(q).mean()
    m["entry"] = m.index - pd.offsets.MonthEnd(1)
    m.index.name = "exit"
    return m[(m.entry >= pd.Timestamp(a) - pd.Timedelta(days=1)) & (m.index <= pd.Timestamp(b))]
