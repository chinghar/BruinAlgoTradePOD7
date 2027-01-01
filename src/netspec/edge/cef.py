"""Closed-end funds as damped oscillators tethered to NAV (reports_cef/PREREG.md)."""
import numpy as np
import pandas as pd

from . import bt, data, seal

RAW = seal.ROOT / "data" / "v2" / "raw" / "cef"
SH = "(14, 15, 44, 45)"
FAC = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom", "ST_Rev"]
FORCES = ["inertia", "nav", "rest", "peer"]
DELAY, K = 3, 10


def pull():
    from podseven.data import connect, query
    seal.check("1997-01-01", "2024-12-31")
    RAW.mkdir(parents=True, exist_ok=True)
    db = connect()
    ids = f"select distinct permno from crsp.dsenames where shrcd in {SH}"
    q = {"names": (f"select permno, namedt, nameendt, shrcd, ticker, comnam from crsp.dsenames where shrcd in {SH}", ["namedt", "nameendt"]),
         "delist": (f"select permno, dlstdt, dlret, dlstcd from crsp.dsedelist where permno in ({ids}) and dlstdt between '1997-01-01' and '2024-12-31'", ["dlstdt"]),
         "link": (f"select gvkey, liid iid, lpermno permno, linktype, linkdt, linkenddt from crsp.ccmxpf_lnkhist where lpermno in ({ids}) and linktype in ('LC','LU','LS','LX','LD','LN')", ["linkdt", "linkenddt"]),
         "nav": (f"select gvkey, iid, datadate, prccm, navm from comp.secm where navm > 0 and datadate between '1997-01-01' and '2024-12-31'", ["datadate"])}
    for k, (sql, dc) in q.items():
        query(db, sql, dc).to_parquet(RAW / f"{k}.parquet")
    for y in range(1997, 2025):
        query(db, f"select permno, date, prc, vol, ret, bid, ask from crsp.dsf where date between '{y}-01-01' and '{y}-12-31' and permno in ({ids})",
              ["date"]).to_parquet(RAW / f"dsf_{y}.parquet")
    db.close()


def pull_recent():
    """2025 from CRSP v2, 2026 from Compustat daily, saved beside the older files as *_x and dsf_2025/2026."""
    from podseven.data import connect, query
    db = connect()
    n = query(db, "select permno, namedt, nameenddt nameendt, ticker, issuernm comnam from crsp.stocknames_v2 where securitysubtype = 'CEF' and nameenddt >= '2025-01-01'", ["namedt", "nameendt"])
    n["nameendt"] = n.nameendt.where(n.nameendt < "2025-12-31", pd.Timestamp("2026-12-31"))
    n["namedt"] = n.namedt.clip(lower=pd.Timestamp("2025-01-01"))
    ids = ",".join(str(int(x)) for x in n.permno.unique())
    d = query(db, f"select permno, dlycaldt date, dlyprc prc, dlyvol vol, dlyret ret, dlybid bid, dlyask ask, dlydelflg from crsp.dsf_v2 where dlycaldt between '2025-01-01' and '2025-12-31' and permno in ({ids})", ["date"])
    x = d[d.dlydelflg == "Y"]
    pd.DataFrame({"permno": x.permno, "dlstdt": x.date, "dlret": x.ret, "dlstcd": 500}).to_parquet(RAW / "delist_x.parquet")
    d[d.dlydelflg != "Y"].drop(columns="dlydelflg").to_parquet(RAW / "dsf_2025.parquet")
    lk = query(db, f"select gvkey, liid iid, lpermno permno, linktype, linkdt, linkenddt from crsp.ccmxpf_lnkhist where lpermno in ({ids}) and linktype in ('LC','LU','LS','LX','LD','LN')", ["linkdt", "linkenddt"])
    old = pd.read_parquet(RAW / "link.parquet")
    lk[~lk.permno.isin(old.permno)].to_parquet(RAW / "link_x.parquet")
    query(db, "select gvkey, iid, datadate, prccm, navm from comp.secm where navm > 0 and datadate between '2025-01-01' and '2026-12-31'", ["datadate"]).to_parquet(RAW / "nav_x.parquet")
    g = lk[lk.linkenddt.isna() | (lk.linkenddt >= "2025-01-01")][["gvkey", "iid", "permno"]].drop_duplicates(["gvkey", "iid"])
    gv = ",".join(f"'{v}'" for v in g.gvkey.unique())
    c = query(db, f"select gvkey, iid, datadate date, prccd, ajexdi, trfd, cshtrd vol from comp.secd where gvkey in ({gv}) and datadate between '2025-01-01' and '2026-12-31'", ["date"])
    db.close()
    c = c.merge(g, on=["gvkey", "iid"]).drop_duplicates(["permno", "date"]).sort_values(["permno", "date"])
    c["tri"] = c.prccd / c.ajexdi * c.trfd.fillna(1.0)
    c["ret"] = c.tri / c.groupby("permno").tri.shift(1) - 1
    c = c.rename(columns={"prccd": "prc"}).assign(bid=np.nan, ask=np.nan)[["permno", "date", "prc", "vol", "ret", "bid", "ask"]]
    c.to_parquet(RAW / "comp_check.parquet")
    c[c.date >= "2026-01-01"].to_parquet(RAW / "dsf_2026.parquet")
    n.to_parquet(RAW / "names_x.parquet")


def _read(k, end):
    d = pd.read_parquet(RAW / f"{k}.parquet")
    return pd.concat([d, pd.read_parquet(RAW / f"{k}_x.parquet")], ignore_index=True) if pd.Timestamp(end) > pd.Timestamp("2024-12-31") else d


def daily(end):
    """Daily wide frames up to `end`: midpoint, midpoint total return (with delisting), half-spread, dollar volume. Closed-end fund days only."""
    y1 = pd.Timestamp(end).year
    d = pd.concat([pd.read_parquet(RAW / f"dsf_{y}.parquet") for y in range(1997, y1 + 1)])
    d = d[d.date <= end].drop_duplicates(["permno", "date"])
    n = _read("names", end)
    m = d[["permno", "date"]].merge(n[["permno", "namedt", "nameendt"]], on="permno")
    m = m[(m.date >= m.namedt) & (m.date <= m.nameendt)].drop_duplicates(["permno", "date"])
    d = d.merge(m[["permno", "date"]], on=["permno", "date"])
    p = d.prc.abs()
    q = (d.bid > 0) & (d.ask >= d.bid) & ((d.ask - d.bid) < 0.2 * p) & (((d.ask + d.bid) / 2 / p - 1).abs() < 0.1)
    d["mid"] = np.where(q, (d.bid + d.ask) / 2, p)
    d["hs"] = np.where(q, (d.ask - d.bid) / 2 / d.mid, np.nan)
    d["dv"], d["adj"] = p * d.vol.clip(lower=0), d.mid / p
    W = {c: d.pivot(index="date", columns="permno", values=c) for c in ("mid", "hs", "dv", "ret", "adj")}
    r = (1 + W["ret"]) * W["adj"] / W["adj"].shift(1).fillna(1.0) - 1
    dl = _read("delist", end)
    dl = dl[(dl.dlstcd >= 200) & (dl.dlstdt <= end) & dl.permno.isin(r.columns)]
    dl["dlret"] = dl.dlret.fillna(0.0)  # fund liquidations and mergers pay out near NAV
    for perm, t, x in dl[["permno", "dlstdt", "dlret"]].itertuples(index=False):
        i, j = min(r.index.searchsorted(t), len(r) - 1), r.columns.get_loc(perm)
        r.iat[i, j] = (1 + np.nan_to_num(r.iat[i, j])) * (1 + x) - 1
    if pd.Timestamp(end).year > 2025:  # no quotes in Compustat: each fund keeps its median 2025 half-spread
        h = W["hs"].copy()
        h.loc["2026"] = np.broadcast_to(h.loc["2025"].median().to_numpy(), h.loc["2026"].shape)
        W["hs"] = h
    W["r"] = r
    return W


def discounts(W, end):
    """Month-end x = log(mid / NAV) and NAV, wide, where Compustat and CRSP prices agree within 2%."""
    nav = _read("nav", end)
    lk = _read("link", end)
    lk["linkenddt"] = lk.linkenddt.fillna(pd.Timestamp("2100-01-01"))
    n = nav[nav.datadate <= end].merge(lk, on=["gvkey", "iid"])
    n = n[(n.datadate >= n.linkdt) & (n.datadate <= n.linkenddt)]
    n["permno"], n["m"] = n.permno.astype(int), n.datadate + pd.offsets.MonthEnd(0)
    me = W["mid"].groupby(W["mid"].index + pd.offsets.MonthEnd(0)).last()  # last quote of the month
    px = (W["mid"] / W["adj"]).groupby(W["mid"].index + pd.offsets.MonthEnd(0)).last()
    n = n.merge(px.stack().rename("prc").rename_axis(["m", "permno"]).reset_index(), on=["m", "permno"])
    n["gap"] = np.log(n.prccm / n.prc).abs()
    n = n[n.gap < 0.02].sort_values("gap").drop_duplicates(["m", "permno"])
    N = n.pivot(index="m", columns="permno", values="navm").reindex(index=me.index, columns=me.columns)
    return np.log(me / N), N


def peers(N, t, nodes, k=K):
    """Row-normalized weights on each fund's k most correlated peers (monthly log NAV changes, 36 months to t, at least 24)."""
    g = np.log(N.loc[:t, nodes].iloc[-37:]).diff().iloc[1:]
    g = g.where(g.abs() < 0.4)
    C = g.corr(min_periods=24).to_numpy(copy=True)
    np.fill_diagonal(C, np.nan)
    C = np.where(C > 0, C, 0.0)
    if k < len(C):
        cut = -np.sort(-C, axis=1)[:, k - 1:k]
        C = np.where(C >= cut, C, 0.0)
    s = C.sum(1, keepdims=True)
    return np.divide(C, s, out=np.zeros_like(C), where=s > 0)


def panel(end, start="1999-01-31", delay=DELAY):
    """Monthly state: forces, peer weights, next holding-period midpoint returns, trading costs. Row t uses data to month-end t."""
    W = daily(end)
    x, N = discounts(W, end)
    days, months = W["mid"].index, x.index
    trade = [days.searchsorted(t, side="right") + delay - 1 for t in months]
    dv = W["dv"].fillna(0).rolling(60, min_periods=40).median()
    x = x.where(x.abs() < 0.7)
    rest = x.rolling(36, min_periods=12).mean()
    cum = np.log1p(W["r"].fillna(0).clip(lower=-0.99)).cumsum()
    hs = W["hs"].ffill(limit=5)
    vol = W["r"].rolling(252, min_periods=120).std() * 21 ** 0.5
    out = {}
    for i, t in enumerate(months):
        if t < pd.Timestamp(start) or i + 1 >= len(months) or trade[i + 1] >= len(days):
            continue
        e0, e1 = trade[i], trade[i + 1]
        d0 = days.searchsorted(t, side="right") - 1  # last trading day of the signal month
        ok = x.loc[t].notna() & rest.loc[t].notna() & (W["mid"].iloc[d0] >= 3) & (dv.iloc[d0] >= 250e3) & vol.iloc[d0].gt(0) & W["mid"].iloc[e0].notna()
        nodes = ok.index[ok]
        P = peers(N, t, nodes)
        has = P.sum(1) > 0
        nodes, P = nodes[has], P[np.ix_(has, has)]
        P = P / np.where(P.sum(1, keepdims=True) > 0, P.sum(1, keepdims=True), 1)
        xt = x.loc[t, nodes]
        F = pd.DataFrame({"inertia": (xt - x.iloc[i - 1][nodes]).fillna(0.0), "nav": -xt, "rest": -(xt - rest.loc[t, nodes]),
                          "peer": -(xt - P @ xt.to_numpy())}, index=nodes)
        out[t] = dict(F=F, P=P, x=xt, y=np.expm1(cum.iloc[e1][nodes] - cum.iloc[e0][nodes]), hs=hs.iloc[e0][nodes].fillna(hs.iloc[e0].median()),
                      vol=vol.iloc[d0][nodes], entry=days[e0], exit=days[e1])
    return out


def fit(S, a, b, forces=FORCES):
    """Pooled OLS, demeaned by month, of peer-relative next-period return on the forces. Returns (coefficients, month-clustered t)."""
    X, y, g = [], [], []
    for t, s in S.items():
        if pd.Timestamp(a) <= t and s["exit"] <= pd.Timestamp(b):
            f = s["F"][forces]
            yy = s["y"].to_numpy() - s["P"] @ s["y"].to_numpy()
            X.append((f - f.mean()).to_numpy()); y.append(yy - yy.mean()); g.append(np.full(len(f), len(g)))
    X, y, g = np.vstack(X), np.concatenate(y), np.concatenate(g)
    XX = np.linalg.inv(X.T @ X)
    beta = XX @ X.T @ y
    u = pd.DataFrame(X * (y - X @ beta)[:, None]).groupby(g).sum().to_numpy()
    se = np.sqrt(np.diag(XX @ (u.T @ u) @ XX))
    return dict(zip(forces, beta)), dict(zip(forces, beta / se))


def weights(s, coef, book, prev=None, q=0.2, cap=0.05):
    """book: 'Q<exit>' (enter in the outer fifth, leave past rank `exit`) or 'N<eta>' (move a share eta toward the target)."""
    f = sum(c * s["F"][k] for k, c in coef.items())
    kind, par = book[0], float(book[1:] or (q if book[0] == "Q" else 1))
    prev = pd.Series(0.0, f.index) if prev is None else prev.reindex(f.index).fillna(0.0)
    if kind == "Q":
        r = f.rank(pct=True)
        hi, lo = (r > 1 - q) | ((prev > 0) & (r > 1 - par)), (r <= q) | ((prev < 0) & (r <= par))
        return hi / hi.sum() - lo / lo.sum()
    w = (f - s["P"] @ f.to_numpy()) / s["vol"] ** 2
    for _ in range(50):
        w = w - w.mean()
        w = (w / (w.abs().sum() / 2)).clip(-cap, cap)
    if prev.abs().sum() > 0:
        w = prev + par * (w - prev)
    pos, neg = w.clip(lower=0), w.clip(upper=0)
    return pos / pos.sum() + neg / -neg.sum()


def backtest(S, coef, book, a, b, mult=1.0, borrow=0.03, extra_bps=5.0, wfun=None):
    """Per holding period: gross, net, turnover. Turnover is measured against the drifted previous book."""
    prev, rows = pd.Series(dtype=float), []
    for t, s in S.items():
        if t < pd.Timestamp(a) - pd.offsets.MonthEnd(2) or s["exit"] > pd.Timestamp(b):
            continue
        w = weights(s, coef, book, prev) if wfun is None else wfun(t, s)
        idx = w.index.union(prev.index)
        dw = (w.reindex(idx).fillna(0) - prev.reindex(idx).fillna(0)).abs()
        hs = s["hs"].reindex(idx).fillna(s["hs"].median())
        cost = mult * (dw * (hs + extra_bps / 1e4)).sum()
        gross = (w * s["y"]).sum()
        short = -w.clip(upper=0).sum()
        rows.append((s["exit"], s["entry"], gross, gross - cost - borrow / 12 * short, dw.sum(), cost, (w * s["y"]).clip(lower=None)[w > 0].sum(), s["y"].mean(), len(w)))
        prev = w * (1 + s["y"])
    o = pd.DataFrame(rows, columns=["exit", "entry", "gross", "net", "to", "cost", "long", "univ", "n"]).set_index("exit")
    return o[(o.entry >= pd.Timestamp(a))]


def factors(o):
    """Ken French daily factors compounded over each (entry, exit] window, plus the equal-weight fund return in excess of T-bills."""
    f = data.kf("F-F_Research_Data_5_Factors_2x3_daily").join(data.kf("F-F_Momentum_Factor_daily")).join(data.kf("F-F_ST_Reversal_Factor_daily"))
    f.columns = [c.strip() for c in f.columns]
    c = np.log1p(f[FAC + ["RF"]].fillna(0)).cumsum()
    g = np.expm1(c.reindex(o.index, method="ffill").to_numpy() - c.reindex(o.entry, method="ffill").to_numpy())
    g = pd.DataFrame(g, o.index, c.columns)
    return g[FAC].assign(CEF=o["univ"] - g["RF"])


def stats(o, base=None):
    f = factors(o)
    a, t, be = bt.alpha(o["net"], f if base is None else f.assign(base=base), 6)
    eq = (1 + o["net"]).cumprod()
    return dict(n=len(o), sr_gross=bt.sharpe(o["gross"], 12), sr_net=bt.sharpe(o["net"], 12), ann_net=o["net"].mean() * 12, vol=o["net"].std() * 12 ** .5,
                maxdd=(eq / eq.cummax().clip(lower=1) - 1).min(), to=o["to"].mean(), cost_ann=o["cost"].mean() * 12, alpha=a * 12, t=t, funds=o["n"].mean())
