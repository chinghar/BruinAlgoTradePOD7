"""Implied-volatility gaps as damped springs on the TNIC network (reports_vol/PREREG.md)."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.stats import norm

from . import cef, data, heat, seal

RAW = seal.ROOT / "data" / "v2" / "raw" / "vol"
STOCK_BPS = 5.0


def calendar(days):
    """One row per monthly cycle: signal (1st trading day after an expiry), entry (2nd), last (last trading day up to the next third Friday)."""
    fri = [pd.Timestamp(y, m, 1) + pd.offsets.WeekOfMonth(week=2, weekday=4) if pd.Timestamp(y, m, 1).weekday() != 4 else pd.Timestamp(y, m, 15)
           for y in range(days[0].year, days[-1].year + 1) for m in range(1, 13)]
    out = []
    for a, b in zip(fri[:-1], fri[1:]):
        i, j = days.searchsorted(a, side="right"), days.searchsorted(b, side="right") - 1
        if a >= days[0] and i + 1 < j and b <= days[-1]:
            out.append((days[i], days[i + 1], days[j], b))
    return pd.DataFrame(out, columns=["signal", "entry", "last", "friday"])


def _pull_year(a):
    y, cal = a
    from podseven.data import connect, query
    db, iv, op = connect(), [], []
    sig = ",".join(f"'{d.date()}'" for d in cal.signal)
    query(db, f"select secid, date, exp(avg(ln(impl_volatility))) iv from optionm.stdopd{y} where date in ({sig}) and days = 30 and impl_volatility > 0 group by 1, 2", ["date"]).to_parquet(RAW / f"iv_{y}.parquet")
    for c in cal.itertuples():
        ex = ",".join(f"'{(c.friday + pd.Timedelta(days=k)).date()}'" for k in (-1, 0, 1))
        op.append(query(db, f"""select secid, date, cp_flag, strike_price / 1000 k, best_bid bid, best_offer ask, impl_volatility iv from optionm.opprcd{y}
            where date = '{c.entry.date()}' and exdate in ({ex}) and abs(delta) between 0.25 and 0.75 and best_bid > 0 and best_offer > best_bid and open_interest > 0 and ss_flag = '0'""", ["date"]))
    db.close()
    pd.concat(op).to_parquet(RAW / f"opt_{y}.parquet")
    return y


def pull(y0, y1):
    from podseven.data import connect, query
    RAW.mkdir(parents=True, exist_ok=True)
    days = pd.DatetimeIndex(sorted(data.crsp_daily(y0, y1, ["date"]).date.unique()))
    cal = calendar(days)
    db = connect()
    query(db, "select secid, permno, sdate, edate, score from wrdsapps_link_crsp_optionm.opcrsphist where permno is not null and score <= 2", ["sdate", "edate"]).to_parquet(RAW / "link.parquet")
    db.close()
    with ProcessPoolExecutor(4) as ex:
        return list(ex.map(_pull_year, [(y, cal[cal.entry.dt.year == y]) for y in range(y0, y1 + 1)]))


def hedged(S, D, K, iv, T):
    """Straddle held to the last row of S, hedged at each close. S, D: days x names (entry-day units), T: years left at each row.
    Returns (payoff + hedge profit, stock value traded), per share."""
    s = iv * np.sqrt(np.maximum(T, 1e-9))[:, None]
    dl = 2 * norm.cdf(np.log(S / K) / s + s / 2) - 1
    dl[-1] = 0.0
    pnl = np.abs(S[-1] - K) - (dl[:-1] * (S[1:] - S[:-1] + D[1:])).sum(0)
    return pnl, np.abs(np.diff(np.vstack([np.zeros(S.shape[1]), dl]), axis=0) * S).sum(0)


def panel(y0, y1, start="1998-07-01"):
    d = data.crsp_daily(y0, y1, ["permno", "date", "prc", "ret", "shrcd"]).drop_duplicates(["permno", "date"])
    com = d[d.shrcd.isin([10, 11])]
    lk = pd.read_parquet(RAW / "link.parquet")
    d = com[com.permno.isin(lk.permno)]
    px, ret = (d.pivot(index="date", columns="permno", values=c) for c in ("prc", "ret"))
    px = px.abs()
    ratio = px / px.shift(1) - 1
    retx = ratio.where((np.log1p(ret) - np.log1p(ratio)).abs() < 0.1, ret)  # a bigger gap is a split, not a dividend
    rv = np.log(ret.rolling(252, min_periods=200).std() * 252 ** 0.5)
    days = px.index
    cal = calendar(days)
    f = lambda k: pd.concat([pd.read_parquet(RAW / f"{k}_{y}.parquet") for y in range(y0, y1 + 1)])

    def link(t):
        t = t.merge(lk, on="secid")
        return t[(t.date >= t.sdate) & (t.date <= t.edate)].sort_values("score")
    iv = link(f("iv")).drop_duplicates(["permno", "date"]).pivot(index="date", columns="permno", values="iv")
    x = (np.log(iv).reindex(index=cal.signal, columns=px.columns) - rv.reindex(cal.signal))
    x = x.where(x.abs() < 1.5)
    rest = x.rolling(12, min_periods=6).mean()
    o = link(f("opt"))
    o = o.merge(px.stack().rename("S").rename_axis(["date", "permno"]).reset_index(), on=["date", "permno"])
    c = o[o.cp_flag == "C"].merge(o[o.cp_flag == "P"], on=["date", "permno", "secid", "k", "S"], suffixes=("_c", "_p"))
    c["m"] = (np.log(c.k / c.S)).abs()
    c = c[c.m < 0.05].sort_values(["score_c", "m"]).drop_duplicates(["date", "permno"])
    c["mid"] = (c.bid_c + c.ask_c + c.bid_p + c.ask_p) / 2
    c["hs"] = (c.ask_c - c.bid_c + c.ask_p - c.bid_p) / 2 / c.mid
    c["iv"] = c[["iv_c", "iv_p"]].mean(axis=1)
    c = c[(c.hs <= 0.125) & (c.S >= 10) & (c.iv > 0)]
    by = dict(tuple(c.groupby("date")))
    net = heat.load_network()
    out = {}
    for i, q in enumerate(cal.itertuples()):
        if q.signal < pd.Timestamp(start) or q.entry not in by:
            continue
        g = by[q.entry].set_index("permno")
        xt, x0 = x.loc[q.signal], x.iloc[i - 1]
        nodes = np.array(sorted(g.index[(xt[g.index].notna() & rest.loc[q.signal, g.index].notna()).to_numpy()]))
        g, xt = g.loc[nodes], xt[nodes]
        W = heat.weights(nodes, q.signal, *net)
        s = W.sum(1, keepdims=True)
        P = np.divide(W, s, out=np.zeros_like(W), where=s > 0)
        w = slice(days.get_loc(q.entry), days.get_loc(q.last) + 1)
        rx, rt = (z.iloc[w][nodes].fillna(0).to_numpy().copy() for z in (retx, ret))
        rx[0] = rt[0] = 0
        S = g.S.to_numpy() * np.cumprod(1 + rx, axis=0)
        D = np.vstack([np.zeros(len(nodes)), S[:-1] * (rt - rx)[1:]])
        T = np.asarray((q.last - days[w]).days) / 365
        pnl, traded = hedged(S, D, g.k.to_numpy(), g.iv.to_numpy(), T)
        has = P.sum(1) > 0
        F = pd.DataFrame({"inertia": (xt - x0[nodes]).fillna(0), "nav": -xt, "rest": -(xt - rest.loc[q.signal, nodes]),
                          "peer": np.where(has, -(xt - P @ xt.to_numpy()), 0.0)}, index=nodes)
        out[q.signal] = dict(F=F, P=P, x=xt, y=pd.Series(pnl / g.mid.to_numpy() - 1, nodes), hs=g.hs, sc=pd.Series(STOCK_BPS / 1e4 * traded / g.mid.to_numpy(), nodes),
                             margin=0.2 * g.S / g.mid, entry=q.entry, exit=q.last)
    return out


def fit(S, a, b, forces):
    return cef.fit({t: {**s, "y": s["y"].clip(-2, 2)} for t, s in S.items()}, a, b, forces)


def weights(s, coef, book, cap=0.05):
    if book[0] == "Q":
        return cef.weights(s, coef, book)
    f = sum(c * s["F"][k] for k, c in coef.items())
    f = f - f.mean()
    w = np.sign(f) * (f.abs() - 0.5 * s["hs"] - s["sc"]).clip(lower=0)
    out = 0
    for side in (w.clip(lower=0), w.clip(upper=0)):
        if (side != 0).sum() == 0:
            return w * 0
        side = side / side.abs().sum()
        c = max(cap, 1 / (side != 0).sum())
        for _ in range(50):
            side = side.clip(-c, c)
            side = side / side.abs().sum()
        out = out + side
    return out


def backtest(S, coef, book, a, b, frac=0.5):
    """Net return on capital per cycle. frac: share of the quoted half-spread paid at entry."""
    rows = []
    for t, s in S.items():
        if s["entry"] < pd.Timestamp(a) or s["exit"] > pd.Timestamp(b):
            continue
        w = weights(s, coef, book)
        k = 1 + (w.clip(upper=0).abs() * s["margin"]).sum()
        cost = (w.abs() * (frac * s["hs"] + s["sc"])).sum() / k
        g = (w * s["y"]).sum() / k
        rows.append((s["exit"], s["entry"], g, g - cost, w.abs().sum() / k, cost, (w * s["y"])[w > 0].sum() / k, s["y"].mean() / k, len(w), (w != 0).sum(), k))
    return pd.DataFrame(rows, columns=["exit", "entry", "gross", "net", "to", "cost", "long", "univ", "n", "held", "capital"]).set_index("exit")


def pull_index(y0, y1, secid=108105):
    """S&P 500 index prices and at-the-money monthly quotes on the entry days."""
    from podseven.data import connect, query
    cal = calendar(pd.DatetimeIndex(sorted(data.crsp_daily(y0, y1, ["date"]).date.unique())))
    db, op, px = connect(), [], []
    for y in range(y0, y1 + 1):
        c = cal[cal.entry.dt.year == y]
        pairs = " or ".join(f"(date = '{r.entry.date()}' and exdate between '{(r.friday - pd.Timedelta(days=1)).date()}' and '{(r.friday + pd.Timedelta(days=1)).date()}')" for r in c.itertuples())
        op.append(query(db, f"""select date, exdate, cp_flag, strike_price / 1000 k, best_bid bid, best_offer ask, impl_volatility iv, am_settlement from optionm.opprcd{y}
            where secid = {secid} and ({pairs}) and best_bid > 0 and best_offer > best_bid and impl_volatility > 0 and abs(delta) between 0.3 and 0.7""", ["date", "exdate"]))
        px.append(query(db, f"select date, open, close from optionm.secprd{y} where secid = {secid}", ["date"]))
    db.close()
    pd.concat(op).to_parquet(RAW / f"spx_opt_{y0}_{y1}.parquet")
    pd.concat(px).to_parquet(RAW / f"spx_px_{y0}_{y1}.parquet")


def index_leg(y0, y1):
    """Per entry day: return on premium of a long hedged SPX straddle, half-spread and hedge cost as shares of premium, notional over premium."""
    o, p = pd.read_parquet(RAW / f"spx_opt_{y0}_{y1}.parquet"), pd.read_parquet(RAW / f"spx_px_{y0}_{y1}.parquet").set_index("date").sort_index()
    p = p[~p.index.duplicated()]
    cal, out = calendar(pd.DatetimeIndex(p.index)), []
    for q in cal.itertuples():
        g = o[(o.date == q.entry) & (o.am_settlement == 1)]
        c = g[g.cp_flag == "C"].merge(g[g.cp_flag == "P"], on=["k", "exdate"], suffixes=("_c", "_p"))
        if not len(c):
            continue
        S0 = p.close[q.entry]
        c = c.iloc[(c.k / S0 - 1).abs().argsort()].iloc[0]
        d = p.index[(p.index >= q.entry) & (p.index < q.last)]
        S = np.r_[p.close[d].to_numpy(), p.open[q.last] if p.open[q.last] > 0 else p.close[d[-1]]][:, None]
        T = np.r_[(q.last - d).days, 0] / 365
        pnl, traded = hedged(S, S * 0, np.array([c.k]), np.array([(c.iv_c + c.iv_p) / 2]), T)
        mid = (c.bid_c + c.ask_c + c.bid_p + c.ask_p) / 2
        out.append((q.entry, pnl[0] / mid - 1, (c.ask_c - c.bid_c + c.ask_p - c.bid_p) / 2 / mid, traded[0] / mid * 1e-4, S0 / mid, (c.iv_c + c.iv_p) / 2, q.last))
    return pd.DataFrame(out, columns=["entry", "y", "hs", "sc", "lev", "iv", "last"]).set_index("entry")


def long_weights(s, coef, book, cap=0.05):
    if coef is None:
        return pd.Series(1 / len(s["x"]), s["x"].index)
    f = sum(c * s["F"][k] for k, c in coef.items())
    f = f - f.mean()
    if book == "TOP":
        w = (f.rank(pct=True) > 0.8).astype(float)
    else:
        w = (f - 0.5 * s["hs"] - s["sc"]).clip(lower=0)
    c, w = max(cap, 1 / (w > 0).sum()), w / w.sum()
    for _ in range(50):
        w = w.clip(upper=c)
        w = w / w.sum()
    return w


def modes(S, X, coef, book, a, b, frac=0.5):
    """Long $1 of stock straddles, short $1 of the index straddle, per dollar of capital."""
    rows = []
    for s in S.values():
        if s["entry"] < pd.Timestamp(a) or s["exit"] > pd.Timestamp(b) or s["entry"] not in X.index:
            continue
        w, i = long_weights(s, coef, book), X.loc[s["entry"]]
        k = 1 + 0.15 * i.lev
        L = (w * s["y"]).sum()
        cost = (w * (frac * s["hs"] + s["sc"])).sum() + frac * i.hs + i.sc
        rows.append((s["exit"], s["entry"], (L - i.y) / k, (L - i.y - cost) / k, 2 / k, cost / k, L / k, s["y"].mean() / k, len(w), (w > 0).sum(), k, -i.y / k))
    return pd.DataFrame(rows, columns=["exit", "entry", "gross", "net", "to", "cost", "long", "univ", "n", "held", "capital", "index"]).set_index("exit")


# --- candidate 9: the index as the collective oscillator of the stock network ---
OSC = ["spring", "inertia", "peer_spring", "peer_dashpot"]


def _rv(r, n, k):
    return np.log(r.rolling(n, min_periods=k).std() * 252 ** 0.5)


def relaxation(y0, y1, start, top=500):
    """Per cycle: stock forces and outcome (panel), and the index's own forces with the stocks as its bath."""
    d = data.crsp_daily(y0, y1, ["permno", "date", "prc", "ret", "shrout", "shrcd"]).drop_duplicates(["permno", "date"])
    d = d[d.shrcd.isin([10, 11])]
    d["cap"] = d.prc.abs() * d.shrout
    R, C = (d.pivot(index="date", columns="permno", values=c) for c in ("ret", "cap"))
    keep = C.columns[(C.rank(axis=1, ascending=False) <= top).any()]
    R, C = R[keep], C[keep]
    p = pd.read_parquet(RAW / f"spx_px_{y0}_{y1}.parquet").set_index("date").close.sort_index()
    p = p[~p.index.duplicated()].reindex(R.index).ffill()
    lr = np.log1p(R)
    U = {n: _rv(lr, n, k) for n, k in ((5, 5), (21, 18), (252, 200))}
    I = {n: _rv(np.log(p).diff(), n, k) for n, k in ((5, 5), (21, 18), (252, 200))}
    net, out = heat.load_network(), {}
    for q in calendar(R.index).itertuples():
        if q.signal < pd.Timestamp(start):
            continue
        t = q.signal
        c = C.loc[t].dropna().nlargest(top)
        x, v = U[21].loc[t] - U[252].loc[t], U[5].loc[t] - U[21].loc[t]
        ok = c.index[(np.isfinite(x[c.index]) & np.isfinite(v[c.index])).to_numpy()]
        ok = np.sort(ok.to_numpy())
        W = heat.weights(ok, t, *net)
        s = W.sum(1, keepdims=True)
        P = np.divide(W, s, out=np.zeros_like(W), where=s > 0)
        x, v, w = x[ok].to_numpy(), v[ok].to_numpy(), (c[ok] / c[ok].sum()).to_numpy()
        lone = s[:, 0] == 0
        P[lone] = w  # no TNIC neighbour: coupled to the market as a whole
        F = np.c_[-x, v, -(x - P @ x), -(v - P @ v)]
        fut = lr[ok].loc[(lr.index > q.entry) & (lr.index <= q.last)]
        y = np.log(fut.std().to_numpy() * 252 ** 0.5) - U[21].loc[t, ok].to_numpy()
        xi, vi = I[21][t] - I[252][t], I[5][t] - I[21][t]
        out[q.entry] = dict(F=F, y=y, u=I[21][t], f=np.array([-xi, vi, -(xi - w @ x), -(vi - w @ v)]), real=np.log(np.log(p).diff()[(p.index > q.entry) & (p.index <= q.last)].std() * 252 ** 0.5))
    return out


def fit_relaxation(Z, b, use):
    """Pooled OLS with intercept, errors clustered by cycle."""
    X, y, g = [], [], []
    for n, (t, z) in enumerate(Z.items()):
        if t <= pd.Timestamp(b) and np.isfinite(z["y"]).any():
            m = np.isfinite(z["y"])
            X.append(np.c_[np.ones(m.sum()), z["F"][m][:, use]]); y.append(z["y"][m]); g.append(np.full(m.sum(), n))
    X, y, g = np.vstack(X), np.concatenate(y), np.concatenate(g)
    XX = np.linalg.inv(X.T @ X)
    be = XX @ X.T @ y
    e = y - X @ be
    u = pd.DataFrame(X * e[:, None]).groupby(g).sum().to_numpy()
    return be, be / np.sqrt(np.diag(XX @ (u.T @ u) @ XX)), 1 - e.var() / y.var()


def collective(X, Z, be, use, a, b, frac=0.5, hedge=1.0, mean=None):
    """Short SPX premium in proportion to the force beyond friction. be None = constant position. Return on capital per cycle."""
    X = X[(X.index >= pd.Timestamp(a)) & (X.index <= pd.Timestamp(b)) & X.index.isin(list(Z))]
    c = frac * X.hs + hedge * X.sc
    if be is None:
        w = pd.Series(1.0, X.index)
    else:
        f = pd.Series({t: np.log(X.iv[t]) - Z[t]["u"] - be[0] - Z[t]["f"][use] @ be[1:] for t in X.index})
        w = (f - 0.5 * X.hs - X.sc).clip(lower=0)
        mean = w.mean() if mean is None else mean
        w = (w / mean).clip(upper=2)
    o = pd.DataFrame({"entry": X.index, "gross": -0.04 * w * X.y, "net": 0.04 * w * (-X.y - c), "to": w, "cost": 0.04 * w * c, "n": 1.0, "w": w, "y": X.y})
    o.index = pd.DatetimeIndex(X["last"], name="exit")
    o.attrs["mean"] = mean
    return o
