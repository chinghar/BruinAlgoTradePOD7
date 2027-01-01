"""Scheduled flows with one relaxation law (reports_driven/PREREG.md)."""
import numpy as np
import pandas as pd

from . import close, seal

RAW = seal.ROOT / "data" / "v2" / "raw" / "driven"
A3, TERM, TAU, L = ["SPY", "IEF", "TLT"], {"IEF": 8.5, "TLT": 26.0}, 8.0, 0.35


def kernel(s):
    """Lean with a sale before it, against it afterwards. s = t + 1/2 - A for the holding day from close t to close t + 1."""
    return np.sign(s) * np.exp(-np.abs(s) / TAU)


def panel(Q, ret, prc, sig=close.SIG, trade=close.OUT):
    D = Q[trade]["mid"]["SPY"].dropna().index.intersection(Q[sig]["mid"]["SPY"].dropna().index)
    g = lambda k, c: Q[k][c].reindex(index=D, columns=A3)
    R, P = ret.reindex(index=D, columns=A3), prc.reindex(index=D, columns=A3)
    T = g(trade, "mid").fillna(P); f = (1 + R) * P.shift() / P  # f: split and dividend factor
    return dict(days=D, move=np.expm1(np.log(g(sig, "mid").fillna(P) / P * (1 + R))), R=R, hold=(T * f / T.shift() - 1), hs=g(trade, "hs").fillna(3e-4))


def overweight(a, b, w=.6):
    return w * (1 + a) / (w * (1 + a) + (1 - w) * (1 + b)) - w


def calendar(P):
    """Expected month-end sale of stocks by a fund left alone since the last month end; the sign says lean with it or against it."""
    D = P["days"]; per = D.to_period("M"); last = np.r_[per[1:] != per[:-1], False]; ends = np.flatnonzero(last); s, b = P["R"]["SPY"].to_numpy(), P["R"]["IEF"].to_numpy(); ms, mb = P["move"]["SPY"].to_numpy(), P["move"]["IEF"].to_numpy()
    out = np.zeros(len(D)); ns = pd.Series(range(len(D)), D).groupby(per).transform("size").to_numpy(); k = pd.Series(range(len(D)), D).groupby(per).cumcount().to_numpy()
    cs = cb = 1.0; sale = 0.0; A = None
    for t in range(len(D)):
        now = overweight(cs * (1 + ms[t]) - 1, cb * (1 + mb[t]) - 1); left = ns[t] - 1 - k[t]  # trading days to the month end; exchange calendars are public in advance
        if t == len(D) - 1 and not last[t]:
            left = 99
        if last[t]:
            sale, A = now, t
        if 1 <= left <= 10:
            out[t] += now * kernel(.5 - left)
        if A is not None and t - A < 10:
            out[t] += sale * kernel(t + .5 - A)
        cs, cb = (1.0, 1.0) if last[t] else (cs * (1 + s[t]), cb * (1 + b[t]))
    return pd.Series(out, D)


def stickslip(P, tol=np.arange(0, .0251, .001)):
    """Mean overweight of a population of funds that let their weights drift until the tolerance is broken. Positive: stocks will be sold."""
    s, b, ms, mb = (P[k][c].to_numpy() for k, c in (("R", "SPY"), ("R", "IEF"), ("move", "SPY"), ("move", "IEF"))); w, out = np.full(len(tol), .6), np.zeros(len(s))
    nxt = lambda w, a, c: w * (1 + a) / (w * (1 + a) + (1 - w) * (1 + c))
    for t in range(len(s)):
        out[t] = (nxt(w, ms[t], mb[t]) - .6).mean(); w = nxt(w, s[t], b[t]); w = np.where(np.abs(w - .6) > tol, .6, w)
    return pd.Series(-out, P["days"])  # minus: lean with the sale


def supply(P, auctions):
    """auctions: (date, term). Force on IEF and TLT, positive means buy."""
    D = P["days"]; out = pd.DataFrame(0.0, D, list(TERM))
    for d, k in auctions:
        a = D.searchsorted(pd.Timestamp(d)); t = np.arange(max(a - 15, 0), min(a + 15, len(D) - 1) + 1)
        if len(t):
            for c, m in TERM.items():
                out.iloc[t, out.columns.get_loc(c)] += kernel(t + .5 - a) * np.exp(-abs(np.log(m / k)) / L)
    return out


def positions(P, auctions):
    """Three books in SPY, IEF, TLT held from close t to close t + 1, equal weight, scaled to 10% on the trailing 120-day covariance."""
    D = P["days"]; sd = P["R"].rolling(60, min_periods=50).std().shift()
    z = lambda x: (x / x.expanding(250).std().shift()).clip(-3, 3)
    c, q, u = z(calendar(P)), z(stickslip(P)), supply(P, auctions).apply(z)
    B = {k: pd.DataFrame({"SPY": x / sd["SPY"], "IEF": -x / sd["IEF"], "TLT": 0.0 * x}) for k, x in (("calendar", c), ("stickslip", q))}
    B["supply"] = pd.DataFrame({"SPY": 0.0 * c, "IEF": u["IEF"] / sd["IEF"], "TLT": u["TLT"] / sd["TLT"]})
    B["ALL"] = B["calendar"] + B["stickslip"] + B["supply"]
    H = P["R"].fillna(0).to_numpy()
    for k, w in B.items():
        v = np.full(len(D), np.nan); W = w.to_numpy()
        for t in range(370, len(D)):
            S = np.cov(H[t - 120:t].T); hist = W[t - 120:t]; v[t] = np.sqrt(np.nanmean(np.einsum("ij,jk,ik->i", hist, S, hist)) * 252)  # usual risk of this book, not today's
        B[k] = w.mul(.10 / v, axis=0)
    return B


def backtest(P, w, rf, a, b, mult=1.0, slip=5e-5, borrow=.005):
    w = w.fillna(0.0); rf = rf.reindex(P["days"]).fillna(0.0)
    g = (w.shift() * P["hold"].fillna(0).sub(rf, axis=0)).sum(axis=1); drift = (w.shift() * (1 + P["hold"].fillna(0))).fillna(0.0)
    o = pd.DataFrame({"gross": g, "cost": mult * (((w - drift).abs() * (P["hs"].clip(upper=.002) + slip)).sum(axis=1).shift().fillna(0) + borrow / 252 * w.shift().clip(upper=0).abs().sum(axis=1)), "lev": w.shift().abs().sum(axis=1), "netexp": w.shift().sum(axis=1), "held": (w.shift() != 0).sum(axis=1)})
    o["net"] = o.gross - o.cost
    return o[(o.index >= a) & (o.index <= b)]


def auction_calendar(first, days, terms=(2, 3, 5, 7, 10, 30)):
    """(date, term) from the first quote of each new issue: the auction is the trading day before it. From 2009 a month without a new 10- or 30-year issue has a reopening 1 or 2 trading days after its 3-year auction."""
    f = first[(first.quote - first.tdatdt).dt.days.abs() < 40]; term = ((f.tmatdt - f.tdatdt).dt.days / 365.25).round().astype(int); i = days.searchsorted(f.quote) - 1
    A = [(int(a), int(k)) for a, k in zip(i, term) if k in terms and a >= 0]; have = {(days[a].year, days[a].month, k) for a, k in A}
    A += [(a + lag, t) for a, k in A if k == 3 and days[a].year >= 2009 for t, lag in ((10, 1), (30, 2)) if (days[a].year, days[a].month, t) not in have]
    return [(days[a], k) for a, k in sorted(A) if a < len(days)]


def _block(a):
    from podseven.data import connect, query
    tag, days = a; f = RAW / f"q_{tag}.parquet"
    if not f.exists():
        db, out = connect(), []
        for d in days:
            r = query(db, f"""select sym_root sym, floor(extract(epoch from time_m) / 60)::int bk, (array_agg(best_bid order by time_m desc))[1] bid, (array_agg(best_ask order by time_m desc))[1] ask from taqm_{d[:4]}.complete_nbbo_{d}
                where sym_root in ('SPY', 'IEF', 'TLT') and sym_suffix is null and best_bid > 0 and best_ask > best_bid and ((time_m >= '15:28:00' and time_m < '15:29:00') or (time_m >= '15:59:00' and time_m < '16:00:00')) group by 1, 2""")
            out.append(r.assign(date=pd.Timestamp(d)))
        db.close(); pd.concat(out, ignore_index=True).to_parquet(f)
    return tag


def pull(y0, y1, workers=4):
    """Quotes, CRSP daily and first quotes of Treasury issues for the given years only."""
    from concurrent.futures import ProcessPoolExecutor
    from podseven.data import connect, query
    RAW.mkdir(parents=True, exist_ok=True); db = connect()
    t = pd.concat([query(db, f"select table_name t from information_schema.tables where table_schema = 'taqm_{y}' and table_name ~ '^complete_nbbo_[0-9]{{8}}$'") for y in range(y0, y1 + 1)])
    if y1 <= 2024:
        query(db, f"""select a.date, b.ticker, a.ret, abs(a.prc) prc from crsp.dsf a join crsp.dsenames b on a.permno = b.permno and a.date between b.namedt and b.nameendt
            where b.ticker in ('SPY', 'IEF', 'TLT') and b.shrcd = 73 and a.date between '{y0 - 1}-01-01' and '{y1}-12-31'""", ["date"]).to_parquet(RAW / f"crsp_{y0}_{y1}.parquet")
    else:
        query(db, f"""select dlycaldt date, ticker, dlyret ret, abs(dlyprc) prc from crsp.dsf_v2 where ticker in ('SPY', 'IEF', 'TLT') and securitytype = 'FUND' and dlycaldt between '{y0 - 1}-01-01' and '{y1}-12-31'""", ["date"]).to_parquet(RAW / f"crsp_{y0}_{y1}.parquet")
    query(db, f"""select b.kytreasno id, b.tdatdt, b.tmatdt, min(a.caldt) quote from crsp.tfz_dly a join crsp.tfz_iss b on a.kytreasno = b.kytreasno where b.itype in (1, 2) and a.caldt between '{y0}-01-01' and '{y1}-12-31' and a.tdbid > 0
        group by 1, 2, 3""", ["tdatdt", "tmatdt", "quote"]).to_parquet(RAW / f"first_{y0}_{y1}.parquet"); db.close()
    D = sorted(t.t.str[-8:]); B = [(f"{D[i]}_{D[min(i + 60, len(D)) - 1]}", D[i:i + 60]) for i in range(0, len(D), 60)]
    with ProcessPoolExecutor(workers) as ex:
        list(ex.map(_block, B))
    print("days", len(D), "blocks", len(B), flush=True)


def load(spans):
    """Quotes by minute bucket, CRSP return and price, first Treasury quotes, for the given (y0, y1) pulls."""
    Q = pd.concat([pd.read_parquet(f) for f in sorted(RAW.glob("q_*.parquet")) if any(y0 <= int(f.stem[2:6]) <= y1 for y0, y1 in spans)]); Q["mid"], Q["hs"] = (Q.bid + Q.ask) / 2, (Q.ask - Q.bid) / (Q.ask + Q.bid)
    c = pd.concat([pd.read_parquet(RAW / f"crsp_{a}_{b}.parquet") for a, b in spans]).drop_duplicates(["date", "ticker"], keep="last"); i = pd.concat([pd.read_parquet(RAW / f"first_{a}_{b}.parquet") for a, b in spans]).sort_values("quote").drop_duplicates("id")
    return {k: {m: g.pivot_table(index="date", columns="sym", values=m) for m in ("mid", "hs")} for k, g in Q.groupby("bk")}, c.pivot(index="date", columns="ticker", values="ret"), c.pivot(index="date", columns="ticker", values="prc"), i


if __name__ == "__main__":
    import sys
    pull(int(sys.argv[1]), int(sys.argv[2]))
