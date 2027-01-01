"""European single-stock options for the heat-and-quakes law: closing quotes built from ticks (OptionMetrics Europe), stock prices from Compustat Global (reports_quake/AMENDMENT2.md says why not OptionMetrics). Same states, straddles and hedge as `quake`; no report
dates and no product network here, so a stock's own heat stands in for its peers'."""
import threading, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
from netspec.edge import quake as q

RAW = q.RAW / "quake_eu"; loc = threading.local()
SHARES = "issuetype = 1"                                  # common stock
NEAR, ENOUGH, MOST, CLOSE = .003, 3, .6, .03              # price match: gap, days at least, share of days at least; largest gap of an option's stock price to the day's close


def ask(s):
    from podseven.data import connect
    for k in range(6):
        try:
            if not hasattr(loc, "c"):
                loc.c = connect().connection.connection
            return pd.read_sql(s, loc.c)
        except Exception as e:
            err = str(e)[:200]; loc.__dict__.pop("c", None); time.sleep(4 * (k + 1))
    raise RuntimeError(err)


def kept(name, make):
    f = RAW / f"{name}.parquet"
    if not f.exists():
        make().to_parquet(f, index=False, compression="zstd")
    return pd.read_parquet(f)


def quotes(a):
    """One day's near-the-money quotes of the next two monthly expiries."""
    d, f1, f2 = a; p = RAW / f"{d:%Y%m%d}.parquet"
    if p.exists():
        return 0
    ex = ",".join(f"'{(f + pd.Timedelta(days=k)).date()}'" for f in (f1, f2) for k in (-1, 0, 1))
    x = ask(f"""select o.securityid::int s, o.exchange::int x, h.callput cp, (h.strike/1000)::real k, h.expiration e, o.bid::real bid, o.ask::real ask, o.impliedvolatility::real iv, o.volume::int vol, o.openinterest::int oi, o.underlyinglast::real u from optionm_europe.tick_option_price_{d.year} o
 join optionm_europe.option_history h using (optionid) where o.date = '{d.date()}' and abs(o.delta) between .3 and .7 and o.bid > 0 and o.ask > o.bid and o.underlyinglast > 0 and h.expiration in ({ex}) and h.startdate <= '{d.date()}'""")
    x["e"] = pd.to_datetime(x.e); x["fri"] = np.where((x.e - f1).dt.days.abs() <= 1, f1, f2) if len(x) else pd.Series(dtype="datetime64[ns]"); x.to_parquet(p, index=False, compression="zstd"); return len(x)


def pull(y0, y1):
    RAW.mkdir(parents=True, exist_ok=True); D, F = pd.bdate_range(f"{y0}-01-01", f"{y1}-12-31"), q.fridays(y0 - 1, y1 + 1); J = [(D[k], b, c) for a, b, c in zip(F[:-2], F[1:-1], F[2:]) for k in range(D.searchsorted(a, side="right"), D.searchsorted(b, side="right"))]
    with ThreadPoolExecutor(5) as ex:
        return len(J), sum(ex.map(quotes, J))


def underlying():
    """Stock price stored with the option quotes: median of the day by stock and option exchange."""
    def make():
        one = lambda p: pd.read_parquet(p, columns=["s", "x", "u"]).groupby(["s", "x"]).u.agg(u="median", n="size").reset_index().assign(date=pd.Timestamp(p.stem))
        with ThreadPoolExecutor(6) as ex:
            return pd.concat(ex.map(one, sorted(RAW.glob("2*.parquet"))), ignore_index=True)
    return kept("underlying", make)


def match():
    """Compustat Global line of each optionable common stock: the line whose closes equal the stock price stored with the options, among the lines of the company with the same ISIN; else among all lines in European currencies. Sampled: one day in every second month."""
    def make():
        U = underlying(); ids = ",".join(map(str, sorted(U.s.unique()))); n = ask(f"select n.securityid::int s, n.isin, n.effectivedate d from optionm_europe.security_name n join optionm_europe.security m using (securityid) where m.{SHARES} and n.securityid in ({ids})"); every = ",".join(f"'{i}'" for i in n["isin"].dropna().unique())
        firm = n.merge(ask(f"select gvkey, isin from comp_global_daily.g_security where isin in ({every})"), on="isin")[["s", "gvkey"]].drop_duplicates(); u = U[U.s.isin(n.s)].sort_values("n").drop_duplicates(["s", "date"], keep="last"); d = pd.Series(sorted(u.date.unique())); d = d[d.dt.day.between(8, 18) & (d.dt.month % 2 == 1)]; d = list(d.groupby(d.dt.to_period("M")).first()); of = u[u.date.isin(d)].groupby("s").size()
        one = lambda t: ask(f"select gvkey, iid, prccd::float8 p from comp_global_daily.g_secd where datadate = '{t.date()}' and prccd > 0 and curcdd in ('EUR','GBP','CHF','SEK','NOK','DKK','USD','PLN','HUF','CZK') order by 3")
        with ThreadPoolExecutor(5) as ex:
            P = dict(zip(d, ex.map(one, d)))
        def best(H, how):
            H = H.groupby(["s", "gvkey", "iid"]).size().rename("hit").reset_index(); H["of"] = H.s.map(of); return H[(H.hit >= ENOUGH) & (H.hit >= MOST * H["of"])].sort_values(["hit", "iid"], ascending=[False, True]).drop_duplicates("s").assign(how=how)
        H = [u[u.date == t].merge(firm, on="s").merge(p, on="gvkey") for t, p in P.items()]; H = pd.concat(H); r = np.log(H.p / H.u).to_numpy()[:, None] - np.log([1, 100, .01]); a = best(H[(np.abs(r) < NEAR).any(axis=1)], "isin"); rest, H = list(set(n.s) - set(a.s)), []
        for t, p in P.items():
            x, v = u[(u.date == t) & u.s.isin(rest)], p.p.to_numpy()
            for s, c in zip(x.s, x.u):
                for z in (1, 100, .01):
                    i, j = np.searchsorted(v, [c * z * (1 - NEAR), c * z * (1 + NEAR)]); H += [(s, g, w) for g, w in zip(p.gvkey[i:j], p.iid[i:j])]
        return pd.concat([a, best(pd.DataFrame(H, columns=["s", "gvkey", "iid"]), "price")])[["s", "gvkey", "iid", "how", "hit", "of"]]
    return kept("match", make)


def stocks(y):
    """Daily closes, adjustment and return factors of the matched shares."""
    def make():
        m = match(); g, k = (",".join(f"'{i}'" for i in z.unique()) for z in (m.gvkey, m.gvkey + m.iid)); d = ask(f"select gvkey, iid, datadate date, curcdd cur, prccd::float8 px, ajexdi::float8 aj, trfd::float8 tr, cshtrd::float8 v from comp_global_daily.g_secd where datadate between '{y}-01-01' and '{y}-12-31' and gvkey in ({g}) and gvkey || iid in ({k}) and prccd > 0 and ajexdi > 0"); d["date"] = pd.to_datetime(d.date); return d.merge(m, on=["gvkey", "iid"]).drop(columns=["gvkey", "iid", "how"])
    return kept(f"global_{y}", make)


def moves(y0, y1):
    with ThreadPoolExecutor(5) as ex:
        d = pd.concat(ex.map(stocks, range(y0, y1 + 1))).sort_values(["s", "date"]).drop_duplicates(["s", "date"], keep="last")
    n = d.groupby("date").size(); d = d[d.date.isin(n.index[n > 150])]; d["tr"] = d.groupby("s").tr.ffill().fillna(1); d["p"] = d.px / d.aj; px, p, tr, cur = (d.pivot(index="date", columns="s", values=c) for c in ("px", "p", "tr", "cur")); old = lambda x: x.ffill(limit=5).shift(1); g = (p / old(p) - 1).where(cur == old(cur)); R = (1 + g) * tr / old(tr) - 1; g = g.where((np.log1p(R) - np.log1p(g)).abs() < .1, R)
    return R.index, R.columns.to_numpy(), dict(px=px.to_numpy(), r=R.to_numpy("float32"), rx=np.nan_to_num(g.to_numpy("float32")), m=R.median(axis=1).to_numpy("float32"))


def at_close(D, names, M):
    """(stock, option exchange, day) where the stock price stored with the options is the day's close, up to the usual ratio of the two over the ten days before."""
    U = underlying(); U = U[U.date.isin(D) & U.s.isin(names)].sort_values(["s", "x", "date"]); U["gap"] = np.log(U.u / M["px"][D.get_indexer(U.date), np.searchsorted(names, U.s)]); use = U.groupby(["s", "x"]).gap.transform(lambda v: v.shift(1).rolling(10, min_periods=3).median()); ok = U[(U.gap - use).abs() < CLOSE]; return {t: set(zip(x.s, x.x)) for t, x in ok.groupby("date")}


def straddles(x, names):
    """One straddle a stock: the exchange with the tightest quotes, there the strike nearest to the stock price at the time of the quote."""
    x = x[x.s.isin(names)]; c, p = (x[x.cp == s] for s in "CP"); m = c.merge(p, on=["s", "x", "k", "fri"], suffixes=("", "_p")); m["off"] = np.log(m.k / m.u).abs(); m = m[m.off < .05]; m["mid"] = (m.bid + m.ask + m.bid_p + m.ask_p) / 2; m["hs"] = (m.ask - m.bid + m.ask_p - m.bid_p) / 2 / m.mid; m = m.merge(m.sort_values("hs").drop_duplicates("s")[["s", "x"]], on=["s", "x"]).sort_values("off").drop_duplicates("s")
    return pd.DataFrame({"j": np.searchsorted(names, m.s), "x": m.x, "k": m.k, "S": m.u.astype(float), "mid": m.mid, "hs": m.hs, "iv": np.where((m.iv > 0) & (m.iv_p > 0), (m.iv + m.iv_p) / 2, np.nan), "volume": np.minimum(m.vol, m.vol_p), "oi": np.minimum(m.oi, m.oi_p)}).reset_index(drop=True)


def panel(y0, y1, first, last, band=q.BAND2):
    """As `quake.panel`, second monthly expiry."""
    D, names, M = moves(y0, y1); X = q.states(D, names, M, pd.DataFrame({"i": [], "j": [], "day": []}, dtype=int)); good = at_close(D, names, M); rows, prev = [], None
    for f in sorted(RAW.glob("2*.parquet")):
        d = pd.Timestamp(f.stem)
        if d not in D or not pd.Timestamp(first) <= d <= pd.Timestamp(last):
            continue
        x, fri = pd.read_parquet(f), [z for z in q.fridays(d.year, d.year + 1) if z >= d][1]; x = x[x.fri == fri]; m = straddles(x, names) if len(x) else None
        t, end = D.get_loc(d), D.searchsorted(fri, side="right") - 1; old, prev = prev, (fri, t, m.set_index("j").iv) if m is not None else None
        if m is None or old is None or old[:2] != (fri, t - 1) or end - t < 7 or fri > D[-1] or fri > pd.Timestamp(last):
            continue
        m["seen"] = old[2].reindex(m.j).to_numpy(); j = m.j.to_numpy(); sure = good.get(d, set()); m = m[np.array([(s, e) in sure for s, e in zip(names[j], m.x)], bool) & (m.hs <= .125) & (m.iv > 0) & (m.seen > 0) & np.isfinite(X["h63"][t - 1, j]) & np.isfinite(X["h252"][t - 1, j])]; j = m.j.to_numpy()
        if len(m) < 30:
            continue
        rx, rt = M["rx"][t:end + 1][:, j].astype(float), np.nan_to_num(M["r"][t:end + 1][:, j]).astype(float); rx[0] = rt[0] = 0; S = m.S.to_numpy() * np.cumprod(1 + rx, 0); Dv = np.zeros(S.shape); Dv[1:] = S[:-1] * (rt - rx)[1:]; mid = m.mid.to_numpy()
        pay, traded = q.hedged(S, Dv, m.k.to_numpy(), m.iv.to_numpy(), np.asarray((D[end] - D[t:end + 1]).days), band); w = np.nan_to_num(np.clip(M["r"][t + 1:end + 1][:, j], -.5, .5))
        rows.append(pd.DataFrame({c: X[c][t - 1, j] for c in ("h21", "h63", "h252", "s21", "s63", "s252", "shock", "last", "month", "year")} | dict(t=int(f.stem), date=d, fri=fri, permno=names[j], n=end - t, y=pay / mid - 1, hs=m.hs.to_numpy(), traded=traded / mid, lev=m.S.to_numpy() / mid, mid=mid, iv=np.log(m.seen.to_numpy()), volume=m.volume.to_numpy(), oi=m.oi.to_numpy(), next=120., due=False, quake=3., rv=.5 * np.log(np.maximum((w ** 2).mean(0) * 252, 1e-4)))))
    Z = pd.concat(rows, ignore_index=True); Z["h21"] = Z.h21.fillna(Z.h63); Z["p_h21"], Z["p_h63"] = Z.h21, Z.h63
    for c, other in (("s21", "h21"), ("s63", "h63"), ("s252", "h252")):
        Z[c] = Z[c].fillna(Z[other])
    return Z
