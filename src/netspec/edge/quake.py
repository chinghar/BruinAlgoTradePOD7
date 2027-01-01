"""Heat and quakes in single-stock options. A stock's motion is heat (the size of its usual daily move, which relaxes to its own long-run level and is
conducted between product-market peers) plus quakes (earnings moves that come on schedule, and shocks that do not). After a quake the strain is released,
yet option prices stay hot for weeks. Hedged at-the-money straddles are bought where the priced energy is below the law and sold where it is above, and are
held to the monthly expiry. Rules: reports_quake/PREREG.md."""
import pathlib, threading, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, scipy.sparse as sp
from scipy.stats import norm
from netspec.edge import data, heat, seal

RAW = seal.ROOT / "data/v2/raw"; OPT = RAW / "quake"
SPAN, SHRINK, CAP, FLOOR, MARGIN, BAND = 8, .6, .05, 5, .2, .2   # years of teaching, caution factor, name cap a side, fewest names a side, margin on sold stock value, delta band
HEAT, LAW = ["h21", "h63", "h252", "p_h21", "p_h63"], ["budget", "shock memory", "quake due", "none due", "fall", "far"]
U = (np.pi / 2) ** .5                                            # mean absolute move of a normal variable times U is its standard deviation


# ---------------------------------------------------------------- option quotes
def fridays(y0, y1):
    return [pd.Timestamp(y, m, 1) + pd.Timedelta(days=(4 - pd.Timestamp(y, m, 1).weekday()) % 7 + 14) for y in range(y0, y1 + 1) for m in range(1, 13)]


def plan(y0, y1, days):
    """(day, friday): every trading day after one monthly expiry up to eight trading days before the next."""
    F, o = fridays(y0 - 1, y1 + 1), []
    for a, b in zip(F[:-1], F[1:]):
        i, j = days.searchsorted(a, side="right"), days.searchsorted(b, side="right"); o += [(days[k], b) for k in range(i, max(i, j - 7)) if y0 <= days[k].year <= y1]
    return o


def sql(d, f):
    ex = ",".join(f"'{(f + pd.Timedelta(days=k)).date()}'" for k in (-1, 0, 1))
    return f"""select secid::int secid, cp_flag cp, (strike_price / 1000)::real k, best_bid::real bid, best_offer::real ask, impl_volatility::real iv, delta::real dl, volume::int vol, open_interest::int oi
 from optionm.opprcd{d.year} where date = '{d.date()}' and exdate in ({ex}) and abs(delta) between 0.3 and 0.7 and best_bid > 0 and best_offer > best_bid and ss_flag = '0'"""


def pull(y0, y1, workers=5, far=False):
    """Near-the-money quotes of one monthly expiry, the front one or the one after it, one file a day (WRDS OptionMetrics)."""
    from podseven.data import connect
    out = FAR if far else OPT; out.mkdir(parents=True, exist_ok=True); loc = threading.local(); J = (plan_far if far else plan)(y0, y1, pd.DatetimeIndex(sorted(crsp(y0, y1, ["date"]).date.unique())))

    def one(a):
        d, f = a; p = out / f"{d:%Y%m%d}.parquet"
        if p.exists():
            return 0
        for k in range(6):
            try:
                if not hasattr(loc, "c"):
                    loc.c = connect().connection.connection
                q = pd.read_sql(sql(d, f), loc.c); q["fri"] = f; q.to_parquet(p, index=False, compression="zstd"); return len(q)
            except Exception as e:
                err = f"{d.date()} {str(e)[:90]}"; loc.__dict__.pop("c", None); time.sleep(5 * (k + 1))
        raise RuntimeError(err)
    with ThreadPoolExecutor(workers) as ex:
        return len(J), sum(ex.map(one, J))


# ---------------------------------------------------------------- what a stock shows by itself
def crsp(y0, y1, cols):
    """CRSP daily file; from 2025 on the new format, kept with the closing-auction data (common stocks only, so no share code there)."""
    o = [data.crsp_daily(y0, min(y1, 2024), cols)] if y0 <= 2024 else []
    return pd.concat(o + [pd.read_parquet(RAW / "kick" / f"crsp_{y}.parquet").assign(shrcd=11)[cols] for y in range(max(y0, 2025), y1 + 1)], ignore_index=True)


def moves(y0, y1):
    """Daily returns of optionable common stocks: total, price only (splits undone), and the day's median return of all common stocks."""
    lk = pd.read_parquet(RAW / "vol/link.parquet"); d = crsp(y0, y1, ["permno", "date", "prc", "ret", "shrcd"]).drop_duplicates(["permno", "date"]); d = d[d.shrcd.isin([10, 11])]; market = d.groupby("date").ret.median(); d = d[d.permno.isin(lk.permno)]
    R, px = d.pivot(index="date", columns="permno", values="ret"), d.pivot(index="date", columns="permno", values="prc").abs(); g = px / px.shift(1) - 1; g = g.where((np.log1p(R) - np.log1p(g)).abs() < .1, R)
    return R.index, R.columns.to_numpy(), dict(px=px.to_numpy("float32"), r=R.to_numpy("float32"), rx=np.nan_to_num(g.to_numpy("float32")), m=market.reindex(R.index).to_numpy("float32"))


def reports(D, names):
    """Earnings dates (I/B/E/S): index of the first trading day that can react, and the calendar day."""
    a = pd.concat([pd.read_parquet(p, columns=["ticker", "anndats", "anntims"]) for p in sorted((RAW / "ibes").glob("actu_*.parquet")) if "1973" not in p.name]); a = a[a.anndats <= D[-1]]
    il = pd.read_parquet(RAW / "ibes/ibcrsphist.parquet"); m = a.merge(il[il.score <= 2], on="ticker"); m = m[(m.anndats >= m.sdate) & (m.anndats <= m.edate.fillna(D[-1])) & m.permno.isin(names) & (m.anndats >= D[0])].drop_duplicates(["permno", "anndats"])
    late = (pd.to_timedelta(m.anntims.astype(str), errors="coerce") >= pd.Timedelta("16:00:00")).to_numpy(); i = D.searchsorted(m.anndats); i = np.where(late & (D[np.minimum(i, len(D) - 1)] == m.anndats.to_numpy()), i + 1, i)
    m = pd.DataFrame({"i": i, "j": np.searchsorted(names, m.permno), "day": m.anndats.to_numpy().astype("datetime64[D]").astype(int)}); return m[m.i < len(D)].sort_values(["j", "i"])


def roll(x, n, k):
    return pd.DataFrame(x).rolling(n, min_periods=k).mean().to_numpy("float32")


def states(D, names, M, E=None):
    """Day by stock arrays, each known at that day's close. h: log yearly heat from mean absolute moves, report days left out; s: the same from squares, all days; shock: memory of
    moves beyond three daily sd, fading with a ten-day time constant; last: days since a four-sd day; quake: usual size of an earnings move in units of daily heat; next: calendar days to the
    next report, expected one year after last year's."""
    rc = np.clip(M["r"], -.5, .5); e = rc - M["m"][:, None]; E = reports(D, names) if E is None else E; Q = np.zeros(rc.shape, bool); Q[E.i, E.j] = True; Q[1:] |= Q[:-1].copy(); A = np.where(Q, np.nan, np.abs(rc)) * U * 252 ** .5; X = {}
    for n, k in ((21, 10), (63, 30), (252, 150)):
        X[f"h{n}"] = np.log(np.maximum(roll(A, n, k), .01))
    for n, k in ((21, 15), (63, 40), (252, 180)):
        X[f"s{n}"] = np.log(np.maximum(np.sqrt(roll(rc ** 2, n, k) * 252), .01))
    sd = np.exp(X["h252"]) / 252 ** .5; z = np.zeros(rc.shape, "float32"); z[1:] = np.nan_to_num(np.abs(e[1:]) / sd[:-1]); over = np.clip(z - 3, 0, 9); X["shock"], X["last"] = np.zeros(rc.shape, "float32"), np.zeros(rc.shape, "float32"); c, q = np.zeros(rc.shape[1]), np.full(rc.shape[1], 250.)
    for t in range(len(D)):
        c = c * np.exp(-1 / 10) + over[t]; q = np.where(z[t] >= 4, 0, np.minimum(q + 1, 250)); X["shock"][t], X["last"][t] = np.log1p(c), q
    s = np.nancumsum(rc, 0); lag = lambda n: np.vstack([np.zeros((n, s.shape[1]), s.dtype), s[:-n]]); X["month"], X["year"] = np.clip(s - lag(21), -.5, .5), np.clip(s - lag(252), -1, 1)
    two = np.nan_to_num(e); two[:-1] += two[1:].copy(); X["quake"], X["next"] = np.full(rc.shape, np.nan, "float32"), np.full(rc.shape, np.inf, "float32"); today = D.to_numpy().astype("datetime64[D]").astype(int)
    for j, g in E.groupby("j"):
        i = g.i.to_numpy(); u = np.minimum(np.abs(two[i, j]) / sd[np.maximum(i - 1, 0), j], 12)
        for n in range(len(i)):
            w = u[max(0, n - 7):n + 1]; w = w[np.isfinite(w)]
            if len(w) >= 3:
                X["quake"][min(i[n] + 2, len(D)):(i[n + 1] + 2 if n + 1 < len(i) else len(D)), j] = np.sqrt((w ** 2).mean())
        a = np.sort(g.day.to_numpy()); k = np.searchsorted(a, today, side="right") - 1; newest = np.where(k >= 0, a[np.maximum(k, 0)], -10 ** 6); k = np.searchsorted(a, np.maximum(today - 364, newest + 45 - 364), side="right"); old = np.where(k < len(a), a[np.minimum(k, len(a) - 1)], 10 ** 7); X["next"][:, j] = np.where(old <= today, old + 364 - today, np.inf)
    return X


def neighbours(D, names, X, cols=("h21", "h63")):
    """Similarity-weighted mean heat of product-market peers (TNIC; network in force at the start of the year, taken from reports two years old)."""
    net = heat.load_network(); o = {"p_" + c: np.full(X[c].shape, np.nan, "float32") for c in cols}
    for y in sorted(set(D.year)):
        i = np.flatnonzero(D.year == y); live = np.flatnonzero(np.isfinite(X["h63"][i]).any(0)); W = sp.csr_matrix(heat.weights(names[live], D[i[0]], *net))
        for c in cols:
            B = X[c][np.ix_(i, live)]; ok = np.isfinite(B); num, den = (W @ np.where(ok, B, 0).T).T, (W @ ok.T.astype(float)).T; o["p_" + c][np.ix_(i, live)] = np.where(den > 0, num / np.maximum(den, 1e-12), np.nan)
    return o


# ---------------------------------------------------------------- straddles
def straddles(q, lk, names, px, d):
    """One straddle a stock: the strike nearest to the close, both legs quoted."""
    q = q.merge(lk, on="secid"); q = q[(q.sdate <= d) & (q.edate >= d)]; q["j"] = np.searchsorted(names, q.permno); q = q[q.j < len(names)]; q = q[names[q.j] == q.permno]; q["S"] = px[q.j].astype(float); c, p = (q[q.cp == s] for s in "CP")
    m = c.merge(p, on=["j", "secid", "k"], suffixes=("", "_p")); m["off"] = np.log(m.k / m.S).abs(); m = m[m.off < .05].sort_values(["score", "off"]).drop_duplicates("j"); m["mid"] = (m.bid + m.ask + m.bid_p + m.ask_p) / 2
    return pd.DataFrame({"j": m.j, "k": m.k, "S": m.S, "mid": m.mid, "hs": (m.ask - m.bid + m.ask_p - m.bid_p) / 2 / m.mid, "iv": np.where((m.iv > 0) & (m.iv_p > 0), (m.iv + m.iv_p) / 2, np.nan), "volume": np.minimum(m.vol, m.vol_p), "oi": np.minimum(m.oi, m.oi_p)}).reset_index(drop=True)


def hedged(S, D, K, iv, left, band):
    """Payoff at expiry less the gains of a stock hedge at the close, moved only when delta has drifted by more than `band`; and the stock traded, in dollars. S, D: closes and dividends, day by straddle."""
    s = iv * np.sqrt(np.maximum(left, 1e-9) / 365)[:, None]; dl = 2 * norm.cdf(np.log(S / K) / s + s / 2) - 1; h = np.empty(dl.shape); h[0] = c = dl[0]
    for u in range(1, len(dl) - 1):
        h[u] = c = np.where(np.abs(dl[u] - c) > band, dl[u], c)
    h[-1] = 0; return np.abs(S[-1] - K) - (h[:-1] * (S[1:] - S[:-1] + D[1:])).sum(0), (np.abs(np.diff(np.vstack([np.zeros(len(K)), h]), axis=0)) * S).sum(0)


def panel(y0, y1, first, last=None, raw=None, source=None, band=BAND):
    """Every straddle on every entry day. Features are those of the close before the entry day; the entry is at the day's closing quotes. raw: folder of quotes; source: `moves` or `moves_others`."""
    D, names, M = (source or moves)(y0, y1); X = states(D, names, M); X |= neighbours(D, names, X); lk, rows, prev = pd.read_parquet(RAW / "vol/link.parquet"), [], None
    for f in sorted((raw or OPT).glob("*.parquet")):
        d = pd.Timestamp(f.stem)
        if not pd.Timestamp(first) <= d <= min(D[-1], pd.Timestamp(last or D[-1])):
            continue
        q = pd.read_parquet(f)
        if not len(q):
            continue
        t, fri = D.get_loc(d), pd.Timestamp(q.fri.iloc[0]); end = D.searchsorted(fri, side="right") - 1; m = straddles(q.drop(columns="fri"), lk, names, M["px"][t], d); old, prev = prev, (fri, t, m.set_index("j").iv)
        if old is None or old[:2] != (fri, t - 1) or end - t < 7 or fri > D[-1]:
            continue                                             # the first day of a cycle only gives the signal
        m["seen"] = old[2].reindex(m.j).to_numpy(); j = m.j.to_numpy(); m = m[(m.hs <= .125) & (m.S >= 10) & (m.iv > 0) & (m.seen > 0) & np.isfinite(X["h63"][t - 1, j]) & np.isfinite(X["h252"][t - 1, j])]; j = m.j.to_numpy()
        if len(m) < 50:
            continue
        rx, rt = M["rx"][t:end + 1][:, j].astype(float), np.nan_to_num(M["r"][t:end + 1][:, j]).astype(float); rx[0] = rt[0] = 0; S = m.S.to_numpy() * np.cumprod(1 + rx, 0); Dv = np.zeros(S.shape); Dv[1:] = S[:-1] * (rt - rx)[1:]; left = np.asarray((D[end] - D[t:end + 1]).days); mid = m.mid.to_numpy()
        pay, traded = hedged(S, Dv, m.k.to_numpy(), m.iv.to_numpy(), left, band); nx = X["next"][t - 1, j] - (D[t] - D[t - 1]).days; quake = X["quake"][t - 1, j]; w = np.nan_to_num(np.clip(M["r"][t + 1:end + 1][:, j], -.5, .5))
        rows.append(pd.DataFrame({c: X[c][t - 1, j] for c in ("h21", "h63", "h252", "p_h21", "p_h63", "s21", "s63", "s252", "shock", "last", "month", "year")} | dict(t=int(f.stem), date=d, fri=fri, permno=names[j], n=end - t, y=pay / mid - 1, hs=m.hs.to_numpy(), traded=traded / mid, lev=m.S.to_numpy() / mid, mid=mid, iv=np.log(m.seen.to_numpy()), volume=m.volume.to_numpy(), oi=m.oi.to_numpy(), next=np.minimum(nx, 120), due=(nx > 0) & (nx <= left[0]), quake=np.where(np.isfinite(quake), quake, np.nanmedian(quake)), rv=.5 * np.log(np.maximum((w ** 2).mean(0) * 252, 1e-4)))))
    Z = pd.concat(rows, ignore_index=True)
    for c, other in (("h21", "h63"), ("p_h21", "h21"), ("p_h63", "h63"), ("s21", "h21"), ("s63", "h63"), ("s252", "h252")):
        Z[c] = Z[c].fillna(Z[other])
    return Z


# ---------------------------------------------------------------- the law
def budget(Z, past):
    """Log of the volatility the law expects until expiry over the volatility priced at the signal close. Heat is a regression on past windows of stock moves, without option prices; an expected report takes one
    and a half days out of the heat and puts one quake in."""
    X = Z[HEAT].to_numpy(float); X = np.column_stack([np.ones(len(X)), X]); k = past & ~Z.due.to_numpy(); w = np.linalg.lstsq(X[k], Z.rv.to_numpy(float)[k], rcond=None)[0]; h = X @ w
    return .5 * np.log(((Z.n - 1.5 * Z.due) * np.exp(2 * h) + Z.due * (Z.quake * np.exp(Z.h252)) ** 2) / Z.n) - Z.iv, w


def centred(x, t):
    return x - x.groupby(t).transform("mean")


def forces(Z, b):
    return centred(pd.DataFrame({"budget": b.clip(-.8, .25), "shock memory": Z.shock.clip(0, 1.5), "quake due": Z.due.astype(float), "none due": (Z.next > 60).astype(float), "fall": -Z.month.clip(-.4, 0), "far": Z.year.abs().clip(0, 1)}).astype(float), Z.t)


RIVALS = {"plain": lambda Z: {"gap 252": Z.s252 - Z.iv}, "known": lambda Z: {"gap 252": Z.s252 - Z.iv, "gap 63": Z.s63 - Z.iv, "gap 21": Z.s21 - Z.iv, "priced": Z.iv, "month": Z.month, "year": Z.year}}   # published predictors, all from squared returns


def walk(Z, years, rival=None):
    """Forecast of each straddle's return against the day's average. Every January all constants are refitted on the cycles that expired in the eight years before. `rival`: a published set of predictors in place of the law."""
    Y, y = Z.fri.dt.year.to_numpy(), centred(Z.y.clip(-1, 2), Z.t).to_numpy(float); out, W = pd.Series(np.nan, Z.index), {}
    for a in years:
        past, now = (Y < a) & (Y >= a - SPAN), Y == a
        if rival:
            X = centred(pd.DataFrame(RIVALS[rival](Z)).astype(float), Z.t); w0 = []
        else:
            b, w0 = budget(Z, past); X = forces(Z, b)
        A = X.to_numpy(); w = np.linalg.solve(A[past].T @ A[past], A[past].T @ y[past]); out[now] = A[now] @ w; W[a] = dict(zip(X.columns, w)) | {"heat": list(w0)}
    return out, W


def expected_trading(Z, years):
    """Stock dollars traded by the hedge per premium dollar: stock price over premium times the past mean for the days left."""
    Y, u, o = Z.fri.dt.year, Z.traded / Z.lev, pd.Series(np.nan, Z.index)
    for a in years:
        g = u[(Y < a) & (Y >= a - SPAN)].groupby(Z.n).mean(); k = Y == a; o[k] = Z.n[k].map(g).fillna(g.mean())
    return o * Z.lev


def book(Z, f, tx, half=.5, bp=5., cap=CAP, edge=1.):
    """Cycle by cycle result on one dollar of capital. Each entry day gets an equal share of the capital and buys and sells one dollar of premium per side, in proportion to how far the forecast beats the expected cost; capital is the
    premium bought plus 20% of the stock value behind the straddles sold. Costs: `half` of the quoted half-spread and `bp` on the stock traded."""
    q = pd.DataFrame({"t": Z.t, "fri": Z.fri, "f": SHRINK * f, "y": Z.y, "x": half * Z.hs + bp / 1e4 * tx, "c": half * Z.hs + bp / 1e4 * Z.traded, "m": MARGIN * Z.lev}); q["f"] = centred(q.f, q.t); q["a"] = (q.f.abs() - edge * q.x).clip(lower=0); q = q[q.a > 0]; q["buy"] = q.f > 0; G = [q.t, q.buy]
    q = q[q.groupby(G).a.transform("size") >= FLOOR]; G = [q.t, q.buy]; lim = np.maximum(cap, 1 / q.groupby(G).a.transform("size"))
    for _ in range(8):
        q["a"] = np.minimum(q.a / q.groupby(G).a.transform("sum"), lim)
    q["a"] /= q.groupby(G).a.transform("sum"); q = q[q.groupby("t").buy.transform("nunique") == 2]; s = np.where(q.buy, 1, -1); d = pd.DataFrame({"gross": s * q.a * q.y, "cost": q.a * q.c, "bought": np.where(q.buy, q.a * q.y, 0), "k": np.where(q.buy, 0, q.a * q.m), "n": 1}).groupby(q.t).sum(); days = Z.drop_duplicates("t").set_index("t").fri
    for c in ("gross", "cost", "bought"):
        d[c] /= 1 + d.k
    d = d.reindex(days.index).fillna(0).groupby(days).mean(); d["net"] = d.gross - d.cost; d.attrs["w"] = q.assign(w=s * q.a)[["w"]]; return d


def average(Z):
    """Mean return of all straddles, by cycle: the market price of volatility."""
    return Z.groupby(["fri", "t"]).y.mean().groupby("fri").mean()


# ---------------------------------------------------------------- version 2: second-month straddles, money follows opportunity (reports_quake/PREREG2.md)
FAR, BAND2, CAUTION, FULL = RAW / "quake_far", .4, .8, 3.5     # raw quotes of the second monthly expiry, delta band, factor on the forecast, capital behind one dollar of premium a side


def plan_far(y0, y1, days):
    """(day, friday after next): every trading day of a cycle with the monthly expiry that follows the next one."""
    F, o = fridays(y0 - 1, y1 + 1), []
    for a, b, c in zip(F[:-2], F[1:-1], F[2:]):
        o += [(days[k], c) for k in range(days.searchsorted(a, side="right"), days.searchsorted(b, side="right")) if y0 <= days[k].year <= y1]
    return o


def moves_others(y0, y1):
    """As `moves`, for every other US security with options: funds, foreign shares, property trusts."""
    d = pd.concat([pd.read_parquet(RAW / "kick" / f"crsp_others_{y}.parquet", columns=["permno", "date", "prc", "ret"]) for y in range(y0, y1 + 1)]).drop_duplicates(["permno", "date"]); m = crsp(y0, y1, ["date", "ret", "shrcd"]); m = m[m.shrcd.isin([10, 11])].groupby("date").ret.median(); d = d[d.permno.isin(pd.read_parquet(RAW / "vol/link.parquet").permno)]
    R, px = (d.pivot(index="date", columns="permno", values=c).reindex(m.index) for c in ("ret", "prc")); px = px.abs(); g = px / px.shift(1) - 1; g = g.where((np.log1p(R) - np.log1p(g)).abs() < .1, R); return R.index, R.columns.to_numpy(), dict(px=px.to_numpy("float32"), r=R.to_numpy("float32"), rx=np.nan_to_num(g.to_numpy("float32")), m=m.to_numpy("float32"))


def walk_from(Z, years, teacher, rival=None):
    """Forecasts for every row, constants from past cycles of the `teacher` rows alone. Z["T"] marks day and group: forecasts are against the group's average of the day."""
    Y, y, Q = Z.fri.dt.year.to_numpy(), centred(Z.y.clip(-1, 2), Z["T"]).to_numpy(float), Z.assign(t=Z["T"]); u = Z.traded / Z.lev; out, tx, W = pd.Series(np.nan, Z.index), pd.Series(np.nan, Z.index), {}
    for a in years:
        past, now = (Y < a) & (Y >= a - SPAN) & teacher, Y == a; X = centred(pd.DataFrame(RIVALS[rival](Z)).astype(float), Z["T"]) if rival else forces(Q, budget(Z, past)[0]); A = X.to_numpy(); w = np.linalg.solve(A[past].T @ A[past], A[past].T @ y[past]); out[now] = A[now] @ w; W[a] = dict(zip(X.columns, w)); g = u[past].groupby(Z.n[past]).mean(); tx[now] = Z.n[now].map(g).fillna(g.mean())
    return out, tx * Z.lev, W


def book_by_edge(Z, f, tx, half=.5, bp=5., cap=CAP, caution=CAUTION):
    """Position = forecast edge over the expected cost, at most 5% of a side; the larger side is scaled to the smaller, a side holds at most one dollar of premium; days with few chances stay mostly in cash. Each entry day has FULL dollars of capital."""
    q = pd.DataFrame({"t": Z.t, "fri": Z.fri, "f": centred(caution * f, Z["T"]), "y": Z.y, "x": half * Z.hs + bp / 1e4 * tx, "c": half * Z.hs + bp / 1e4 * Z.traded, "m": MARGIN * Z.lev}); q["a"] = (q.f.abs() - q.x).clip(0, cap); q = q[q.a > 0]; q["buy"] = q.f > 0; side = q.groupby(["t", "buy"]).a.sum().unstack().reindex(columns=[True, False]).fillna(0); full = side.min(axis=1).clip(upper=1)
    k = pd.Series(full.reindex(q.t).to_numpy() / side.to_numpy()[side.index.get_indexer(q.t), np.where(q.buy, 0, 1)], q.index); q["a"] *= k; need = full + (q.a * q.m).where(~q.buy, 0).groupby(q.t).sum(); q["a"] *= q.t.map(FULL / need.clip(lower=FULL)); s = np.where(q.buy, 1, -1); days = Z.drop_duplicates("t").set_index("t").fri
    d = pd.DataFrame({"gross": s * q.a * q.y / FULL, "cost": q.a * q.c / FULL, "bought": np.where(q.buy, q.a * q.y, 0) / FULL, "n": 1., "used": np.where(q.buy, q.a, 0)}).groupby(q.t).sum().reindex(days.index).fillna(0).groupby(days).mean(); d["net"] = d.gross - d.cost; d.attrs["w"] = q.assign(w=s * q.a)[["w"]]; return d
