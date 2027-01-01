"""Ring-down after the closing auction on the peer network (reports_kick/PREREG.md)."""
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from . import seal

RAW = seal.ROOT / "data" / "v2" / "raw" / "kick"


KIND = {"stocks": "shrcd in (10, 11) and exchcd in (1, 2, 3)", "others": "shrcd not in (10, 11) and exchcd in (1, 2, 3, 4, 5)"}  # others: funds, foreign and depositary shares, property trusts, units


def _year(a):
    """Quotes and auction prints per stock and day from the WRDS intraday table, joined to CRSP by ticker. For the others also the CRSP daily rows, which are not on disk yet."""
    from podseven.data import connect, query
    y, kind = a; tag = "" if kind == "stocks" else "others_"; f = RAW / f"iid_{tag}{y}.parquet"
    if not f.exists():
        db = connect()
        d = query(db, f"""select date, sym_root sym, nbb_after_open::real ob, nbo_after_open::real oa, nbb_1pm::real mb, nbo_1pm::real ma, nbb_4pm::real cb, nbo_4pm::real ca, cprc::real cprc, csize::real csize, oprc::real oprc, osize::real osize,
            total_dollar_m::real dv, buy_dv_lr::real buy, sell_dv_lr::real sell from taqm_{y}.wrds_iid_{y} where total_dollar_m > 1e7 and sym_suffix is null and nbb_4pm > 0 and nbo_4pm > nbb_4pm""", ["date"])
        n = query(db, f"select permno, namedt, nameendt, ticker, shrcd, exchcd, siccd from crsp.dsenames where namedt <= '{y}-12-31' and nameendt >= '{y}-01-01' and ticker is not null and {KIND[kind]}", ["namedt", "nameendt"])
        d = d.merge(n, left_on="sym", right_on="ticker"); d = d[(d.date >= d.namedt) & (d.date <= d.nameendt)].drop(columns=["namedt", "nameendt", "ticker"] + ["shrcd"] * (kind == "stocks")).drop_duplicates(["date", "sym"], keep=False)
        if kind == "others":
            query(db, f"select permno, date, prc, ret, vol, shrout from crsp.dsf where date between '{y}-01-01' and '{y}-12-31' and permno in ({','.join(str(int(p)) for p in d.permno.unique())})", ["date"]).to_parquet(RAW / f"crsp_others_{y}.parquet")
        db.close(); d.to_parquet(f)
    return y, len(pd.read_parquet(f, columns=["date"]))


def pull(y0, y1, kind="stocks", workers=4):
    RAW.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers) as ex:
        for r in ex.map(_year, [(y, kind) for y in range(y0, y1 + 1)]):
            print(*r, flush=True)


def _anchor(a):
    """Best bid and offer of every stock as of 15:59:50, from the raw quote table of each day."""
    from podseven.data import connect, query
    for i in range(10):
        try:
            db = connect(); break
        except EOFError:  # the server refuses a login while it still counts closed sessions; wait and try again
            time.sleep(15)
    bad = []; db.connection.connection.cursor().execute("set columnar.qual_pushdown_correlation_threshold = 0")  # lets the server skip blocks outside the time window; same answer, a fifth of the time
    for d in a:
        f = RAW / "anchor" / f"{d}.parquet"
        if f.exists():
            continue
        try:
            query(db, f"""select sym_root sym, (array_agg(best_bid order by time_m desc))[1]::real b, (array_agg(best_ask order by time_m desc))[1]::real a from taqm_{d[:4]}.complete_nbbo_{d}
                where time_m >= '15:58:00' and time_m < '15:59:50' and sym_suffix is null and best_bid > 0 and best_ask > best_bid group by 1""").to_parquet(f)
        except Exception as e:  # one bad table must not lose the block; the day stays missing and is counted
            db.connection.connection.rollback(); bad.append((d, type(e).__name__))
    db.close(); return bad


def pull_anchor(days, workers=4):
    (RAW / "anchor").mkdir(parents=True, exist_ok=True); days = [d for d in days if not (RAW / "anchor" / f"{d}.parquet").exists()]; n = 20; B = [days[i:i + n] for i in range(0, len(days), n)]
    with ProcessPoolExecutor(workers) as ex:
        for i, bad in enumerate(ex.map(_anchor, B)):
            print("blocks", i + 1, "of", len(B), "missing", bad, flush=True)


# ---------------------------------------------------------------- panel
MOVES = ("aft", "mor", "on")


def half_days(D):
    """Sessions that end at 13:00: July 3, the day after Thanksgiving, December 24."""
    D = pd.DatetimeIndex(D); th = (D.month == 11) & (D.dayofweek == 4) & (D.day >= 23) & (D.day <= 29); jul = (D.month == 7) & (D.day == 3); return th | jul | ((D.month == 12) & (D.day == 24))


ADVMIN = 2.5e7


def load(y0, y1, kind="stocks"):
    """Frames by day and stock. Only stocks that never reach the volume floor are left out, so nothing tradable is dropped with later knowledge."""
    tag = "" if kind == "stocks" else "others_"; crsp = lambda y: RAW / f"crsp_{tag}{y}.parquet" if kind == "others" or y > 2024 else seal.ROOT / f"data/v2/raw/crsp_{y}.parquet"
    q = pd.concat([pd.read_parquet(RAW / f"iid_{tag}{y}.parquet") for y in range(y0, y1 + 1)]).drop_duplicates(["date", "permno"]); n = q.groupby("permno").dv.max(); ids = pd.Index(sorted(n[n >= .8 * ADVMIN].index))
    r = pd.concat([pd.read_parquet(crsp(y), columns=["permno", "date", "prc", "ret", "vol", "shrout"], filters=[("permno", "in", list(ids))]) for y in range(y0 - 1, y1 + 1) if crsp(y).exists()]).drop_duplicates(["date", "permno"])
    D = pd.DatetimeIndex(sorted(r.date.unique())); g = lambda t, c, i: t.pivot(index="date", columns="permno", values=c).reindex(index=D, columns=i).astype("float64")
    adv = (g(r, "prc", ids).abs() * g(r, "vol", ids)).rolling(21, min_periods=15).mean(); ids = ids[(adv >= ADVMIN).any().to_numpy()]; q, r = q[q.permno.isin(ids)], r[r.permno.isin(ids)]
    F = {k: g(q, k, ids) for k in ("ob", "oa", "mb", "ma", "cb", "ca", "cprc", "csize", "exchcd")}; F.update(prc=g(r, "prc", ids), ret=g(r, "ret", ids), vol=g(r, "vol", ids), sho=g(r, "shrout", ids)); F["ret"] = delist(F["ret"], y1)
    return F, D, ids


def delist(R, y1):
    """Delisting return on the day after the last trade; -30% if CRSP has none and the stock was dropped for cause."""
    d = pd.concat([pd.read_parquet(seal.ROOT / f"data/v2/raw/crsp_dsedelist_{k}.parquet") for k in (["dev"] if y1 <= 2012 else ["dev", "val"])]).drop_duplicates("permno", keep="last"); d = d[d.permno.isin(R.columns)]; d["dlret"] = d.dlret.fillna(d.dlstcd.between(400, 599) * -.3)
    for p, t, x in zip(d.permno, d.dlstdt, d.dlret):
        i = R.index.searchsorted(t, "right")
        if i < len(R) and R[p].iloc[i:].isna().all():
            R.iloc[i, R.columns.get_loc(p)] = x
    return R


def panel(F, D, ids):
    """Everything in row t is known at 16:00 of day t, except the kick and close, which the ladder conditions on."""
    mid = lambda b, a: ((b + a) / 2).where((b > 0) & (a >= b)); C, M, O = mid(F["cb"], F["ca"]), mid(F["mb"], F["ma"]), mid(F["ob"], F["oa"]); P = F["prc"].abs().where(F["prc"] > 0); R = F["ret"]
    X = dict(k=P / C - 1, aft=C / M - 1, mor=M / O - 1, on=(1 + R) / (P / O) - 1); X = {n: x.where(x.abs() < .3) for n, x in X.items()}
    adv = (F["prc"].abs() * F["vol"]).rolling(21, min_periods=15).mean().shift(); sd = R.clip(-.25, .25).rolling(60, min_periods=40).std().shift().clip(lower=.005); half = pd.Series(half_days(D), D)
    ok = (adv >= ADVMIN) & (F["prc"].abs().shift() >= 5) & ((F["ca"] - F["cb"]) / C <= .005) & X["k"].notna() & sd.notna(); ok[half.to_numpy()] = False
    ok &= ((F["csize"] > 0) & ((F["cprc"] - P).abs() < .006)).to_numpy() | (D.year < 2010)[:, None]  # no print, no fill; before 2010 most NYSE prints are not marked in the file
    ex = F["exchcd"].ffill(); cap = (F["prc"].abs() * F["sho"]).shift() * 1e3; nas, big = (ex == 3), (cap > 3e9)
    a = pd.DataFrame(np.where(nas, np.where(big, .67, .82), np.where(big, .16, .20)), D, ids); b = pd.DataFrame(np.where(big, .99, np.where(nas, 1.21, 1.29)), D, ids)
    auc = (F["csize"] * F["prc"].abs()).where(F["csize"] > 0).rolling(21, min_periods=5).median().shift()
    return dict(days=D, ids=ids, X=X, k=X["k"], R=R, P=P, ok=ok, sd=sd, adv=adv, half=half, auc=auc, imp=(a + b * sd * 252 ** .5) / 100 / adv ** .5)


def peers(P, k=10, X=None, moves=MOVES, lim=.1):
    """Gap of each move to the k most correlated stocks, network rebuilt each month on earlier days."""
    X = X or P["X"]
    D, ok, R = P["days"], P["ok"].to_numpy(), P["R"]; E = R.sub(R.where(P["ok"]).mean(axis=1), axis=0).clip(-.15, .15).fillna(0.0).to_numpy(); G = {m: np.full(ok.shape, np.nan) for m in moves}
    Z = {m: X[m].sub(X[m].where(P["ok"]).mean(axis=1), axis=0).clip(-lim, lim).to_numpy() for m in moves}; st = np.flatnonzero(np.r_[True, D.month[1:] != D.month[:-1]])
    for a, b in zip(st, np.r_[st[1:], len(D)]):
        c = np.flatnonzero(ok[max(a - 21, 0):b].any(0))
        if a < 120 or len(c) < 50:
            continue
        e = E[max(a - 250, 0):a][:, c]; e = (e - e.mean(0)) / np.maximum(e.std(0), 1e-9); K = e.T @ e; np.fill_diagonal(K, -np.inf); W = np.zeros_like(K); W[np.arange(len(c))[:, None], np.argpartition(-K, k, axis=1)[:, :k]] = 1.0
        for m in moves:
            z = Z[m][a:b][:, c]; f = np.isfinite(z) & ok[a:b][:, c]; n = f @ W.T; G[m][a:b, c] = np.where(n >= 3, np.nan_to_num(z) - (np.where(f, z, 0.0) @ W.T) / np.maximum(n, 1), np.nan)
    return {m: pd.DataFrame(g, D, P["ids"]) for m, g in G.items()}


NAMES, OWN = ("el", "pl", "aft", "mor", "on", "kl"), ("el", "pl")
YIELD = .3  # elastic limit of a kick, in daily standard deviations


NOISE = .0229  # size of the last ten seconds' news, in daily standard deviations (measured on sampled days of 2010-2012)


def states(P, G, base=None, noise=0.0):
    """What a forecast may use: the kick up to its elastic limit, the part beyond it, gaps to peers, and yesterday's kick, taken from `base` (the 16:00 quote), which is known by now.
    noise > 0: the kick is measured from an earlier quote and so holds some news; a Wiener filter keeps the share that is usually displacement, judged by the stock's own past 60 kicks."""
    k = lambda Q: Q["k"].clip(-.03, .03); b, x = base or P, k(P); e = x.clip(-YIELD * P["sd"], YIELD * P["sd"]); w = 1.0
    if noise:
        v = k(b).pow(2).rolling(60, min_periods=20).mean().shift(); w = (v / (v + (noise * P["sd"]) ** 2)).fillna(.5)
    return {"k": x, "el": e * w, "pl": (x - e) * w, "kl": k(b).shift().where(b["ok"].shift(fill_value=False), 0.0), **G}


def week(P, w=5):
    """Gap to peers built up over the past week (daily returns up to yesterday, scaled to one day's size)."""
    e = P["R"].sub(P["R"].where(P["ok"]).mean(axis=1), axis=0).clip(-.15, .15); return peers(P, X={"week": e.rolling(w, min_periods=int(w * .6)).mean().shift() * w ** .5}, moves=("week",), lim=.3)


def temperature(P):
    """Mean square kick of the past five days, in units of each stock's own variance, over its usual level (median of 250 days). Never below 1. Risk is charged in proportion."""
    a = ((P["k"].clip(-.03, .03) / P["sd"]) ** 2).where(P["ok"]).mean(axis=1); return (a.rolling(5, min_periods=3).mean().shift() / a.rolling(250, min_periods=60).median().shift()).clip(lower=1).fillna(1.0).to_numpy()


def fit(P, S, names, years):
    """Next close-to-close return against the average stock. Pooled least squares weighted by 1/variance, one fit for each year on all earlier days."""
    ok, R, D = P["ok"], P["R"], P["days"]; y = R.shift(-1); y = y.sub(y.where(ok).mean(axis=1), axis=0).to_numpy(); s = P["sd"].to_numpy(); yr = D.year.to_numpy(); V = np.stack([np.nan_to_num(S[n].to_numpy()) for n in names], -1); o = ok.to_numpy(); B = {}
    for t in years:
        h = o & np.isfinite(y) & (yr < t)[:, None]; h[np.flatnonzero(yr < t)[-1]] = False  # the outcome of the last day of the year is not known yet
        w = 1 / s[h]; A = V[h] * w[:, None]; B[t] = np.linalg.solve(A.T @ A, A.T @ np.clip(y[h] * w, -5, 5))
    return B


def predict(P, S, names, B):
    yr = P["days"].year.to_numpy(); f = np.full(P["ok"].shape, np.nan)
    for t, b in B.items():
        j = np.flatnonzero(yr == t); f[j] = np.stack([np.nan_to_num(S[n].to_numpy()[j]) for n in names], -1) @ b
    return np.where(P["ok"].to_numpy(), f, np.nan)


def anchored(F, D, ids, kind="stocks"):
    """The same quotes as of 15:59:50, on the days that have been pulled; other days become empty."""
    at = lambda y: RAW / f"iid_{'' if kind == 'stocks' else 'others_'}{y}.parquet"; sym = {y: pd.read_parquet(at(y), columns=["date", "sym", "permno"]) for y in sorted({d.year for d in D if at(d.year).exists()})}; out = []
    for d in D:
        f = RAW / "anchor" / f"{d:%Y%m%d}.parquet"
        if f.exists():
            z = sym[d.year]; out.append(pd.read_parquet(f).merge(z[z.date == d], on="sym"))
    q = pd.concat(out).drop_duplicates(["date", "permno"]); g = lambda c: q.pivot(index="date", columns="permno", values=c).reindex(index=D, columns=ids).astype("float64"); return {**F, "cb": g("b"), "ca": g("a")}, pd.DatetimeIndex(sorted(q.date.unique()))


def ladder(m, h, fee, imp, var, lo, hi, leave=1.0, n=45):
    """Position in [lo, hi] that maximizes m q - cost of trading from h to q - leave x cost of trading q back to zero - var q^2 / 2, stock by stock (concave: golden section)."""
    c = lambda x: fee * np.abs(x) + imp * np.abs(x) ** 1.5; g = lambda q: m * q - c(q - h) - leave * c(q) - .5 * var * q * q; L, H, r = lo, hi, (5 ** .5 - 1) / 2
    for _ in range(n):
        a, b = H - r * (H - L), L + r * (H - L); u = g(a) > g(b); H, L = np.where(u, b, H), np.where(u, L, a)
    q = (L + H) / 2
    for z in (np.clip(0.0, lo, hi), h):  # the kinks: flat, and no trade
        q = np.where(g(z) >= g(q), z, q)
    return q


def betas(P, spy):
    r, S = P["R"].clip(-.15, .15), spy.reindex(P["days"]).fillna(0.0); m = lambda x: x.rolling(250, min_periods=60).mean(); return m(r.mul(S, axis=0)).sub(m(r).mul(m(S), axis=0)).div(S.rolling(250, min_periods=60).var(), axis=0).shift().clip(-4, 4).fillna(1.0).to_numpy()


def backtest(P, f, spy, a, b, beta, capital=5e7, risk=20.0, leave=1.0, mult=1.0, fee=1e-4, tick=.0025, fin=.005, hedge=5e-5, share=.01, top=.03, offset=True, heat=None, detail=False):
    """Dollars. One auction a day: trade from h to q at the close of t, earn the next close-to-close return, rows labelled t+1. offset: buy only below the last quote, sell only above it."""
    D = P["days"]; R, ok, sd, auc, x, half = (P[k].to_numpy() for k in ("R", "ok", "sd", "auc", "k", "half")); px, adv, imp = (P[k].ffill().to_numpy() for k in ("P", "adv", "imp")); s = spy.reindex(D).fillna(0.0).to_numpy()
    h, N0, rows, keep = np.zeros(R.shape[1]), 0.0, [], []; end = np.where(np.isfinite(R), np.arange(len(D))[:, None], -1).max(0); end[end >= len(D) - 10] = len(D)
    for t in np.flatnonzero((D >= pd.Timestamp(a)) & (D < pd.Timestamp(b))):
        q, j = h.copy(), np.flatnonzero(((ok[t] & np.isfinite(f[t])) | (h != 0)) & np.isfinite(R[t]) & np.isfinite(px[t]) & np.isfinite(imp[t])); c = np.zeros(len(h)); c[j] = fee + tick / px[t, j]
        if t + 1 >= len(D):
            break
        if not half[t] and len(j):
            o = ok[t, j] & np.isfinite(f[t, j]); lim = np.fmin(share * adv[t, j], np.where(np.isfinite(auc[t, j]), .1 * auc[t, j], np.inf)); cap = top * capital; lo, hi = np.maximum(h[j] - lim, np.minimum(-cap, h[j])), np.minimum(h[j] + lim, np.maximum(cap, h[j]))
            if offset:
                lo, hi = np.where(x[t, j] < 0, h[j], lo), np.where(x[t, j] > 0, h[j], hi)
            lo, hi = np.where(o, lo, np.minimum(h[j], 0)), np.where(o, hi, np.maximum(h[j], 0))  # a stock that left the universe is sold at the market
            q[j] = ladder(np.where(o, np.nan_to_num(f[t, j]), 0.0), h[j], c[j] + fin / 504, imp[t, j], risk * (1.0 if heat is None else heat[t]) * np.nan_to_num(sd[t, j], nan=.03) ** 2 / capital, lo, hi, np.where(o, leave, 1.0))
        d = np.abs(q - h); N = -(beta[t] * q).sum(); fees, hit = (c * d).sum(), (np.nan_to_num(imp[t]) * d ** 1.5).sum(); y = np.nan_to_num(R[t + 1]); cost = mult * (fees + hit + fin / 252 * np.abs(q).sum() + hedge * abs(N - N0)); g = q @ y + N * s[t + 1]
        rows.append((D[t + 1], g / capital, cost / capital, mult * hit / capital, d.sum() / capital, np.abs(q).sum() / capital, N / capital, (q != 0).sum(), np.abs(q).max() / capital, q.clip(min=0) @ y / capital, q.clip(max=0) @ y / capital))
        if detail:
            z = np.flatnonzero((q != 0) | (d > 0)); keep.append(pd.DataFrame(dict(day=D[t], permno=P["ids"][z], h=h[z], q=q[z], k=x[t, z], y=y[z], adv=adv[t, z], cost=(c * d + np.nan_to_num(imp[t]) * d ** 1.5)[z])))
        h = q * (1 + y); h[end <= t + 1] = 0.0; N0 = N * (1 + s[t + 1])
    o = pd.DataFrame(rows, columns="date gross cost impact to lev hedge held maxw long short".split()).set_index("date"); o["net"] = o.gross - o.cost; return (o, pd.concat(keep)) if detail else o


if __name__ == "__main__":
    if sys.argv[1] == "anchor":
        D = pd.concat([pd.read_parquet(RAW / f"iid_{y}.parquet", columns=["date"]) for y in range(int(sys.argv[2]), int(sys.argv[3]) + 1)]).date.drop_duplicates().sort_values(); D = D[~half_days(D)].dt.strftime("%Y%m%d").tolist()
        pull_anchor(list(np.random.default_rng(31).permutation(D)))
    else:
        pull(int(sys.argv[1]), int(sys.argv[2]), *sys.argv[3:4], **({"workers": int(sys.argv[4])} if len(sys.argv) > 4 else {}))
