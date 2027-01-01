"""The two clocks of a stock (reports_clocks/PREREG.md). Share clock: share of the day's shares traded so far. Trade clock: share of the day's trades so far.
Their distance tells which moves last, their price gap which way the price still has to go. Measured to 15:40, traded in the closing auction."""
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from . import engine, seal

RAW = seal.ROOT / "data" / "v2" / "raw"
TAPE = RAW / "sound"
LAST = 36  # ten-minute blocks since 9:30; block 36 ends at 15:40
HALFHOUR = np.array([0] + [1 + (b - 1) // 3 for b in range(1, LAST + 1)])  # first ten minutes alone, then twelve half-hours
MINP, MINV = 5.0, 5e6  # price and average dollar volume a stock needs


# ---------------------------------------------------------------- data
def names(y0, y1):
    """Ticker, permno, exchange of every day's candidates (a little wider than the traded universe)."""
    from podseven.data import connect, query
    f = RAW / "sound_names.parquet"
    if not f.exists():
        db = connect(); query(db, "select permno, namedt, nameendt, ticker, exchcd from crsp.dsenames where shrcd in (10, 11) and exchcd in (1, 2, 3) and ticker is not null and nameendt >= '2003-01-01'", ["namedt", "nameendt"]).to_parquet(f); db.close()
    n = pd.read_parquet(f); o = daily(y0 - 1, y1); pv = lambda c: o.pivot(index="date", columns="permno", values=c).astype("float64")
    ok = (pv("dv").fillna(0).rolling(21, min_periods=10).mean().shift() >= .8 * MINV) & (pv("prc").shift() >= .8 * MINP); d = ok.stack(); d = d[d].index.to_frame(index=False)
    m = d.merge(n, on="permno"); m = m[(m.date >= m.namedt) & (m.date <= m.nameendt) & (m.date.dt.year >= y0)]; return m[["date", "ticker", "permno", "exchcd"]].drop_duplicates(["date", "ticker"], keep=False)


def sql(day, tickers):
    """Trades of 100 shares and more (smaller ones are on the tape only since December 2013), without large special prints."""
    t = ",".join("'" + x.replace("'", "''") + "'" for x in tickers)
    return f"""select sym_root sym, floor(date_part('epoch', time_m) / 600)::int - 57 b, count(*)::int n, avg(price::float8)::real p, sum(size::float8)::real v, (sum(price::float8 * size) / sum(size::float8))::real vw from taqm_{day[:4]}.ctm_{day}
        where time_m >= '09:30:00' and time_m < '16:00:00' and sym_suffix is null and tr_corr = '00' and price > 0 and size >= 100 and (size < 5000 or coalesce(tr_scond, '') !~ '[BGHLMNOPQRTUVWZ4567]') and sym_root = any(array[{t}]) group by 1, 2"""


def pull(y0, y1, workers=5):
    from podseven.data import connect
    TAPE.mkdir(parents=True, exist_ok=True); u = {d.strftime("%Y%m%d"): sorted(g) for d, g in names(y0, y1).groupby("date").ticker}; J = [d for d in u if not (TAPE / f"{d}.parquet").exists()]; loc = threading.local(); print(len(J), "days to pull", flush=True)

    def one(d):
        for k in range(8):
            try:
                if not hasattr(loc, "c"):
                    loc.c = connect().connection.connection; loc.c.cursor().execute("set columnar.qual_pushdown_correlation_threshold = 0; set work_mem = '512MB'")
                pd.read_sql(sql(d, u[d]), loc.c).sort_values(["sym", "b"]).to_parquet(TAPE / f"{d}.parquet", index=False, compression="zstd"); return d, "ok"
            except Exception as e:  # a lost or refused connection: wait and try again; a day that keeps failing is counted
                err = str(e)[:120].replace("\n", " "); loc.__dict__.pop("c", None); time.sleep(8 * (k + 1))
        return d, err
    t = time.time()
    with ThreadPoolExecutor(workers) as ex:
        for i, (d, r) in enumerate(ex.map(one, J)):
            if r != "ok" or i % 50 == 0:
                print(i, d, r, round(time.time() - t), flush=True)


def daily(y0, y1):
    return pd.concat([pd.read_parquet(RAW / f"engine/open_{y}.parquet") for y in range(max(y0, 2004), y1 + 1)]).drop_duplicates(["date", "permno"])


# ---------------------------------------------------------------- the two clocks
def clocks(d):
    """One day of blocks -> per ticker: distance of the clocks, move, arm, same-moment gap. Logs of prices; not yet in units of volatility."""
    d = d[(d.b <= LAST) & (d.n > 0) & (d.v > 0)]; sym, j = np.unique(d.sym.to_numpy(), return_inverse=True); b = d.b.to_numpy(int); n, v, p, w = (d[c].to_numpy(float) for c in ("n", "v", "p", "vw"))
    tab = lambda x, k, B: np.bincount(j * B + k, weights=x, minlength=len(sym) * B).reshape(len(sym), B); h = HALFHOUR[b]; N, V, A = tab(n, h, 13), tab(v, h, 13), tab(n * p, h, 13); Nt, Vt = N.sum(1), V.sum(1)
    with np.errstate(all="ignore"):
        dist = np.abs(V / Vt[:, None] - N / Nt[:, None]).sum(1); move = np.log(A[:, -1] / N[:, -1]) - np.log(A[:, 0] / N[:, 0]); lp = np.log(p); arm = np.bincount(j, weights=(n / Nt[j] - v / Vt[j]) * lp); gap = np.bincount(j, weights=v * np.log(p / w)) / Vt
    return pd.DataFrame({"sym": sym, "dist": dist, "move": move, "arm": arm, "gap": gap})[(N > 0).all(1)]


def panel(y0, y1, tape=True):
    """Arrays day x stock. Everything in row t but ret, and the closing price used for the fill, is known at 15:40 of day t."""
    o = daily(y0 - 1, y1); k = o[(o.dv > MINV) & (o.prc >= MINP)].groupby("permno").size(); ids = pd.Index(sorted(k[k >= 20].index)); o = o[o.permno.isin(ids)]
    r = pd.concat([pd.read_parquet(RAW / f"crsp_{y}.parquet", columns=["permno", "date", "ret"], filters=[("permno", "in", list(ids))]) for y in range(max(y0 - 1, 2004), y1 + 1)]).drop_duplicates(["date", "permno"]); D = pd.DatetimeIndex(sorted(r.date.unique()))
    g = lambda t, c: t.pivot(index="date", columns="permno", values=c).reindex(index=D, columns=ids).astype("float64"); ret, prc, dv, cap = g(r, "ret"), g(o, "prc"), g(o, "dv").fillna(0.0), g(o, "cap")
    P = engine.panel(g(o, "open"), prc, ret, dv, cap, o.drop_duplicates("permno").set_index("permno").sic.reindex(ids)); adv = dv.rolling(21, min_periods=15).mean().shift()
    P["ok"] = (prc >= MINP).shift(fill_value=False) & (adv >= MINV) & (ret.notna().rolling(126).sum().shift() >= 120); ok = P["ok"].to_numpy(bool); c = ret.clip(-.25, .25); sd = c.rolling(60, min_periods=40).std().shift().clip(lower=.005)
    mk = c.where(P["ok"]).mean(axis=1); m = lambda x: x.rolling(250, min_periods=60).mean().shift(); beta = (m(c.mul(mk, axis=0)) - m(c).mul(m(mk), axis=0)).div((m(mk ** 2) - m(mk) ** 2).clip(lower=1e-9), axis=0).clip(-1, 4).fillna(1.0)
    nm = names(y0, y1); nm = nm[nm.permno.isin(ids)]; ex = nm.pivot_table(index="date", columns="permno", values="exchcd", aggfunc="first").reindex(index=D, columns=ids).ffill().to_numpy(); big = np.exp(P["cap"].to_numpy()) > 3e6
    Q = dict(days=D, ids=ids, ok=ok, sd=sd.to_numpy(), ret=ret.fillna(0.0).to_numpy(), px=prc.where(prc > 0, 20.0).fillna(20.0).to_numpy(), adv=adv.to_numpy(), E=np.nan_to_num(engine.exposures(P)).astype("float32"), beta=beta.to_numpy("float32"), sic=pd.factorize((P["sic"].fillna(9999) // 100).to_numpy().astype(int))[0],
             imp=np.where(ex == 3, np.where(big, 10.2, 12.5), np.where(big, 4.5, 7.4)) / 1e4 / np.sqrt(.01 * np.maximum(adv.to_numpy(), 1e6)))
    for x in ("dist", "move", "arm", "gap"):
        Q[x] = np.full(ok.shape, np.nan, "float32")
    days = []
    for t, d in enumerate(D):
        f = TAPE / f"{d:%Y%m%d}.parquet"
        if tape and f.exists():
            days.append(t); z = clocks(pd.read_parquet(f)).merge(nm[nm.date == d], left_on="sym", right_on="ticker"); i = ids.get_indexer(z.permno)
            for x in ("dist", "move", "arm", "gap"):
                Q[x][t, i] = z[x]
    Q["taped"] = np.array(days); return Q


# ---------------------------------------------------------------- signal and book
W = dict(own=.02, slip=.02, lag=.045, arm=.45, gap=1.5)  # pooled regression on design years, returns to day 10
CLIP = dict(move=6.0, arm=.15, gap=.05)  # in daily standard deviations
PLAIN = dict(own=.02, slip=0.0, lag=0.0, arm=.45, gap=0.0)  # what was known before: one-day reversal and the average price bias
MODELS = {"FULL": W, "PLAIN": PLAIN}
HALF = 10  # days
CALM = .02  # daily volatility of the middle stock at which the book holds its full size


def split(y, t, Q):
    """Residual of y on industry means, traits and beta across the stocks with data on day t."""
    j = np.flatnonzero(Q["ok"][t] & np.isfinite(y) & np.isfinite(Q["sd"][t])); r = np.full(len(y), np.nan)
    if len(j) < 200:
        return r
    g = Q["sic"][j]; c = np.maximum(np.bincount(g), 1); dm = lambda q: q - (np.bincount(g, weights=q) / c)[g]; F = np.column_stack([Q["E"][t, j], Q["beta"][t, j]]).astype(float); F = np.column_stack([dm(f) for f in F.T]); F = F[:, F.std(0) > 1e-9]; z = dm(y[j]); r[j] = z - F @ np.linalg.lstsq(F, z, rcond=None)[0]; return r


def signal(Q, w=W):
    """Expected later move in daily standard deviations, one row per taped day."""
    S = np.zeros(Q["ok"].shape)
    for t in Q["taped"]:
        sd = Q["sd"][t]; u = Q["ok"][t] & np.isfinite(Q["dist"][t]); m = np.where(u, np.clip(Q["move"][t] / sd, -CLIP["move"], CLIP["move"]), np.nan); own = split(m, t, Q); q = Q["dist"][t] / np.nanmean(np.where(u, Q["dist"][t], np.nan)) - 1; s = w["slip"] * own * q - w["own"] * own + w["lag"] * (m - own) * q
        for k in ("arm", "gap"):
            s = s + w[k] * split(np.where(u, np.clip(Q[k][t] / sd, -CLIP[k], CLIP[k]), np.nan), t, Q)
        S[t] = np.nan_to_num(s)
    return S


def fade(S, half=HALF):
    L = np.zeros_like(S); a = .5 ** (1 / half)
    for t in range(len(S)):
        L[t] = (a * L[t - 1] if t else 0) + S[t]
    return L


def target(Q, L, capital=1e7, gross=2.0, top=.02):
    """Weights: forecast over risk and cost, no net position in any industry or trait, no stock above 2%."""
    ok, sd = Q["ok"], Q["sd"]; c = 1e-4 + .0025 / Q["px"] + Q["imp"] * np.sqrt(capital * 4e-4); act = ok & np.isfinite(sd); med = np.nanmedian(np.where(act, c, np.nan), axis=1, keepdims=True); H = np.where(act, L / sd / (c / med), 0.0)
    for _ in range(2):
        for t in np.flatnonzero(np.abs(L).sum(1) > 0):
            j = np.flatnonzero(act[t]); w = H[t, j]; g = Q["sic"][j]; n = np.bincount(g); w = w - np.where(n > 2, np.bincount(g, weights=w) / np.maximum(n, 1), 0)[g]; F = Q["E"][t, j].astype(float); H[t, j] = w - F @ np.linalg.lstsq(F, w, rcond=None)[0]
        H = np.clip(H / np.maximum(np.abs(H).sum(1, keepdims=True), 1e-9) * gross, -top, top)
    return H


def cool(Q):
    """Same risk in hot and cold markets: size falls in proportion to the volatility of the middle stock."""
    v = np.nanmedian(np.where(Q["ok"], Q["sd"], np.nan), axis=1); return np.clip(CALM / np.where(np.isfinite(v), v, CALM), .3, 2)[:, None]


def trade(Q, H, band=.5, capital=1e7, lag=0, mult=1.0):
    """One closing auction a day. A position moves only when it is further than `band` average half-positions from its target, and then only to the edge. Costs: 1 bp, a quarter cent a share, square-root impact (Goyal, Jegadeesh and Wu), 0.5% a year on shorts. Row t earns from the close of t-1 to the close of t."""
    ok = Q["ok"]; e = band / np.maximum(ok.sum(1), 1); h = np.zeros_like(H)
    for t in range(1, len(H)):
        d = H[t] - h[t - 1]; h[t] = np.where(ok[t], h[t - 1] + np.sign(d) * np.maximum(np.abs(d) - e[t], 0), 0)
    if lag:
        h = np.vstack([np.zeros((lag, H.shape[1])), h[:-lag]])
    q = np.diff(h, axis=0, prepend=np.zeros((1, H.shape[1]))); a = np.abs(q); cost = ((1e-4 + .0025 / Q["px"] + Q["imp"] * np.sqrt(a * capital)) * a).sum(1) * mult + np.maximum(-h, 0).sum(1) * .005 / 252; gr = (h[:-1] * Q["ret"][1:]).sum(1)
    return pd.DataFrame({"gross": gr, "cost": cost[:-1], "net": gr - cost[:-1], "turn": a.sum(1)[:-1], "names": (h != 0).sum(1)[:-1]}, index=Q["days"][1:])


if __name__ == "__main__":
    pull(int(sys.argv[1]), int(sys.argv[2]))
