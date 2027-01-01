"""Damping of index-fund moves into the close (reports_close/PREREG.md). Data: national best bid and offer from WRDS TAQ, sampled on the server."""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from . import seal

RAW = seal.ROOT / "data" / "v2" / "raw" / "close"
ETF = "SPY QQQ QQQQ IWM DIA MDY EFA EEM XLF XLE XLK XLV XLI XLP XLU XLY XLB IYR SMH EWJ FXI EWZ XME OIH XRT KRE XHB GDX XOP TLT IEF LQD HYG GLD SLV USO FXE VXX".split()
MARKS = [575] + list(range(600, 931, 30)) + [945, 960]  # minutes after midnight: 9:35, 10:00, ..., 15:30, 15:45, 16:00
hm = lambda m: f"{m // 60:02d}:{m % 60:02d}:00"


def day(db, d, syms=ETF, marks=None):
    """Last quote in the minute ending one minute before each mark (what the signal may use) and in the minute ending at the mark (what a trade gets)."""
    from podseven.data import query
    s = "','".join(syms); w = " or ".join(f"(time_m >= '{hm(m - 2)}' and time_m < '{hm(m)}')" for m in marks or MARKS)
    r = query(db, f"""select sym_root sym, bk, (array_agg(best_bid order by time_m desc))[1] bid, (array_agg(best_ask order by time_m desc))[1] ask from (
        select sym_root, time_m, best_bid, best_ask, (extract(epoch from time_m) / 60)::numeric(8,4) mm, floor(extract(epoch from time_m) / 60)::int bk from taqm_{d[:4]}.complete_nbbo_{d}
        where sym_root in ('{s}') and sym_suffix is null and best_bid > 0 and best_ask > best_bid and ({w})) q group by 1, 2""")
    return r.assign(date=pd.Timestamp(d))


def _some(a):
    from podseven.data import connect
    k, days = a; f = RAW / f"q_{days[0]}_{days[-1]}.parquet"; marks = None if days[-1] < "2013" else [900, 930, 960]  # later years: only the minutes the rules use
    if not f.exists():
        db = connect(); out = []
        for d in days:
            try:
                out.append(day(db, d, marks=marks))
            except Exception as e:  # one bad table must not lose the block; the day stays missing and is counted
                db.connection.connection.rollback(); print("missing", d, type(e).__name__, flush=True)
        db.close(); pd.concat(out, ignore_index=True).to_parquet(f)
    return k


def pull(y0, y1, workers=4, block=60):
    from podseven.data import connect, query
    RAW.mkdir(parents=True, exist_ok=True); db = connect()
    t = pd.concat([query(db, f"select table_name t from information_schema.tables where table_schema = 'taqm_{y}' and table_name ~ '^complete_nbbo_[0-9]{{8}}$'") for y in range(y0, y1 + 1)]); db.close()
    D = sorted(t.t.str[-8:]); B = [(i, D[i:i + block]) for i in range(0, len(D), block)]
    with ProcessPoolExecutor(workers) as ex:
        for k in ex.map(_some, B):
            if k % 300 == 0:
                print("days done", k, "of", len(D), flush=True)


# ---------------------------------------------------------------- panel
OTHER = "TLT IEF LQD HYG GLD SLV USO FXE".split()
EQ = [s for s in ETF if s not in OTHER + ["VXX", "QQQQ"]]
SIG, TRADE, OUT = 928, 929, 959


def crsp(y0, y1):
    """Total return and closing price of the funds by ticker (QQQQ is QQQ)."""
    n, d = (pd.read_parquet(seal.ROOT / f"data/v2/raw/etf/{k}_{y0}_{y1}.parquet") for k in ("names", "dsf"))
    n = n[n.ticker.isin(ETF)]
    d = d.merge(n[["permno", "namedt", "nameendt", "ticker"]], on="permno")
    d = d[(d.date >= d.namedt) & (d.date <= d.nameendt)].replace({"ticker": {"QQQQ": "QQQ"}}).drop_duplicates(["ticker", "date"])
    return d.pivot(index="date", columns="ticker", values="ret"), d.pivot(index="date", columns="ticker", values="prc").abs()


def pull_crsp(y0, y1):
    """Fund returns and prices for the test years, by ticker."""
    from podseven.data import connect, query
    db = connect(); s = "','".join(ETF)
    if y1 <= 2024:
        d = query(db, f"select a.date, b.ticker, a.ret, abs(a.prc) prc from crsp.dsf a join crsp.dsenames b on a.permno = b.permno and a.date between b.namedt and b.nameendt where b.ticker in ('{s}') and b.shrcd = 73 and a.date between '{y0}-01-01' and '{y1}-12-31'", ["date"])
    else:
        d = query(db, f"select dlycaldt date, ticker, dlyret ret, abs(dlyprc) prc from crsp.dsf_v2 where ticker in ('{s}') and securitytype = 'FUND' and dlycaldt between '{y0}-01-01' and '{y1}-12-31'", ["date"])
    db.close(); d.to_parquet(RAW / f"crsp_{y0}_{y1}.parquet")


def crsp_all(later):
    """Returns and prices of 1998-2012 joined with the later pulls."""
    r, p = crsp(1998, 2012)
    for a, b in later:
        d = pd.read_parquet(RAW / f"crsp_{a}_{b}.parquet").replace({"ticker": {"QQQQ": "QQQ"}}).drop_duplicates(["ticker", "date"])
        r, p = (pd.concat([x, d.pivot(index="date", columns="ticker", values=c)]) for x, c in ((r, "ret"), (p, "prc")))
    return r, p


def quotes(a, b):
    Q = pd.concat([pd.read_parquet(f) for f in sorted(RAW.glob("q_*.parquet")) if f.stem[2:10] <= b.replace("-", "") and f.stem[11:19] >= a.replace("-", "")])
    Q = Q[(Q.date >= a) & (Q.date <= b)].replace({"sym": {"QQQQ": "QQQ"}})
    Q["mid"], Q["hs"] = (Q.bid + Q.ask) / 2, (Q.ask - Q.bid) / (Q.ask + Q.bid)
    return {k: {c: g.pivot_table(index="date", columns="sym", values=c) for c in ("mid", "hs")} for k, g in Q.groupby("bk")}


def panel(Q, ret, prc, sig=SIG, trade=TRADE, out=OUT, vfrom=898, auction=False):
    """Day-by-fund frames known at the signal, plus outcome and costs. The CRSP return enters the day's move only through the split and dividend factor."""
    D = Q[trade]["mid"].index[Q[trade]["mid"].get("SPY", Q[trade]["mid"].iloc[:, 0]).notna()]
    C = [c for c in EQ + OTHER if c in Q[trade]["mid"] and c in ret]
    g = lambda k, c="mid": Q[k][c].reindex(index=D, columns=C)
    R, P = ret.reindex(index=D, columns=C), prc.reindex(index=D, columns=C)
    last = g(out).fillna(g(out - 1)).fillna(P)
    y = last / g(trade) - 1
    x = np.log(g(sig) / P * (1 + R)).where(lambda z: z.abs() < .3)
    v = np.log(g(sig) / g(vfrom))
    sd = np.log1p(R).rolling(60, min_periods=50).std().shift()
    sl = y.rolling(60, min_periods=50).std().shift()
    sv = v.rolling(60, min_periods=50).std().shift()
    hs = g(sig, "hs")
    ok = g(sig).notna() & g(trade).notna() & (hs <= 2.5e-4) & sd.notna() & sl.notna() & x.notna() & v.notna()
    paid = g(trade, "hs").fillna(hs) + g(out, "hs").fillna(g(trade, "hs")).clip(upper=.005)
    if auction:  # leave with a market-on-close order: no spread, 0.5 bp of fees and slippage (0.2 bp of it is in `fee`)
        paid = g(trade, "hs").fillna(hs) + 3e-5
    return dict(x=x / sd, v=v / sv, y=y, sl=sl, ok=ok, want=hs + 3e-5 if auction else 2 * hs, paid=paid, R=np.log1p(R), days=D, cols=C)


def split(P, look=120, every=21):
    """Common mode (first eigenvector of the equity funds' correlation, past days only) and peer gap of the day's move and of its last half hour, and the heat of the common mode."""
    E = [c for c in P["cols"] if c in EQ]; R, out, h = P["R"][E], {k: pd.DataFrame(np.nan, P["days"], P["cols"]) for k in ("cx", "cv", "gx", "gv")}, pd.Series(np.nan, P["days"])
    m = R.mean(axis=1); heat = np.log(m.rolling(20).std() / m.rolling(250, min_periods=120).std()).shift()
    u = None
    for i, t in enumerate(P["days"]):
        if i >= look and (u is None or i % every == 0):
            W = R.iloc[i - look:i]; W = W.loc[:, W.notna().sum() >= look * .9]; K = np.corrcoef(W.fillna(0).T)
            e = np.linalg.eigh(K)[1][:, -1]; u = pd.Series(e * np.sign(e.sum()), W.columns)
        if u is None:
            continue
        k = [c for c in u.index if P["ok"].at[t, c]]
        if len(k) < 4:
            continue
        b = u[k].to_numpy()
        for s in "xv":
            z = P[s].loc[t, k].clip(-6, 6).to_numpy(); c = b * (b @ z) / (b @ b)
            out["c" + s].loc[t, k], out["g" + s].loc[t, k] = c, z - c
    for s in "xv":  # funds outside equities keep their own move as "common"
        o = [c for c in P["cols"] if c not in E]; out["c" + s][o] = P[s][o].clip(-6, 6).where(P["ok"][o])
    return out, heat.clip(-1.5, 1.5)


def forecast(P, S, h, first=2006, use=("cx", "cv", "gx", "gv"), hot=True, lam=.01):
    """Pooled ridge, refitted each January on all earlier days. Returns next-half-hour forecasts in return units and the coefficients by year."""
    y = (P["y"] / P["sl"]).clip(-5, 5).where(P["ok"]); f, B = pd.DataFrame(np.nan, P["days"], P["cols"]), {}
    for name, cols, terms in (("eq", [c for c in P["cols"] if c in EQ], use), ("other", [c for c in P["cols"] if c in OTHER], [t for t in use if t[0] == "c"])):
        if not cols or not terms:
            continue
        L = [S[t][cols].stack() for t in terms]
        if hot:
            L += [S[t][cols].mul(h, axis=0).stack() for t in terms]
        X = pd.concat(L, axis=1).dropna(); d = X.index.get_level_values(0); Y = y.stack().reindex(X.index)
        w = 1 / pd.Series(1, X.index).groupby(d).transform("size")
        for yr in range(first, P["days"][-1].year + 1):
            k = (d < pd.Timestamp(yr, 1, 1)) & Y.notna(); A, b = X[k].to_numpy(), Y[k].to_numpy(); G = (A * w[k].to_numpy()[:, None]).T @ A
            beta = np.linalg.solve(G + lam * np.trace(G) / len(G) * np.eye(len(G)), (A * w[k].to_numpy()[:, None]).T @ b); B[name, yr] = beta
            j = d.year == yr; q = pd.Series(X[j].to_numpy() @ beta, X.index[j]).unstack(); f.loc[q.index, q.columns] = q * P["sl"].loc[q.index, q.columns]
    return f, B


def lasso(S, f, c, iters=200):
    """argmin w'Sw/2 - f'w + c|w| by coordinate descent."""
    w = np.zeros(len(f)); d = np.diag(S)
    for _ in range(iters):
        old = w.copy()
        for i in range(len(f)):
            r = f[i] - S[i] @ w + d[i] * w[i]; w[i] = np.sign(r) * max(abs(r) - c[i], 0) / d[i]
        if np.abs(w - old).max() < 1e-6 * max(np.abs(w).max(), 1e-12):
            break
    return w


def backtest(P, f, a, b, mult=1.0, fee=2e-5, look=120, fixed=None):
    """Enter at the ask or bid at 15:30, leave at the bid or ask before 16:00. fixed: given weights in place of the optimiser."""
    rows, W, Y = [], {}, P["y"].fillna(0.0)
    for i, t in enumerate(P["days"]):
        if not pd.Timestamp(a) <= t <= pd.Timestamp(b):
            continue
        k = [c for c in P["cols"] if P["ok"].at[t, c] and np.isfinite(f.at[t, c])]; w = np.zeros(0)
        if k and fixed is None:
            H = Y[k].iloc[max(i - look, 0):i].clip(-.05, .05).to_numpy(); S = np.cov(H.T).reshape(len(k), -1); S = .7 * S + .3 * np.diag(np.diag(S)) + 1e-9 * np.eye(len(k))
            w = lasso(S, f.loc[t, k].to_numpy(), P["want"].loc[t, k].to_numpy() + 2 * fee)
        elif k:
            w = fixed.loc[t, k].fillna(0).to_numpy()
        r, c = P["y"].loc[t, k].fillna(0).to_numpy() if k else w, P["paid"].loc[t, k].fillna(5e-4).to_numpy() + 2 * fee if k else w
        rows.append((t, w @ r, np.abs(w) @ c * mult, np.abs(w).sum(), w.sum(), (w != 0).sum())); W[t] = pd.Series(w, k)
    o = pd.DataFrame(rows, columns="date gross cost lev netexp held".split()).set_index("date"); o["net"] = o.gross - o.cost
    o.attrs["W"] = W
    return o


if __name__ == "__main__":
    if int(sys.argv[1]) >= 2013:
        RAW.mkdir(parents=True, exist_ok=True); pull_crsp(int(sys.argv[1]), int(sys.argv[2]))
    pull(int(sys.argv[1]), int(sys.argv[2]))
