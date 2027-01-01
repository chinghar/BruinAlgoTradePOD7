"""Peer gaps inside the day, large US stocks (reports_midday/PREREG.md). Quotes at the open, 13:00 and 16:00 from the WRDS intraday table."""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from . import seal

RAW = seal.ROOT / "data" / "v2" / "raw" / "midday"


def _year(y):
    from podseven.data import connect, query
    f = RAW / f"iid_{y}.parquet"
    if not f.exists():
        db = connect()
        d = query(db, f"""select date, sym_root sym, nbb_after_open ob, nbo_after_open oa, nbb_1pm mb, nbo_1pm ma, nbb_4pm cb, nbo_4pm ca, total_dollar_m dv from taqm_{y}.wrds_iid_{y}
            where total_dollar_m > 2e7 and sym_suffix is null and nbb_1pm > 0 and nbo_1pm > nbb_1pm""", ["date"])
        n = query(db, f"select permno, namedt, nameendt, ticker, shrcd, exchcd, siccd from crsp.dsenames where namedt <= '{y}-12-31' and nameendt >= '{y}-01-01' and ticker is not null", ["namedt", "nameendt"])
        db.close()
        d = d.merge(n, left_on="sym", right_on="ticker"); d = d[(d.date >= d.namedt) & (d.date <= d.nameendt)].drop(columns=["namedt", "nameendt", "ticker"]).drop_duplicates(["date", "sym"], keep=False)
        d.to_parquet(f)
    return y, len(pd.read_parquet(f, columns=["date"]))


def pull(y0, y1, workers=2):
    RAW.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers) as ex:
        for r in ex.map(_year, range(y0, y1 + 1)):
            print(*r, flush=True)


# ---------------------------------------------------------------- panel
MOVES = ("on", "am", "pm1", "r5")


def load(y0, y1):
    """Day-by-stock frames. The CRSP return enters the overnight move only through the split and dividend factor."""
    d = pd.concat([pd.read_parquet(RAW / f"iid_{y}.parquet") for y in range(y0, y1 + 1)]); d = d[d.shrcd.isin([10, 11]) & d.exchcd.isin([1, 2, 3])].drop_duplicates(["date", "permno"])
    ids = d.groupby("permno").dv.max(); ids = ids[ids > 8e7].index
    r = pd.concat([pd.read_parquet(seal.ROOT / f"data/v2/raw/crsp_{y}.parquet", columns=["permno", "date", "prc", "ret", "vol"], filters=[("permno", "in", list(ids))]) for y in range(y0 - 1, y1 + 1)]).drop_duplicates(["date", "permno"])
    D = pd.DatetimeIndex(sorted(r.date.unique())); g = lambda t, c: t.pivot(index="date", columns="permno", values=c).reindex(index=D, columns=ids).astype("float32")
    d = d[d.permno.isin(ids)]
    F = {k: g(d, k) for k in ("ob", "oa", "mb", "ma", "cb", "ca")}
    P, R = g(r, "prc").abs(), g(r, "ret"); DV = P * g(r, "vol")
    return dict(F=F, P=P, R=R, DV=DV, days=D)


def panel(Z, dvmin=1e8, spread=3e-4):
    F, P, R = Z["F"], Z["P"], Z["R"]; mid = lambda b, a: ((b + a) / 2).where((b > 0) & (a >= b))
    O, M, C = mid(F["ob"], F["oa"]), mid(F["mb"], F["ma"]), mid(F["cb"], F["ca"])
    O = O.where((F["oa"] / F["ob"] - 1) < .02)
    y = np.log(C / M).where(lambda z: z.abs() < .5)
    am, on = np.log(M / O), np.log(O / P * (1 + R))
    on, am = on.where(on.abs() < .5), am.where(am.abs() < .5)
    r5 = np.log1p(R).rolling(5, min_periods=5).sum().shift()
    X = dict(on=on, am=am, pm1=y.shift(), r5=r5)
    X = {k: (v / v.rolling(60, min_periods=40).std().shift()).clip(-6, 6) for k, v in X.items()}
    hs = ((F["ma"] - F["mb"]) / (F["ma"] + F["mb"])); hc = ((F["ca"] - F["cb"]) / (F["ca"] + F["cb"])).clip(upper=.01)
    ys = y.rolling(60, min_periods=40).std().shift()
    ok = (Z["DV"].rolling(20, min_periods=15).median().shift() >= dvmin) & (P.shift() >= 5) & (hs <= spread) & (R.notna().rolling(250, min_periods=200).sum().shift() >= 200) & ys.notna()
    for v in X.values():
        ok &= v.notna()
    m = R.where(Z["DV"].rolling(20, min_periods=15).median().shift() >= dvmin).mean(axis=1); heat = np.log(m.rolling(20).std() / m.rolling(250, min_periods=200).std()).shift().clip(-1.5, 1.5)
    return dict(X=X, y=y, ys=ys, ok=ok, hs=hs, hc=hc.fillna(hs), R=R, heat=heat, days=Z["days"])


def peers(R, k=10, least=200):
    """k most correlated stocks on market-adjusted daily returns; an own-excluding average (row sums 1)."""
    R = R.loc[:, R.notna().sum() >= least]; E = R.sub(R.mean(axis=1), axis=0).fillna(0.0).to_numpy(float); E = E / np.maximum(E.std(0), 1e-9)
    K = E.T @ E; np.fill_diagonal(K, -np.inf); W = np.zeros_like(K); j = np.argpartition(-K, k, axis=1)[:, :k]; W[np.arange(len(K))[:, None], j] = 1.0 / k
    return pd.DataFrame(W, R.columns, R.columns)


def features(P, net=True, k=10):
    """Long table: day, stock, four gaps, four tides. net=False: gap to the average of all stocks, no tides."""
    D, cols, out, W, q = P["days"], P["ok"].columns, [], None, None
    X = {m: P["X"][m].to_numpy(float) for m in MOVES}; ok = P["ok"].to_numpy()
    for i, t in enumerate(D):
        c = np.flatnonzero(ok[i])
        if i < 250 or len(c) < 50:
            continue
        if net and (t.year, t.quarter) != q:
            q = (t.year, t.quarter); live = np.flatnonzero(ok[max(i - 60, 0):i + 1].any(0)); W = np.zeros((len(cols), len(cols)), "float32")
            w = peers(P["R"].iloc[i - 250:i, live], k); a = cols.get_indexer(w.index); W[np.ix_(a, a)] = w.to_numpy()
        f = [np.full(len(c), i), c]
        A = W[np.ix_(c, c)] if net else None; s = A.sum(1) if net else None
        G, T = [], []
        for m in MOVES:
            x = X[m][i, c]; x = x - x.mean()
            if net:
                p = np.where(s >= .3, A @ x / np.maximum(s, 1e-9), 0.0); G.append(x - p); T.append(p)
            else:
                G.append(x)
        out.append(np.column_stack(f + G + T))
    return np.vstack(out)


def fit(P, V, first, lam=.01, hot=True):
    """Pooled ridge refitted each January on all earlier days. Forecast in return units."""
    i, c, X = V[:, 0].astype(int), V[:, 1].astype(int), V[:, 2:]
    h = P["heat"].fillna(0).to_numpy()[i]; X = np.hstack([X, X * h[:, None]]) if hot else X
    y, ys = P["y"].to_numpy(float)[i, c], P["ys"].to_numpy(float)[i, c]
    good = np.isfinite(y); mean = pd.Series(np.where(good, y, np.nan)).groupby(i).transform("mean").to_numpy(); z = np.clip((y - mean) / ys, -5, 5); yr = P["days"].year.to_numpy()[i]
    f, B = np.full(len(i), np.nan), {}
    for t in range(first, yr.max() + 1):
        k = good & (yr < t); G = X[k].T @ X[k]; B[t] = np.linalg.solve(G + lam * np.trace(G) / len(G) * np.eye(len(G)), X[k].T @ z[k]); j = yr == t; f[j] = X[j] @ B[t] * ys[j]
    return f, B


def backtest(P, V, f, a, b, mult=1.0, slip=5e-5, look=120, nf=10, cap=np.inf):
    from .abroad import step
    i, c = V[:, 0].astype(int), V[:, 1].astype(int); D = P["days"]; Y, HS, HC = P["y"].to_numpy(float), P["hs"].to_numpy(float), P["hc"].to_numpy(float); rows, last = [], {}
    k = np.isfinite(f) & (D[i] >= a) & (D[i] <= b); cut = np.flatnonzero(np.diff(i[k])) + 1; ix = np.flatnonzero(k)
    for g in np.split(ix, cut):
        t, s = i[g[0]], c[g]; H = np.clip(np.nan_to_num(Y[t - look:t, s]), -.1, .1); sd = np.maximum(H.std(0), .002); Q = H / sd
        u, l, vt = np.linalg.svd(Q - Q.mean(0), full_matrices=False); A = (vt[:nf].T * l[:nf]) / look ** .5; own = np.maximum(1 - (A ** 2).sum(1), .2) ** .5
        cost = 2 * HS[t, s] + 2 * slip  # what the book expects to pay: today's 13:00 spread twice
        w = step(f[g], A / own[:, None], sd * own, np.zeros(len(g)), cost, np.zeros(len(g)), np.full(len(g), min(cap, 1e6)))
        r = np.nan_to_num(np.expm1(Y[t, s])); paid = HS[t, s] + HC[t, s] + 2 * slip
        rows.append((D[t], w @ r, np.abs(w) @ paid * mult, np.abs(w).sum(), w.sum(), (w != 0).sum(), len(g))); last[D[t]] = pd.Series(w, P["ok"].columns[s])
    o = pd.DataFrame(rows, columns="date gross cost lev netexp held n".split()).set_index("date"); o["net"] = o.gross - o.cost; o.attrs["W"] = last
    return o


if __name__ == "__main__":
    pull(int(sys.argv[1]), int(sys.argv[2]))
