"""Gaps between preferred shares of the same issuer (reports_sisters/PREREG.md)."""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from . import abroad, seal

RAW = seal.ROOT / "data" / "v2" / "raw" / "sisters"
TAU, HOR, SHRINK, CAP, AUM, HEDGE = (20, 60), 20, .5, .15, 1e7, 3.0


def _year(y):
    from podseven.data import connect, query
    f = RAW / f"iid_{y}.parquet"
    if not f.exists():
        db = connect()
        query(db, f"""select date, sym_root root, sym_suffix suf, nbb_1pm b1, nbo_1pm a1, nbb_4pm b4, nbo_4pm a4, total_dollar_m dv from taqm_{y}.wrds_iid_{y}
            where sym_suffix like 'PR%'""", ["date"]).to_parquet(f)
        db.close()
    return y, len(pd.read_parquet(f, columns=["date"]))


def pull_div(y0, y1):
    """Cash dividends of US preferred shares on their ex-dates, keyed like the quote table (BAC.PS or BAC.PS.1 is BAC.PRS)."""
    from podseven.data import connect, query
    db = connect()
    d = query(db, f"""select a.datadate date, a.divd div, b.tic from comp.secd a join comp.security b on a.gvkey = b.gvkey and a.iid = b.iid
        where b.tic ~ '[.]P[A-Z]?[.]?[0-9]*$' and b.tpci <> '0' and a.divd > 0 and a.datadate between '{y0}-01-01' and '{y1}-12-31'""", ["date"])
    db.close(); t = d.tic.str.extract(r"^(.+?)\.P([A-Z]?)\.?\d*$"); d["id"] = t[0] + ".PR" + t[1]
    d.dropna(subset="id").drop_duplicates(["date", "id"])[["date", "id", "div"]].to_parquet(RAW / f"div_{y0}_{y1}.parquet")


def pull(y0, y1, workers=3):
    RAW.mkdir(parents=True, exist_ok=True); pull_div(y0, y1)
    with ProcessPoolExecutor(workers) as ex:
        for r in ex.map(_year, range(y0, y1 + 1)):
            print(*r, flush=True)


def panel(q, div):
    """q: rows date, id, root, b1, a1, b4, a4, dv. div: rows date, id, div (cash, on the ex-date). Frames by day and series."""
    q = q.drop_duplicates(["date", "id"]); D, C = pd.DatetimeIndex(sorted(q.date.unique())), pd.Index(sorted(q.id.unique()))
    g = lambda c: q.pivot(index="date", columns="id", values=c).reindex(index=D, columns=C)
    b1, a1, b4, a4 = (g(c) for c in ("b1", "a1", "b4", "a4"))
    m = lambda b, a: ((a + b) / 2).where((b > 0) & (a > b) & ((a - b) / (a + b) < .05))
    p1, p4 = m(b1, a1), m(b4, a4)
    v = div[div.id.isin(C) & div.date.isin(D)].groupby(["date", "id"]).div.sum().unstack().reindex(index=D, columns=C).fillna(0.0)
    good = lambda r: r.where(r.abs() < .35)
    return dict(days=D, root=q.drop_duplicates("id").set_index("id").root.reindex(C), p4=p4, h1=((a1 - b1) / (a1 + b1)).where(p1.notna()), h4=((a4 - b4) / (a4 + b4)).where(p4.notna()), dv=g("dv").fillna(0.0), div=v,
                r4=good((p4 + v) / p4.shift() - 1), r1=good((p1.shift(-1) + v.shift(-1)) / p1 - 1))


def gap(r, G):
    """Return of each series minus the average of its sisters that have one. NaN without a sister. G: day-constant issuer codes per column."""
    x = r.to_numpy(float); ok = np.isfinite(x); k = G.max() + 1; H = np.zeros((x.shape[1], k)); H[np.arange(x.shape[1]), G] = 1
    n, s = ok.astype(float) @ H, np.nan_to_num(x) @ H
    n, s = n[:, G], s[:, G]
    with np.errstate(all="ignore"):
        return pd.DataFrame(np.where(ok & (n > 1), x - (s - x) / (n - 1), np.nan), r.index, r.columns)


def states(P):
    G = pd.factorize(P["root"])[0]; v = P["div"].where(P["div"] > 0)
    old = pd.DataFrame({c: v[c].dropna().shift().reindex(v.index) for c in v}).ffill(); fix = (v.ffill() / old - 1).abs() < .02  # the last two dividends are equal: a fixed coupon
    e = gap(P["r4"].where(fix), G)
    s = e.rolling(60, min_periods=40).std().clip(lower=5e-4)
    X = {}
    for t in TAU:
        a = np.zeros(e.shape); z = np.zeros(e.shape[1]); v = e.fillna(0.0).to_numpy(); d = np.exp(-1 / t)
        for i in range(len(a)):
            z = z * d + v[i]; a[i] = z
        X[t] = (pd.DataFrame(a, e.index, e.columns) / s / (t / 2) ** .5).clip(-4, 4)
    ok = fix & (P["p4"] >= 5) & (P["p4"] <= 35) & (P["h4"] <= .005) & (P["dv"].rolling(60, min_periods=40).median() >= 2.5e5) & s.notna() & (P["div"].rolling(100, min_periods=1).sum() > 0)
    n = np.zeros((len(ok), G.max() + 1)); np.add.at(n.T, G, ok.to_numpy().T.astype(float)); ok &= n[:, G] > 1
    return dict(e=e, s=s, X=X, ok=ok, G=G, fix=fix)


def forecasts(P, S, first, last, hor=HOR):
    """Daily residual-return forecast per series, least squares with coefficients at most zero, refitted each January on outcomes known by then. Signal of day t, held from 13:00 of day t+1."""
    e1 = gap(P["r1"].where(S["fix"]), S["G"]).shift(-1); y = e1.fillna(0.0).rolling(hor).sum().shift(1 - hor).where(e1.notna()) / hor / S["s"]  # fully known 1 + hor days after t
    y, ok, yr = y.clip(-2, 2).to_numpy(), S["ok"].to_numpy(), P["days"].year.to_numpy(); X = np.stack([S["X"][t].fillna(0.0).to_numpy() for t in TAU], -1)
    f, B, life = np.full(y.shape, np.nan), {}, {}
    for j in range(first, last + 1):
        end = np.searchsorted(yr, j) - hor - 2; m = ok[:end] & np.isfinite(y[:end]); A, b = X[:end][m], y[:end][m]
        B[j] = -nnls(-A, b)[0]
        h = np.where(ok[:end], X[:end] @ B[j], np.nan)[-500:]; u, v = h[:-20].ravel(), h[20:].ravel(); q = np.isfinite(u) & np.isfinite(v)
        life[j] = max(20 / -np.log(np.clip(np.corrcoef(u[q], v[q])[0, 1], .05, .98)), 20.0) if any(B[j]) else 20.0
        k = yr == j; f[k] = np.where(ok[k], X[k] @ B[j], np.nan)
    return pd.DataFrame(f, P["days"], P["p4"].columns) * S["s"] * SHRINK, B, life


def backtest(P, S, f, life, a, b, mult=1.0, borrow=.03, fee=1e-4, risk=1.0):
    """Row t: positions wanted with the quotes of day t, traded at 13:00 of day t+1, earning until 13:00 of day t+2. A series without a 13:00 quote cannot be traded that day."""
    D, C, G = P["days"], P["p4"].columns, S["G"]; r, h, dv = P["r1"].to_numpy(), P["h1"].to_numpy(), P["dv"].rolling(60, min_periods=40).median().to_numpy()
    R4 = P["r4"].where(S["ok"] | S["s"].notna()); mk = R4.mean(axis=1); sm = mk.rolling(120, min_periods=60).std().to_numpy()
    g = R4.sub(mk, axis=0).T.groupby(G).mean().T; sg = g.rolling(120, min_periods=60).std().fillna(.005).clip(lower=.001).to_numpy(); sd = S["s"].to_numpy()
    w, rows, F = np.zeros(len(C)), [], f.to_numpy(); hl = pd.DataFrame(h).ffill(limit=20).to_numpy(); px = P["p4"].ffill().to_numpy()
    q = np.isfinite(h) | np.isfinite(P["h4"].to_numpy()); still = np.zeros(q.shape, int)
    for t in range(1, len(D)):
        still[t] = np.where(q[t], 0, still[t - 1] + 1)  # days in a row without a quote
    for t in range(len(D) - 2):
        if not (pd.Timestamp(a) <= D[t + 1] and D[t + 2] <= pd.Timestamp(b)):
            continue
        k = np.flatnonzero((np.isfinite(F[t]) | (w != 0)) & np.isfinite(h[t + 1]) & np.isfinite(hl[t]) & np.isfinite(sd[t]))
        new = w.copy(); gone = (w != 0) & (still[t + 1] >= 20); bad = .3 * np.where(gone & (px[t] < 20), np.maximum(w, 0), 0).sum(); new[gone] = 0.0
        if len(k) > 1:
            c = mult * (hl[t][k] + fee); A = np.zeros((len(k), G.max() + 2)); A[:, 0] = HEDGE * sm[t] / sd[t, k]; A[np.arange(len(k)), G[k] + 1] = HEDGE * sg[t][G[k]] / sd[t, k]; A = A[:, np.abs(A).sum(0) > 0]
            new[k] = abroad.step(np.nan_to_num(F[t, k]) / risk, A, sd[t, k], w[k], c / life[D[t].year] / risk, np.full(len(k), borrow / 252 / risk), np.maximum(np.minimum(CAP, np.nan_to_num(dv[t][k]) / AUM), 1e-6))
        d = np.where(gone, 0.0, np.abs(new - w)); cost = mult * (d * (np.nan_to_num(h[t + 1], nan=0.0) + fee)).sum(); x = np.nan_to_num(r[t + 1]); pos = new * x
        rows.append((D[t + 2], pos.sum() - bad, cost, borrow / 252 * -new.clip(max=0).sum(), d.sum(), np.abs(new).sum(), new.sum(), (new != 0).sum(), np.abs(new).max(), np.nanmean(np.where(S["ok"].to_numpy()[t], r[t + 1], np.nan)) if S["ok"].to_numpy()[t].any() else 0.0, len(k)))
        w = new * (1 + x)
    o = pd.DataFrame(rows, columns="date gross cost borrow to lev netexp held maxw univ n".split()).set_index("date"); o["net"] = o.gross - o.cost - o.borrow
    return o


if __name__ == "__main__":
    pull(int(sys.argv[1]), int(sys.argv[2]))
