"""Night and day as two reservoirs (reports_engine/PREREG.md)."""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from . import abroad, heat, seal

RAW = seal.ROOT / "data" / "v2" / "raw" / "engine"
WIN = (5, 21, 126, 252)


def _year(y):
    from podseven.data import connect, query
    f = RAW / f"open_{y}.parquet"
    if not f.exists():
        db = connect()
        query(db, f"""select permno, date, openprc::real open, abs(prc)::real prc, ret::real ret, (abs(prc) * vol)::real dv, (abs(prc) * shrout)::real cap, hsiccd sic from crsp.dsf
            where date between '{y}-01-01' and '{y}-12-31' and openprc > 0 and prc > 5 and abs(prc) * vol > 3e6 and permno in (select permno from crsp.dsenames where shrcd in (10, 11) and exchcd in (1, 2, 3))""", ["date"]).to_parquet(f)
        db.close()
    return y, len(pd.read_parquet(f, columns=["date"]))


def pull(y0, y1, workers=1):
    RAW.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers) as ex:
        for r in ex.map(_year, range(y0, y1 + 1)):
            print(*r, flush=True)


# ---------------------------------------------------------------- panel
def load(y0, y1):
    o = pd.concat([pd.read_parquet(RAW / f"open_{y}.parquet") for y in range(y0, y1 + 1)]).drop_duplicates(["date", "permno"])
    ids = o.assign(big=(o.dv > 2.5e7) & (o.prc >= 10)).groupby("permno").big.sum(); ids = pd.Index(sorted(ids[ids >= 20].index)); o = o[o.permno.isin(ids)]
    r = pd.concat([pd.read_parquet(seal.ROOT / f"data/v2/raw/crsp_{y}.parquet", columns=["permno", "date", "ret"], filters=[("permno", "in", list(ids))]) for y in range(y0, y1 + 1)]).drop_duplicates(["date", "permno"])
    D = pd.DatetimeIndex(sorted(r.date.unique())); g = lambda t, c: t.pivot(index="date", columns="permno", values=c).reindex(index=D, columns=ids).astype("float64")
    return panel(g(o, "open"), g(o, "prc"), g(r, "ret"), g(o, "dv").fillna(0.0), g(o, "cap"), o.drop_duplicates("permno").set_index("permno").sic.reindex(ids))


def panel(op, prc, ret, dv, cap, sic):
    """A day without an official open counts as one move at night: the position cannot be left at the open."""
    day = (prc / op - 1).where(lambda x: x.abs() < .6).where(ret.notna()); day = day.fillna(0.0).where(ret.notna()); night = (1 + ret) / (1 + day) - 1
    ok = ((prc >= 10) & (dv.rolling(21, min_periods=15).mean() >= 2.5e7) & (ret.notna().rolling(126).sum() >= 120)).shift(fill_value=False)
    return dict(days=ret.index, ids=ret.columns, night=night, day=day, ok=ok, open=op.notna(), cap=np.log(cap.shift()), mom=np.log1p(ret.fillna(0)).rolling(252, min_periods=126).sum().shift(), sic=sic)


def peers(P, net=None):
    """Row-normalized TNIC matrix per month start, on the stocks in the universe then."""
    net = net or heat.load_network(); D, out = P["days"], {}
    for i in np.flatnonzero(np.r_[True, D.month[1:] != D.month[:-1]]):
        k = P["ids"][P["ok"].iloc[i].to_numpy()]
        if len(k) > 30:
            W = heat.weights(np.array(k), D[i] - pd.offsets.MonthEnd(1), *net); s = W.sum(1, keepdims=True); out[i] = P["ids"].get_indexer(k), np.divide(W, s, out=np.zeros_like(W), where=s > 0)
    return out


def states(P, W=None):
    """Row t: what is known before the closing auction of day t: nights up to t, days up to t-1."""
    ok, X, S = P["ok"], [], {}
    for k, lag in (("night", 0), ("day", 1)):
        e = P[k].sub(P[k].where(ok).mean(axis=1), axis=0).clip(-.25, .25); S[k] = e.rolling(60, min_periods=40).std().shift(lag).clip(lower=.002); e = e.shift(lag)
        X += [(e.rolling(w, min_periods=max(w * 4 // 5, 4)).mean() * w ** .5 / S[k]).clip(-4, 4).fillna(0.0) for w in WIN]
    for j in (1, 5):
        z, v = np.zeros(X[j].shape), X[j].to_numpy(); keys = sorted(W or {})
        for a, b in zip(keys, keys[1:] + [len(z)]):
            i, w = W[a]; z[a:b][:, i] = v[a:b][:, i] @ w.T
        X.append(pd.DataFrame(z, ok.index, ok.columns))
    return np.stack([x.to_numpy("float32") for x in X], -1), S


def forecasts(P, X, S, first, last, lam=.01, half=4):
    """Next night and next day of each stock against the universe. Ridge refitted each quarter on earlier days; weights halve every `half` quarters."""
    D = P["days"]; q = (D.year * 4 + D.quarter - 1).to_numpy(); ok, F, B, p = P["ok"].to_numpy() & np.isfinite(S["night"].to_numpy()) & np.isfinite(S["day"].to_numpy()), {}, {}, X.shape[2]
    for k in ("night", "day"):
        e = P[k].sub(P[k].where(P["ok"]).mean(axis=1), axis=0).shift(-1); y = (e / S[k]).clip(-5, 5).to_numpy(); f = np.full(ok.shape, np.nan); A, b, carry = np.zeros((p, p)), np.zeros(p), None
        for j in range(q[0], q[-1] + 1):
            d = np.flatnonzero(q == j)
            if first * 4 <= j <= last * 4 + 3:
                B[k, j] = np.linalg.solve(A + lam * np.trace(A) / p * np.eye(p), b); f[d] = np.where(ok[d], X[d] @ B[k, j], np.nan)
            d = d[:-1] if carry is None else np.r_[carry, d[:-1]]; carry = np.flatnonzero(q == j)[-1]  # the outcome of a quarter's last day is known only in the next quarter
            m = ok[d] & np.isfinite(y[d]); Z = X[d][m].astype(float); A, b = A * .5 ** (1 / half) + Z.T @ Z, b * .5 ** (1 / half) + Z.T @ y[d][m]
        F[k] = f * S[k].to_numpy()
    return F, B


def exposures(P):
    """Market, size, momentum, volatility (ranks) and one-digit-and-a-half industry groups, known before the day."""
    ok = P["ok"]; rk = lambda x: ((x.where(ok).rank(axis=1, pct=True) - .5) * 2).fillna(0.0).to_numpy(); v = (P["night"] + P["day"]).rolling(60, min_periods=40).std().shift()
    ind = pd.get_dummies(pd.cut(P["sic"].fillna(9999), [0, 1499, 2099, 2829, 2836, 3569, 3579, 3669, 3999, 4899, 4999, 5999, 6199, 6799, 7369, 7379, 9999], labels=False)).to_numpy(float)
    return np.concatenate([np.stack([np.ones(ok.shape), rk(P["cap"]), rk(P["mom"]), rk(v)], -1), np.broadcast_to(ind, ok.shape + ind.shape[1:])], -1).astype("float32")


def factor_returns(P, E):
    ok, out = P["ok"].to_numpy(), {}
    for k in ("night", "day"):
        y, R = P[k].to_numpy(), np.full((len(E), E.shape[2]), np.nan)
        for t in range(len(E)):
            i = np.flatnonzero(ok[t] & np.isfinite(y[t]))
            if len(i) > 100:
                Z = E[t, i].astype(float); G = Z.T @ Z; R[t] = np.linalg.solve(G + 1e-3 * np.trace(G) / len(G) * np.eye(len(G)), Z.T @ np.clip(y[t, i], -.25, .25))
        out[k] = R
    return out


def backtest(P, F, S, E, R, a, b, bps=1.5, borrow=.005, risk=25.0, cap=.02, plan=(3.0, .01)):
    """Close of day t: move to the night book, earn the night. Open of t+1: move to the day book, earn the day. Rows are labelled t+1. plan: the cost and borrow the solver is told, whatever is charged."""
    D, c, w, rows = P["days"], bps / 1e4, np.zeros(len(P["ids"])), []; N, Y, op = P["night"].to_numpy(), P["day"].to_numpy(), P["open"].to_numpy(); sig = {k: S[k].to_numpy() for k in S}; ok = P["ok"].to_numpy()

    def solve(k, t, last, w, free, fee):
        """Holdings after an auction. Stocks outside the universe get a zero forecast; stocks not free to trade stay."""
        i = np.flatnonzero((np.isfinite(F[k][t]) | (w != 0)) & free & np.isfinite(sig[k][t])); H = R[k][max(last - 249, 0):last + 1]; H = H[np.isfinite(H).all(1)]; C = np.cov(H.T); C = .7 * C + .3 * np.diag(np.diag(C)); lam, V = np.linalg.eigh(C)
        if not len(i):
            return w
        G = E[t, i] @ (V * np.sqrt(np.clip(lam, 0, None))); s = sig[k][t, i]; new = np.where(np.isfinite(sig[k][t]) | (w == 0) | ~free, w, 0.0)
        new[i] = abroad.step(np.nan_to_num(F[k][t, i]) / risk, G / s[:, None], s, w[i], np.full(len(i), plan[0] / 1e4 / risk), np.full(len(i), fee / risk), np.full(len(i), cap)); return new

    for t in range(len(D) - 1):
        if not (pd.Timestamp(a) <= D[t] and D[t + 1] <= pd.Timestamp(b)):
            continue
        n = solve("night", t, t, w, np.isfinite(N[t]), plan[1] / 252); x = np.nan_to_num(N[t + 1]); g1, d1 = n @ x, np.abs(n - w).sum(); v = n * (1 + x)
        d = solve("day", t, t - 1, v, op[t + 1], 0.0); y = np.nan_to_num(Y[t + 1]); g2, d2 = d @ y, np.abs(d - v).sum(); w = d * (1 + y)
        dead = ~np.isfinite(N[t + 1]) & (w != 0); w[dead] = 0.0
        rows.append((D[t + 1], g1 + g2, g1, g2, c * (d1 + d2), borrow / 252 * -n.clip(max=0).sum(), d1 + d2, np.abs(n).sum(), np.abs(d).sum(), n.sum(), d.sum(), (n != 0).sum(), max(np.abs(n).max(), np.abs(d).max()), ok[t].sum(), np.nanmean(np.where(ok[t + 1], N[t + 1], np.nan))))
    o = pd.DataFrame(rows, columns="date gross night day cost borrow to lev levday netnight netday held maxw n mktnight".split()).set_index("date"); o["net"] = o.gross - o.cost - o.borrow
    return o


if __name__ == "__main__":
    pull(int(sys.argv[1]), int(sys.argv[2]))
