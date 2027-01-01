"""Newton's law of cooling on the forward volatility curve (reports_cooling/PREREG.md)."""
import numpy as np
import pandas as pd

from . import seal

RAW = seal.ROOT / "data" / "v2" / "raw" / "cooling"
ENDS = {"front": 30, "mid": 150}


def pull(y0, y1, secid=108105):
    from podseven.data import connect, query
    RAW.mkdir(parents=True, exist_ok=True); db = connect()
    pd.concat([query(db, f"select date, days, avg(impl_volatility) iv from optionm.vsurfd{y} where secid = {secid} and abs(delta) = 50 and days between 30 and 365 and impl_volatility > 0 group by 1, 2", ["date"]) for y in range(y0, y1 + 1)]).to_parquet(RAW / f"surf_{y0}_{y1}.parquet")
    db.close()


def pull_funds(y0, y1):
    """Real funds: VIXY (front), VIXM (middle), SPY."""
    from podseven.data import connect, query
    db = connect(); s = "('VIXY', 'VIXM', 'SPY')"
    if y1 <= 2024:
        d = query(db, f"select a.date, b.ticker, a.ret, abs(a.prc) prc, a.bid, a.ask from crsp.dsf a join crsp.dsenames b on a.permno = b.permno and a.date between b.namedt and b.nameendt where b.ticker in {s} and b.shrcd = 73 and a.date between '{y0}-01-01' and '{y1}-12-31'", ["date"])
    else:
        d = query(db, f"select dlycaldt date, ticker, dlyret ret, abs(dlyprc) prc, dlybid bid, dlyask ask from crsp.dsf_v2 where ticker in {s} and dlycaldt between '{y0}-01-01' and '{y1}-12-31'", ["date"])
    db.close(); d.drop_duplicates(["date", "ticker"]).to_parquet(RAW / f"funds_{y0}_{y1}.parquet")


def funds(*spans):
    d = pd.concat([pd.read_parquet(RAW / f"funds_{a}_{b}.parquet") for a, b in spans]); return d.pivot(index="date", columns="ticker", values="ret").rename(columns={"VIXY": "front", "VIXM": "mid"})[["front", "mid", "SPY"]], d


def surface(*spans):
    d = pd.concat([pd.read_parquet(RAW / f"surf_{a}_{b}.parquet") for a, b in spans]); return d.pivot(index="date", columns="days", values="iv").sort_index().dropna(subset=[30, 60, 91, 152, 182])


def forward(S, tau):
    """30-day volatility starting tau days ahead, from total variance interpolated linearly in time. tau: one number or one per day."""
    T = np.r_[0, S.columns.to_numpy(float)]; W = np.column_stack([np.zeros(len(S)), S.to_numpy() ** 2 * S.columns.to_numpy(float)]); tau = np.broadcast_to(np.asarray(tau, float), len(S))
    w = lambda t: np.array([np.interp(a, T[np.isfinite(r)], r[np.isfinite(r)]) for a, r in zip(t, W)])
    return pd.Series(np.sqrt(np.maximum(w(tau + 30) - w(tau), 1e-8) / 30), S.index)


def synthetic(S, fee=.0085):
    """Daily return of a fund that always holds the forward volatility 30 or 150 days ahead: buy at tau, a day later it is n days nearer."""
    n = np.r_[1, np.diff(S.index).astype("timedelta64[D]").astype(int)].clip(max=10)
    return pd.DataFrame({k: forward(S, t - n) / forward(S, t).shift() - 1 - fee / 252 for k, t in ENDS.items()})


def force(S, first, year_end=None):
    """Mispricing against the cooling law and velocity, known at each close. The cooling rate is refitted each January on earlier data."""
    x = np.log(S[30]); m = x.rolling(250, min_periods=120).mean(); u, dx = x - m, x.shift(-21) - x; yr = S.index.year; K, k = {}, pd.Series(np.nan, S.index)
    for y in range(first, yr.max() + 1):
        c = np.flatnonzero(yr < y); c = c[: max(len(c) - 21, 0)]; a, b = u.iloc[c], dx.iloc[c]; ok = a.notna() & b.notna()
        K[y] = -np.log(np.clip(1 + (a[ok] * b[ok]).sum() / (a[ok] ** 2).sum(), .05, .99)) / 30.4; k[yr == y] = K[y]
    out = {}
    for e, t in ENDS.items():
        cool = (m + u * np.exp(-k * t)); f = np.log(forward(S, t)); out[e] = pd.DataFrame({"p": (f - cool) * 30 / t, "s": (f - x) * 30 / t, "c": (cool - x) * 30 / t, "v": x - x.shift(5)})
    return out, K


def forecast(G, R, first, use=("p", "v"), hor=5):
    """Expected daily fund returns. Pooled through the origin over both ends, refitted each January on outcomes known by then. Signal at close t, outcome from close t+1 on."""
    sd = R.rolling(60, min_periods=50).std(); L = []
    for e in ENDS:
        y = R[e].rolling(hor).sum().shift(-hor - 1); z = G[e][list(use)].reindex(R.index); L.append(z.div(sd[e] * 21 ** .5, axis=0).assign(y=y / (sd[e] * hor ** .5), e=e, sd=sd[e]))
    D = pd.concat(L); X = D[list(use)].clip(-5, 5); F, B = {e: pd.Series(np.nan, R.index) for e in ENDS}, {}
    for t in range(first, R.index[-1].year + 1):
        old = (D.index < pd.Timestamp(t, 1, 1) - pd.Timedelta(days=12)); k = old & D.y.notna() & X.notna().all(axis=1); A = X[k].to_numpy(); B[t] = np.linalg.solve(A.T @ A, A.T @ D.y[k].clip(-4, 4).to_numpy())
        for e in ENDS:
            j = (D.index.year == t) & (D.e == e); F[e][D.index[j]] = X[j].to_numpy() @ B[t] * D.sd[j].to_numpy() / hor ** .5
    return pd.DataFrame(F), B


def positions(F, R, cap=.30, pace=.5, look=120, risk=None):
    """Weights in front, mid and SPY: minimum-variance step with SPY as a pure hedge. risk: aversion that puts the trailing usual book at 10% volatility."""
    C = ["front", "mid", "SPY"]; H = R[C].fillna(0).to_numpy(); f = F.reindex(R.index).assign(SPY=0.0)[C].to_numpy(); W, w, raw = np.zeros_like(H), np.zeros(3), np.full(H.shape, np.nan)
    for t in range(look, len(H)):
        if not np.isfinite(f[t]).all():
            continue
        S = np.cov(H[t - look + 1:t + 1].T); S = .7 * S + .3 * np.diag(np.diag(S)); raw[t] = np.linalg.solve(S, f[t]); q = raw[max(t - 249, 0):t + 1]; q = q[np.isfinite(q).all(1)]
        v = np.sqrt(np.mean(np.einsum("ij,jk,ik->i", q, S, q)) * 252); g = raw[t] * .10 / v; big = abs(g[0]) / cap; w = w + pace * (g / max(big, 1.0) - w); W[t] = w
    return pd.DataFrame(W, R.index, C)


def backtest(W, R, rf, a, b, mult=1.0, bps=(5e-4, 5e-4, 1e-4), borrow=(.04, .04, .005)):
    """Weights decided at close t are traded at close t+1 and earn from t+1 to t+2."""
    C = list(W.columns); w = W.shift(2).fillna(0.0); r = R[C].fillna(0.0).sub(rf.reindex(R.index).fillna(0.0), axis=0); drift = (W.shift(3) * (1 + R[C].fillna(0).shift())).fillna(0.0)
    o = pd.DataFrame({"gross": (w * r).sum(axis=1), "cost": mult * (((w - drift).abs() * np.array(bps)).sum(axis=1) + (w.clip(upper=0).abs() * np.array(borrow)).sum(axis=1) / 252), "lev": w.abs().sum(axis=1), "netexp": w.sum(axis=1), "held": (w != 0).sum(axis=1)})
    o["net"] = o.gross - o.cost
    return o[(o.index >= a) & (o.index <= b)]
