"""Perpetual-spot gaps as stick-slip springs in a network of coins (reports_perp/PREREG.md)."""
import numpy as np
import pandas as pd

from . import data, seal

RAW = seal.ROOT / "data" / "v2" / "raw" / "perp"
STABLE = {"USDCUSDT", "BUSDUSDT", "TUSDUSDT", "FDUSDUSDT", "USDPUSDT", "DAIUSDT", "USTCUSDT", "USTUSDT", "EURUSDT", "USDEUSDT", "XUSDUSDT", "USD1USDT", "BFUSDUSDT"}
CAPITAL, COIN, TOTAL, GATE = 1.5, 0.05, 2 / 3, 0.10  # reports_perp/PREREG.md
SETS = {"FULL": ["x", "g", "v", "n", "nv"], "OWN": ["x", "g", "v"]}


def load(y0, y1):
    """8-hour bars labelled by their end: perpetual F, spot S (same units), funding paid at or before the end, dollar volumes."""
    rd = lambda k: pd.concat([pd.read_parquet(RAW / f"{k}_{y}.parquet") for y in range(y0, y1 + 1)], ignore_index=True)
    pr = pd.read_parquet(RAW / "pairs.parquet")
    pr = pr[~pr.spot.isin(STABLE)].drop_duplicates("perp").set_index("perp")
    end = lambda t: pd.to_datetime(t, unit="ms").dt.floor("8h") + pd.Timedelta(hours=8)
    wide = lambda d, v: d.assign(t=end(d.t)).drop_duplicates(["t", "sym"]).pivot(index="t", columns="sym", values=v)
    p, s, f = rd("perp"), rd("spot"), rd("fund")
    F, QF, S, QS = wide(p, "close"), wide(p, "qv"), wide(s, "close"), wide(s, "qv")
    ix = pd.date_range(F.index[0], F.index[-1], freq="8h")
    c = [k for k in pr.index if k in F and pr.spot[k] in S]
    sp = pr.spot[c]
    S, QS = S[sp].set_axis(c, axis=1) * pr.k[c].to_numpy(), QS[sp].set_axis(c, axis=1)
    f = f[f.sym.isin(c)]
    pay = f.assign(t=pd.to_datetime(f.t, unit="ms").dt.round("h").dt.ceil("8h")).groupby(["t", "sym"]).rate.sum().unstack()
    return {k: v.reindex(ix).reindex(columns=c) for k, v in dict(F=F[c], S=S, pay=pay, QF=QF[c], QS=QS).items()}


def network(dg, k=10, least=90):
    """Row-normalized matrix of the k coins whose gap changes correlate most with each coin's."""
    c = dg.sub(dg.mean(axis=1), axis=0).corr(min_periods=least).to_numpy(copy=True)
    np.fill_diagonal(c, np.nan)
    W = np.zeros_like(c)
    for i, r in enumerate(c):
        j = np.argsort(-np.nan_to_num(r, nan=-9))[:k]
        W[i, j[np.isfinite(r[j])]] = 1
    return W / np.maximum(W.sum(1, keepdims=True), 1)


def panel(M, day=0):
    """One row per coin and decision (00:00 UTC on `day`). States use bars up to t; the outcome runs from t+8h to t+7d+8h."""
    F, S, pay = M["F"], M["S"], M["pay"].fillna(0.0)
    gap = np.log(F / S)
    both = F.notna() & S.notna()
    vol = np.minimum(M["QF"].rolling(90, min_periods=90).median(), M["QS"].rolling(90, min_periods=90).median()) * 3
    big = M["QF"].rolling(90, min_periods=90).median() * 3
    x, dg = pay.where(both).rolling(21, min_periods=21).sum(), gap.diff()
    g = gap.rolling(9, min_periods=9).mean()
    ok = both.rolling(90, min_periods=90).sum().eq(90) & (vol >= 1e7) & (gap.abs() < GATE)
    Ff, Sf = F.ffill(), S.ffill()
    rows = []
    for i in range(180, len(F.index)):
        t = F.index[i]
        if t.weekday() != day or t.hour:
            continue
        c = np.flatnonzero(ok.iloc[i].to_numpy())
        if len(c) < 5:
            continue
        W = network(dg.iloc[i - 179:i + 1, c])
        X, V = x.iloc[i, c].to_numpy(), (x.iloc[i, c] - x.iloc[i - 21, c]).fillna(0.0).to_numpy()
        d = pd.DataFrame({"t": t, "coin": F.columns[c], "x": X, "g": g.iloc[i, c].to_numpy(), "v": V, "n": W @ X - X, "nv": W @ V, "big": big.iloc[i, c].to_numpy()})
        if i + 22 < len(F.index):
            a, b = i + 1, i + 22
            s0, f0 = Sf.iloc[a, c].to_numpy(), Ff.iloc[a, c].to_numpy()
            path = (Sf.iloc[a + 1:b + 1, c].to_numpy() - s0 - Ff.iloc[a + 1:b + 1, c].to_numpy() + f0) / s0
            d["carry"] = (pay.iloc[a + 1:b + 1, c].to_numpy() * Ff.iloc[a + 1:b + 1, c].to_numpy() / s0).sum(0)
            d["y"] = path[-1] + d.carry
            d["up"] = np.nanmax(Ff.iloc[a + 1:b + 1, c].to_numpy() / f0, axis=0) - 1  # worst weekly rise, for margin
            d["dead"] = ~both.iloc[b, c].to_numpy()
        rows.append(d)
    return pd.concat(rows, ignore_index=True)


def fit(P, cols, b):
    """Pooled OLS, weeks weighted equally, week-clustered t. Only outcomes that end by b."""
    d = P[(P.t + pd.Timedelta(days=7, hours=8) <= pd.Timestamp(b)) & P.y.notna()]
    Z = np.column_stack([np.ones(len(d)), d[cols]])
    w = 1 / d.groupby("t").t.transform("size").to_numpy()
    y = d.y.clip(-.05, .05).to_numpy()
    A = np.linalg.inv((Z * w[:, None]).T @ Z)
    be = A @ (Z * w[:, None]).T @ y
    e = pd.DataFrame(Z * (w * (y - Z @ be))[:, None]).groupby(d.t.to_numpy()).sum().to_numpy()
    return pd.Series(be, ["const"] + cols), pd.Series(be / np.sqrt(np.diag(A @ (e.T @ e) @ A)), ["const"] + cols)


def forecast(P, be):
    return P.x.to_numpy() if be is None else be["const"] + P[list(be.index[1:])].to_numpy() @ be.iloc[1:].to_numpy()


def horizon(P, f):
    w = P.assign(f=f).pivot(index="t", columns="coin", values="f")
    r = [w.iloc[i].corr(w.iloc[i + 1]) for i in range(len(w) - 1)]
    return 1 / (1 - min(np.nanmean(r), 0.95))


def slip(f, c, prev, cap, total):
    """argmax sum f w - sum c |w - prev|, 0 <= w <= cap, sum w <= total. Linear, so solved by a price nu on capital."""
    def at(nu):
        w = np.where(f - nu > c, cap, np.where(f - nu < -c, 0.0, np.minimum(prev, cap)))
        return w
    if at(0.0).sum() <= total:
        return at(0.0)
    lo, hi = 0.0, np.abs(f).max() + c.max() + 1e-9
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if at(mid).sum() > total else (lo, mid)
    a, b = at(hi), at(lo)  # b is just over the limit: fill the marginal coins in part
    d = b.sum() - a.sum()
    return a + (b - a) * (total - a.sum()) / d if d > 0 else a


def cost_of(big, mult=1.0):
    return mult * (15 + 2 * np.where(big >= 1e9, 1, np.where(big >= 1e8, 3, 8))) / 1e4


def backtest(P, f, T, a, b, mult=1.0, trade_mult=None):
    """Weekly excess return on capital for holding weeks starting in [a, b]. trade_mult: friction the rule believes in."""
    rf = data.kf("F-F_Research_Data_5_Factors_2x3_daily")["RF"]
    P = P.assign(f=f, c=cost_of(P.big.to_numpy(), mult))
    prev, pc, rows = pd.Series(dtype=float), pd.Series(dtype=float), []
    for t, d in P[(P.t >= a) & (P.t <= b) & P.y.notna()].groupby("t"):
        h = rf[(rf.index > t) & (rf.index <= t + pd.Timedelta(days=7))].sum() * CAPITAL
        d = d.set_index("coin")
        q = prev.reindex(d.index).fillna(0.0)
        w = pd.Series(slip((d.f - h).to_numpy(), d.c.to_numpy() / T, q.to_numpy(), COIN, TOTAL), d.index)
        gone = prev[~prev.index.isin(d.index)]
        paid = (d.c * (w - q).abs()).sum() + (gone * pc.reindex(gone.index)).sum() + (0.01 * w * d.dead.astype(float)).sum()
        rows.append((t, (w * d.y).sum(), (w * d.carry).sum(), paid, h * w.sum(), w.sum(), (w > 1e-9).sum(), (w - q).abs().sum() + gone.sum(), len(d), (w * d.up).sum()))
        prev, pc = (w * (~d.dead)).loc[lambda z: z > 1e-12], d.c
    o = pd.DataFrame(rows, columns="t gross carry cost rf inv held to n up".split()).set_index("t")
    o["net"] = o.gross - o.cost - o.rf
    return o


def weekly_factors(M, ts):
    """Same holding weeks: Bitcoin, equal-weighted coins, FF5 + Mom + ST_Rev."""
    f = data.kf("F-F_Research_Data_5_Factors_2x3_daily").join(data.kf("F-F_Momentum_Factor_daily")).join(data.kf("F-F_ST_Reversal_Factor_daily"))
    f = f.drop(columns="RF").fillna(0.0).rename(columns=str.strip)
    S, out = M["S"].ffill(), []
    for t in ts:
        i = S.index.get_loc(t)
        r = S.iloc[i + 22] / S.iloc[i + 1] - 1
        out.append({"BTC": r["BTCUSDT"], "COINS": r.clip(-.9, 3).mean(), **f[(f.index > t) & (f.index <= t + pd.Timedelta(days=7))].sum().to_dict()})
    return pd.DataFrame(out, index=ts)
