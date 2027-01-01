"""Peer return gaps in the coin network (reports_coins/PREREG.md)."""
import numpy as np
import pandas as pd

from . import data, perp, world

WIN = [(0, 1), (1, 3), (3, 7), (7, 14), (14, 28)]
FULL = [f"gap{b}" for _, b in WIN] + [f"wave{b}" for _, b in WIN] + ["x", "v"]
RAWS = [f"own{b}" for _, b in WIN] + ["x", "v"]
PRESSURE, PLAIN = ["pgap", "hgap"], ["x", "h"]  # reports_pressure/PREREG.md


def panel(M):
    """One row per coin and day (00:00 UTC). States use bars up to t; the outcome runs from t+8h to t+32h. Also the risk model per day."""
    F, pay = M["F"], M["pay"].fillna(0.0)
    r = np.log(F).diff()
    vol = r.rolling(180, min_periods=180).std() * 3 ** .5
    dv = M["QF"].rolling(90, min_periods=90).median() * 3
    ok = F.notna().rolling(181, min_periods=181).sum().eq(181) & (dv >= 1e7) & (vol > 0.005)
    lp, Ff, cp, heat = np.log(F), F.ffill(), pay.cumsum(), np.log(M["QF"].rolling(21, min_periods=21).mean())
    ok &= np.isfinite(heat)  # a suspended coin has no volume and cannot be traded
    rows, risk = [], {}
    for i in range(181, len(F.index)):
        t = F.index[i]
        c = np.flatnonzero(ok.iloc[i].to_numpy())
        if t.hour or len(c) < 15:
            continue
        s = vol.iloc[i, c].to_numpy()
        R = r.iloc[i - 179:i + 1, c].to_numpy()
        W = perp.network(pd.DataFrame(R))
        d = {"t": t, "coin": F.columns[c], "s": s, "dv": dv.iloc[i, c].to_numpy()}
        L = lp.iloc[:, c]
        for a, b in WIN:
            z = np.clip((L.iloc[i - 3 * a].to_numpy() - L.iloc[i - 3 * b].to_numpy()) / (s * (b - a) ** .5), -3, 3)
            d[f"own{b}"], d[f"gap{b}"], d[f"wave{b}"] = z - z.mean(), z - W @ z, W @ z - z.mean()
        x7, x14 = (cp.iloc[i, c] - cp.iloc[i - 21, c]).to_numpy(), (cp.iloc[i - 21, c] - cp.iloc[i - 42, c]).to_numpy()
        for k, q in (("x", x7), ("v", x7 - x14), ("h", heat.iloc[i, c].to_numpy())):
            q = q - q.mean()
            d[k] = np.clip(q / max(q.std(), 1e-9), -3, 3)
        d["pgap"], d["hgap"] = d["x"] - W @ d["x"], d["h"] - W @ d["h"]
        d["mom"], d["fund"] = L.iloc[i].to_numpy() - L.iloc[i - 84].to_numpy(), x7
        d = pd.DataFrame(d)
        if i + 4 < len(F.index):
            f0, f1 = Ff.iloc[i + 1, c].to_numpy(), Ff.iloc[i + 4, c].to_numpy()
            d["ret"] = f1 / f0 - 1
            d["paid"] = pay.iloc[i + 2:i + 5, c].sum().to_numpy()
            d["dead"] = F.iloc[i + 4, c].isna().to_numpy()
        rows.append(d)
        Z = (R - R.mean(0)) / R.std(0)
        lam, V = np.linalg.eigh(Z.T @ Z / len(Z))
        A = V[:, -3:] * np.sqrt(lam[-3:])
        psi = np.clip(1 - (A ** 2).sum(1), 0.1, None)
        risk[t] = A / np.sqrt(psi)[:, None], s * np.sqrt(psi)
    P = pd.concat(rows, ignore_index=True)
    y = (P.ret - P.paid) / P.s  # full profit of a long position, amendment 1
    P["y"] = (y - y.groupby(P.t).transform("mean")).clip(-5, 5)
    return P, risk


def forecasts(P, cols, first="2020-09-01", known=pd.Timedelta(hours=32), half=365):
    """Monthly refits on outcomes known by the refit day. Returns the forecast (return units), T by day, coefficients."""
    X, y, t = P[cols].to_numpy(), P.y.to_numpy(), P.t
    n = t.groupby(t).transform("size").to_numpy()
    f, T, B = np.full(len(P), np.nan), {}, {}
    for m in pd.date_range(first, t.max() + pd.Timedelta(days=31), freq="MS"):
        tr = ((t + known <= m) & P.y.notna()).to_numpy()
        te = ((t >= m) & (t < m + pd.offsets.MonthBegin(1))).to_numpy()
        if not te.any():
            continue
        w = 0.5 ** ((m - t[tr]).dt.days.to_numpy() / half) / n[tr]
        be = np.linalg.solve((X[tr] * w[:, None]).T @ X[tr], (X[tr] * w[:, None]).T @ y[tr])
        g = pd.DataFrame({"t": t[tr], "c": P.coin[tr], "f": X[tr] @ be * P.s[tr]}).pivot(index="t", columns="c", values="f").iloc[-180:]
        T[m] = 1 / (1 - np.nanmean([g.iloc[i].corr(g.iloc[i + 1]) for i in range(len(g) - 1)]))
        f[te], B[m] = X[te] @ be * P.s[te], be
    return f, pd.Series(T), pd.DataFrame(B, index=cols).T


def cost_of(dv, mult=1.0):
    return mult * (5 + np.where(dv >= 1e9, 1, np.where(dv >= 1e8, 3, 8))) / 1e4


def backtest(P, risk, f, T, a, b, mult=1.0, scale=None, borrow=0.0, days=365):
    """Days whose outcome starts in [a, b]. Volatility scaled to 10% a year unless `scale` is given."""
    P = P.assign(f=f, c=P.cost * mult if "cost" in P else cost_of(P.dv.to_numpy(), mult))
    assert np.isfinite(f[((P.t >= a) & (P.t <= pd.Timestamp(b))).to_numpy()]).all(), "missing forecasts"
    prev, pc, rows = pd.Series(dtype=float), pd.Series(dtype=float), []
    for t, d in P[(P.t >= a) & (P.t <= pd.Timestamp(b)) & P.ret.notna()].groupby("t"):
        A, sd = risk[t]
        d = d.set_index("coin")
        q = prev.reindex(d.index).fillna(0.0)
        h = T[T.index <= t].iloc[-1]
        w = pd.Series(world.step(d.f.to_numpy(), A, sd, q.to_numpy(), d.c.to_numpy() / h, borrow / days), d.index)
        gone = prev[~prev.index.isin(d.index)].abs()
        dead = d.dead.astype(float)
        cost = (d.c * (w - q).abs()).sum() + (gone * pc.reindex(gone.index).fillna(0.0013 * mult)).sum() + (0.01 * w.abs() * dead).sum() + borrow / days * w.clip(upper=0).abs().sum()
        g = w.abs().sum()
        rows.append((t, (w * d.ret).sum(), -(w * d.paid).sum(), cost, (w - q).abs().sum() + gone.sum(), g, w.sum(), (w.abs() > 1e-9).sum(), w.abs().max() / max(g, 1e-12), len(d)))
        prev, pc = (w * (1 + d.ret) * (1 - dead)).loc[lambda z: z != 0], d.c
    o = pd.DataFrame(rows, columns="t price fund cost to lev netexp held maxw n".split()).set_index("t")
    o["net"] = o.price + o.fund - o.cost
    k = 0.10 / (o.net.std() * days ** .5) if scale is None else scale
    o[["price", "fund", "cost", "to", "lev", "netexp", "net"]] *= k
    o.attrs["scale"] = k
    return o


def factors(P):
    """A: Bitcoin, coins, FF5 + Mom + ST_Rev on the day the holding starts. B adds top-minus-bottom-third coin factors, before costs."""
    k = data.kf("F-F_Research_Data_5_Factors_2x3_daily").join(data.kf("F-F_Momentum_Factor_daily")).join(data.kf("F-F_ST_Reversal_Factor_daily"))
    k = k.drop(columns="RF").fillna(0.0).rename(columns=str.strip)
    P = P[P.ret.notna()]
    r, g = P.ret - P.paid, P.groupby("t")
    out = pd.DataFrame({"BTC": r[P.coin == "BTCUSDT"].set_axis(P.t[P.coin == "BTCUSDT"]), "COINS": r.groupby(P.t).mean()})
    A = out.join(k).fillna(0.0)
    B = A.copy()
    for nme, c, s in (("cMOM", "mom", 1), ("cREV", "own1", -1), ("cCARRY", "fund", -1), ("cSIZE", "dv", -1), ("cLOWV", "s", -1)):
        q = g[c].rank(pct=True)
        B[nme] = s * (r[q > 2 / 3].groupby(P.t).mean() - r[q <= 1 / 3].groupby(P.t).mean())
    return A, B.fillna(0.0)
