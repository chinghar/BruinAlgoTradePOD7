"""Onsager portfolio dynamics for closed-end funds: spring forces against dry trading friction (reports_cef/PREREG.md, amendment 2)."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from sklearn.covariance import ledoit_wolf

from . import bt, cef


def states(end, clock, start="1999-01-31", W=None, x=None, N=None, lag_days=3):
    """List of period states. Clock 'M': month-end signal, trade 3 days later. 'W': week-end signal, trade next day, NAV >= 3 days old."""
    if W is None:
        W = cef.daily(end)
        x, N = cef.discounts(W, end)
    days, months = W["mid"].index, x.index
    x = x.where(x.abs() < 0.7)
    rest = x.rolling(36, min_periods=12).mean()
    R = W["r"].fillna(0).clip(lower=-0.99)
    cum = np.log1p(R).cumsum()
    hs, vol = W["hs"].ffill(limit=5), W["r"].rolling(252, min_periods=120).std()
    dv = W["dv"].fillna(0).rolling(60, min_periods=40).median()
    mlast = days.searchsorted(months, side="right") - 1  # last trading day of each month
    if clock == "M":
        sig, delay, lag = mlast, lag_days, 0
    else:
        s = pd.Series(np.arange(len(days)), days)
        sig, delay, lag = s.groupby(days.to_period("W-FRI")).last().to_numpy(), 1, 3
    i0 = days.searchsorted(pd.Timestamp(start))
    jobs = [(a, a + delay, b + delay) for a, b in zip(sig[:-1], sig[1:]) if a >= i0 and b + delay < len(days)]
    pc = {}

    def one(job):
        d, e0, e1 = job
        m = np.searchsorted(mlast + lag, d, side="right") - 1
        ok = (x.iloc[m].notna() & rest.iloc[m].notna() & (W["mid"].iloc[d] >= 3) & (dv.iloc[d] >= 250e3) & vol.iloc[d].gt(0) & W["mid"].iloc[e0].notna())
        nodes = ok.index[ok]
        P = cef.peers(N, months[m], nodes)
        has = P.sum(1) > 0
        nodes, P = nodes[has], P[np.ix_(has, has)]
        s = P.sum(1, keepdims=True)
        P = P / np.where(s > 0, s, 1)
        j = cum.columns.get_indexer(nodes)
        C = cum.to_numpy()
        since = C[d, j] - C[mlast[m], j]
        xt = x.iloc[m][nodes].to_numpy() + since - P @ since
        if clock == "M":
            v = np.nan_to_num(xt - x.iloc[m - 1][nodes].to_numpy())
        else:
            wk = C[d, j] - C[max(d - 5, 0), j]
            v = wk - P @ wk
        F = pd.DataFrame({"inertia": v, "nav": -xt, "rest": -(xt - rest.iloc[m][nodes].to_numpy()), "peer": -(xt - P @ xt)}, index=nodes)
        Z = R.to_numpy()[d - 251:d + 1, j]
        sd = Z.std(0)
        corr = ledoit_wolf((Z - Z.mean(0)) / sd)[0]
        q = hs.iloc[e0][nodes]
        return dict(F=F, P=P, y=pd.Series(np.expm1(C[e1, j] - C[e0, j]), nodes), hs=q.fillna(q.median()), sd=sd * np.sqrt(e1 - e0), corr=corr,
                    dv=dv.iloc[d][nodes], signal=days[d], entry=days[e0], exit=days[e1], x=pd.Series(xt, nodes))

    with ThreadPoolExecutor(4) as ex:
        return list(ex.map(one, jobs))


def fit(S, a, b, forces=cef.FORCES):
    return cef.fit({s["signal"]: s for s in S}, a, b, forces)


def forecast(s, coef):
    f = sum(c * s["F"][k] for k, c in coef.items())
    return f - f.mean()


def horizon(S, coef, b):
    """Periods the force lasts: 1 / (1 - rho), rho = mean cross-sectional correlation of consecutive forecasts up to b."""
    f = [forecast(s, coef) for s in S if s["exit"] <= pd.Timestamp(b)]
    return 1 / (1 - np.mean([np.corrcoef(*pd.concat([u, v], axis=1).dropna().T.to_numpy())[0, 1] for u, v in zip(f[:-1], f[1:])]))


def step(f, corr, sd, prev, c, b, tol=1e-5, iters=3000):
    """argmin w'Sw/2 - f'w + sum c|w - prev| + b sum max(-w, 0), S = sd corr sd. FISTA in z = w sd, exact 1-D prox by candidates."""
    g, p, k, h = f / sd, prev * sd, c / sd, b / sd
    L = np.linalg.eigvalsh(corr)[-1] * 1.001
    z = u = p.copy()
    th = 1.0
    for _ in range(iters):
        v = u - (corr @ u - g) / L
        cand = np.stack([v - (k - 0) / L, v + k / L, v - (k - h) / L, v + (k + h) / L, p, np.zeros_like(p)])
        obj = L / 2 * (cand - v) ** 2 + k * np.abs(cand - p) + h * np.maximum(-cand, 0)
        new = cand[obj.argmin(0), np.arange(len(v))]
        if (u - new) @ (new - z) > 0:  # restart momentum
            th = 1.0
        t2 = (1 + np.sqrt(1 + 4 * th * th)) / 2
        u = new + (th - 1) / t2 * (new - z)
        done = np.abs(new - z).max() < tol * max(np.abs(new).max(), 1e-12)
        z, th = new, t2
        if done:
            break
    return z / sd


def backtest(S, coef, H, a, b, ppy, mult=1.0, borrow=0.03, extra_bps=5.0, scale=None):
    """Positions chosen with the same friction and borrow that are then charged. Returns are per $1 long + $1 short on average (`scale`)."""
    prev, rows = pd.Series(dtype=float), []
    for s in S:
        if s["entry"] < pd.Timestamp(a) - pd.Timedelta(days=200) or s["exit"] > pd.Timestamp(b):
            continue
        ix = s["F"].index
        f, c = forecast(s, coef), mult * (s["hs"] + extra_bps / 1e4)
        w = pd.Series(step(f.to_numpy(), s["corr"], s["sd"], prev.reindex(ix).fillna(0).to_numpy(), c.to_numpy() / H, borrow / ppy), ix)
        al = ix.union(prev.index)
        dw = (w.reindex(al).fillna(0) - prev.reindex(al).fillna(0)).abs()
        cost = (dw * c.reindex(al).fillna(c.median())).sum()
        gross = (w * s["y"]).sum()
        part = (dw.reindex(ix) / s["dv"]).sort_values()  # traded value over daily volume, per unit of book
        part = part[dw.reindex(part.index).cumsum() >= 0.9 * dw.reindex(ix).sum()].iloc[0]
        rows.append((s["exit"], s["entry"], gross, gross - cost - borrow / ppy * -w.clip(upper=0).sum(), dw.sum(), cost, s["y"].mean(), len(w),
                     w.abs().sum(), w.sum(), (w != 0).sum(), w.abs().max() / w.abs().sum(), part))
        prev = w * (1 + s["y"])
        prev = prev[prev != 0]
    o = pd.DataFrame(rows, columns=["exit", "entry", "gross", "net", "to", "cost", "univ", "n", "lev", "netexp", "held", "maxw", "part"]).set_index("exit")
    o = o[o.entry >= pd.Timestamp(a)]
    k = 2 / o.lev.mean() if scale is None else scale
    o[["gross", "net", "to", "cost", "lev", "netexp", "part"]] *= k
    o.attrs["scale"] = k
    return o


def stats(o, ppy, base=None):
    f = cef.factors(o)
    al, t, _ = bt.alpha(o["net"], f if base is None else f.assign(base=base), 6)
    eq = o["net"].cumsum()
    return dict(n=len(o), sr_gross=bt.sharpe(o["gross"], ppy), sr_net=bt.sharpe(o["net"], ppy), ann_net=o["net"].mean() * ppy, vol=o["net"].std() * ppy ** .5,
                maxdd=(eq - eq.cummax().clip(lower=0)).min(), to_yr=o["to"].mean() * ppy, cost_yr=o["cost"].mean() * ppy, alpha=al * ppy, t=t,
                held=o["held"].mean(), maxw=o["maxw"].mean(), netexp=o["netexp"].mean(), cap_musd=0.1 / o["part"].median() / 1e6)
