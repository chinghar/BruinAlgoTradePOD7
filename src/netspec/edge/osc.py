"""Kicked damped oscillator in earnings event time (reports_heat/PREREG.md, amendment 2). Weekly, point in time."""
import numpy as np
import pandas as pd
from pandas.tseries.offsets import BDay

from . import bt, data, stocks

MAX_AGE = 13  # weeks a surprise stays live
FAC = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom", "ST_Rev"]


def week_ends(days):
    d = pd.Series(days, index=days)
    return pd.DatetimeIndex(d.groupby(d.dt.to_period("W-FRI")).last())


def weekly_returns(D, weeks):
    """Compound a daily frame over (previous week end, week end]."""
    k = np.searchsorted(weeks, D.index)  # days after the last week end are dropped
    ok = k < len(weeks)
    out = np.expm1(np.log1p(D[ok].clip(lower=-0.9999)).groupby(k[ok]).sum(min_count=1))
    out.index = weeks[out.index]
    return out


def state(D, X, m, weeks):
    """Per week x permno: q (SUE rank), v (announcement-return rank), age (weeks since usable), elig, me."""
    cols = D.columns
    pos = np.searchsorted(X["elig"].index, weeks, side="right") - 1  # last month-end <= week end
    asof = lambda f: pd.DataFrame(f.reindex(columns=cols).to_numpy()[pos], weeks, cols)
    prc, el, me = asof(X["prc"]), asof(X["elig"].astype(float)) == 1, asof(X["me"])
    ab = D.sub(D.where(asof_daily(X["elig"], D)).mean(axis=1), axis=0)
    cum = np.vstack([np.zeros(len(cols)), np.log1p(ab.fillna(0).clip(lower=-0.99)).cumsum().to_numpy()])
    e = m[m["permno"].isin(cols)].copy()
    e["use"] = e["kd"] + BDay(1)
    days = D.index
    i0 = np.searchsorted(days, e["anndats"]) - 1          # day before the announcement
    i1 = np.searchsorted(days, e["use"], side="right")    # through the usable day
    wk = np.searchsorted(weeks, e["use"])
    ok = (i0 >= 0) & (i1 > i0) & (wk < len(weeks)) & (e["use"] <= days[-1]).to_numpy()
    e, i0, i1, wk = e[ok], i0[ok], i1[ok], wk[ok]
    j = cols.get_indexer(e["permno"])
    e = e.assign(j=j, wk=wk, ear=cum[i1, j] - cum[i0, j]).sort_values("kd").drop_duplicates(["j", "wk"], keep="last")
    blank = lambda: np.full((len(weeks), len(cols)), np.nan)
    S, V, A = blank(), blank(), blank()
    S[e["wk"], e["j"]], V[e["wk"], e["j"]], A[e["wk"], e["j"]] = e["surp"], e["ear"], e["wk"]
    f = lambda a: pd.DataFrame(a, weeks, cols).ffill(limit=MAX_AGE - 1)
    S, V, A = f(S), f(V), f(A)
    el = el & S.notna()
    rk = lambda x: x.where(el).rank(axis=1, pct=True) - 0.5
    return dict(q=rk(S / prc), v=rk(V), age=(-A).add(np.arange(len(weeks)), axis=0), elig=el, me=me)


def asof_daily(elig, D):
    """Universe membership as of the last month-end strictly before each day."""
    pos = np.searchsorted(elig.index, D.index, side="left") - 1
    a = elig.reindex(columns=D.columns).to_numpy()[np.maximum(pos, 0)]
    a[pos < 0] = False
    return pd.DataFrame(a.astype(bool), D.index, D.columns)


def fit(Z, R, a, b):
    """By-age slopes of next week's cross-sectionally demeaned return on (q, v), then B exp(-age/T) for each."""
    nx = R.shift(-1)
    nx.index = R.index
    real = pd.Series(R.index, R.index).shift(-1)
    use = (R.index >= a) & (real <= b).to_numpy()
    y = nx.where(Z["elig"])
    y = y.sub(y.mean(axis=1), axis=0).to_numpy()[use]
    q, v, g = (Z[k].to_numpy()[use] for k in ("q", "v", "age"))
    ok = np.isfinite(y) & np.isfinite(q) & np.isfinite(v)
    rows = []
    for k in range(MAX_AGE):
        i = ok & (g == k)
        M = np.column_stack([np.ones(i.sum()), q[i], v[i]])
        rows.append(np.linalg.lstsq(M, y[i], rcond=None)[0][1:])
    beta = pd.DataFrame(rows, columns=["q", "v"])
    par, k = {}, np.arange(MAX_AGE)
    for c in beta:  # least squares over a grid of damping times; closed form for B
        T = np.geomspace(0.5, 100, 200)
        E = np.exp(-k[:, None] / T)
        B = (E * beta[c].to_numpy()[:, None]).sum(0) / (E ** 2).sum(0)
        i = ((beta[c].to_numpy()[:, None] - B * E) ** 2).sum(0).argmin()
        par[c] = dict(B=float(B[i]), T=float(T[i]), flat=float(beta[c].mean()))
    return par, beta


def scores(Z, par):
    d = lambda c: par[c]["B"] * np.exp(-Z["age"] / par[c]["T"]) * Z[c]
    return {"BASE": Z["q"], "spring_damped": d("q"), "inertia_damped": d("v"),
            "both_undamped": par["q"]["flat"] * Z["q"] + par["v"]["flat"] * Z["v"], "oscillator": d("q") + d("v")}


def factors_weekly(weeks):
    f = data.kf("F-F_Research_Data_5_Factors_2x3_daily").join(data.kf("F-F_Momentum_Factor_daily")).join(data.kf("F-F_ST_Reversal_Factor_daily"))
    f.columns = [c.strip() for c in f.columns]
    return weekly_returns(f[FAC], weeks)


def perf(S, Z, R, F, a, b, bps=10, base=None):
    w = stocks.book(S, Z["elig"] & S.notna(), 0.2, np.sqrt(Z["me"]))
    o = bt.run(w, R, bps)
    o["net"] -= 0.0025 / 52
    o = o[(o.index >= a) & (o.index <= b)]
    f = F.reindex(o.index)
    al, t, _ = bt.alpha(o["net"], f if base is None else f.assign(base=base), 6)
    eq = (1 + o["net"]).cumprod()
    return dict(n=len(o), sr_gross=bt.sharpe(o["gross"], 52), sr_net=bt.sharpe(o["net"], 52), ann=o["net"].mean() * 52, vol=o["net"].std() * 52 ** .5,
                maxdd=(eq / eq.cummax().clip(lower=1) - 1).min(), to_wk=o["turnover"].mean(), alpha=al * 52, t=t), o["net"]
