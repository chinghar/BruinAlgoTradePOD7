"""E8, E16, E17, E10: weekly targets per network, no-trade band, backtest, random networks.

Targets at signal date t use only quarter-cache rows with day <= t (residuals use formation betas, E5).
"""
import numpy as np
import pandas as pd

from podseven.backtest import holding_returns, schedule

from . import fourier
from .density import corr, coherence, describe
from .networks import grow


def signal_dates(days, start, end):
    """Last trading day of each Saturday-Friday week in [start, end]; a week ending after `end` is a stub (v1 D3)."""
    d = pd.DatetimeIndex(np.unique(days))
    wk = d.to_period("W-FRI")
    last = pd.Series(d, index=d).groupby(wk).max()
    last = last[last.index.end_time.normalize() <= pd.Timestamp(end)]
    return pd.DatetimeIndex(last[(last >= pd.Timestamp(start)) & (last <= pd.Timestamp(end))].to_numpy())


def real_networks(q, m):
    return grow(q["resid"][: int(q["n_win"])].astype(float), m)


def random_networks(q, nets, rng):
    """E10: same sizes, each member replaced by a random unused pool stock of the same FF12 sector."""
    sec = q["sector"]
    used = np.zeros(len(sec), bool)
    out, fallback = [], 0
    for mem in nets:
        new = []
        for s in sec[mem]:
            cand = np.flatnonzero((sec == s) & ~used)
            if not len(cand):
                cand = np.flatnonzero(~used)
                fallback += 1
            k = rng.choice(cand)
            used[k] = True
            new.append(k)
        out.append(np.array(sorted(new)))
    return out, fallback


def ou_fit(lev):
    """Per column: lev[t+1] = a + b lev[t] + e on the formation window. Modes with b outside (0, 1) get b = 1
    (no reversion: zero forecast)."""
    x, y = lev[:-1], lev[1:]
    xm, ym = x.mean(0), y.mean(0)
    b = ((x - xm) * (y - ym)).sum(0) / ((x - xm) ** 2).sum(0)
    ok = (b > 0) & (b < 1)
    b = np.where(ok, b, 1.0)
    m = np.where(ok, (ym - b * xm) / np.where(ok, 1 - b, 1.0), 0.0)
    return b, m


def network_targets(q, mem, dates, p, net_id):
    """Rows (date, permno, net, w) for one network over the signal dates of its quarter, plus diagnostics."""
    m, s = p["method"], p["surrogate"]
    W = int(q["n_win"])
    days = q["days"]
    E = q["resid"][:, mem].astype(float)
    Cf = corr(E[:W])
    desc = describe(Cf)  # asserts the density-matrix properties
    _, V = np.linalg.eigh(Cf)
    Vr = V[:, :-1]  # relative modes; the top (network-wide) mode is not traded
    Mo = E @ Vr
    lev = np.nancumsum(Mo, 0)  # cumulative mode level from the window start (signal only, never FFT input)
    ou_b, ou_m = ou_fit(lev[:W])
    mode_var = Mo[:W].var(0)
    e_sd = E[:W].std(0)
    c_form = coherence(Cf, m["coherence"])
    bad = ~q["alive"][:, mem].all(1) | ~np.isfinite(E).all(1)
    bad[:W] = False
    dead = int(np.argmax(bad)) if bad.any() else len(days)
    lag, hold, L = m["exec_lag_days"], m["hold_days"], m["mr_lookback_days"]
    fw, cw = m["fourier_window_days"], m["coherence_window_days"]
    ahead = np.arange(lag + 1, lag + hold + 1)
    rows, diag = [], {"tests": 0, "peaks": 0, "weeks": 0, "traded": 0, "coh": []}
    f_prev = None
    for t in dates:
        i = int(np.searchsorted(days, np.datetime64(t)))
        diag["weeks"] += 1
        if i >= dead or i < max(fw, cw, L) - 1:
            continue
        jz = m.get("news_jump_z", 0.0)
        if jz > 0 and (np.abs(E[i - L + 1: i + 1]) > jz * e_sd).any():  # a member had news in the lookback
            continue
        c = coherence(corr(E[i - cw + 1: i + 1]), m["coherence"])
        diag["coh"].append(c)
        if c < m["coherence_min"] or c < m.get("coherence_rel_min", 0.0) * c_form:
            continue
        if m.get("mr_signal", "sum") == "sum":          # last L increments
            f = -(hold / L) * Mo[i - L + 1: i + 1].sum(0)
        elif m["mr_signal"] == "ou":                     # AR(1) of each mode's level on the formation window
            f = -(1 - ou_b ** hold) * (lev[i] - ou_m)
        else:                                            # formation_level: spread vs its formation-window mean
            dev = lev[i] - lev[:W].mean(0)
            f = -(hold / L) * dev
            zmin = m.get("mr_entry_z", 0.0)
            if zmin > 0:                                 # trade only large divergences (GGR-style entry)
                f = np.where(np.abs(dev) >= zmin * lev[:W].std(0), f, 0.0)
        if m["fourier"]:
            X = Mo[i - fw + 1: i + 1].T
            pk, k = fourier.test(X, m, s)
            diag["tests"] += len(pk)
            diag["peaks"] += int(pk.sum())
            if pk.any():
                f[pk] = fourier.sine_forecast(X[pk], k[pk], ahead)
        a_s = m.get("forecast_smooth", 0.0)
        if a_s > 0:                                   # EMA of mode forecasts across this quarter's signal dates
            f = f if f_prev is None else a_s * f_prev + (1 - a_s) * f
            f_prev = f
        if m.get("mode_weight", "return") == "sharpe":  # Sigma^-1 mu: divide by the mode's formation variance
            f = f / mode_var
        e = Vr @ f
        if m.get("beta_neutral", False):  # dollar-, market- and sector-neutral inside the network (formation betas)
            X = np.column_stack([np.ones(len(e)), q["beta_m"][mem], q["beta_s"][mem]])
            if m.get("neutral_liq", False):          # members' log 60-day median dollar volume at formation
                X = np.column_stack([X, np.log(q["dv"][mem])])
            if m.get("neutral_mom", False):          # members' 12-month relative residual performance at formation
                X = np.column_stack([X, E[:W].sum(0)])
            w = e - X @ np.linalg.lstsq(X, e, rcond=None)[0]
        else:
            w = e - e.mean()
        g = np.abs(w).sum()
        if not np.isfinite(g) or g == 0:
            continue
        if m.get("network_norm", "gross") == "gross":  # each network scaled to its budget
            w = w / g
        w = w * (c if m["size_by_coherence"] else 1.0)  # with network_norm none, w stays in forecast units
        if m.get("budget_invvol", False):             # equal risk per network: trailing book vol of the unit book
            v = (E[i - cw + 1: i + 1] @ (w / np.abs(w).sum())).std()
            w = w / v if v > 0 else w * 0
        diag["traded"] += 1
        rows.append(pd.DataFrame({"date": pd.Timestamp(t), "permno": q["permno"][mem], "net": net_id, "w": w}))
    return rows, diag, desc


def targets(quarters, p, start, end, nets_by_q=None):
    """All weekly target rows over [start, end]. nets_by_q: list of network lists (default: real networks)."""
    allday = np.unique(np.concatenate([q["days"] for q in quarters]))
    sd = signal_dates(allday, start, end)
    Fs = np.array([q["F"] for q in quarters], dtype="datetime64[ns]")
    qi_of = np.searchsorted(Fs, sd.to_numpy(), side="right") - 1
    rows, dg, descs, nets_used = [], [], [], []
    for qi, q in enumerate(quarters):
        dates = sd[qi_of == qi]
        nets = real_networks(q, p["method"]) if nets_by_q is None else nets_by_q[qi]
        nets_used.append(nets)
        if not len(dates):
            continue
        for j, mem in enumerate(nets):
            r, d, desc = network_targets(q, mem, dates, p, qi * 100 + j)
            rows += r
            dg.append(d)
            descs.append({**desc, "q": qi, "net": j})
    T = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["date", "permno", "net", "w"])
    T = normalize_legs(T)
    tests = sum(d["tests"] for d in dg)
    diag = {"signal_dates": len(sd), "fourier_tests": tests, "fourier_peaks": sum(d["peaks"] for d in dg),
            "peak_share": (sum(d["peaks"] for d in dg) / tests) if tests else float("nan"),
            "network_weeks": sum(d["weeks"] for d in dg), "traded_network_weeks": sum(d["traded"] for d in dg),
            "nets_per_quarter": float(np.mean([len(n) for n in nets_used])) if nets_used else 0.0,
            "coh_mean": float(np.mean([c for d in dg for c in d["coh"]])) if dg else float("nan")}
    return T, sd, diag, pd.DataFrame(descs), nets_used


def normalize_legs(T, col="w"):
    """Scale each date's positive weights to sum to 1 and negative weights to -1."""
    if T.empty:
        return T
    pos = T[col].clip(lower=0).groupby(T.date).transform("sum")
    neg = (-T[col]).clip(lower=0).groupby(T.date).transform("sum")
    T = T.copy()
    T[col] = np.where(T[col] > 0, T[col] / pos, np.where(T[col] < 0, T[col] / neg, 0.0))
    return T


def backtest(T, sd, daily, p, end):
    """Weekly periods with gross return and v1 drift-adjusted turnover, after the E17 no-trade band.

    Every signal date is a period; a date with no targets is flat (return 0)."""
    m = p["method"]
    sch = schedule(sd, daily, m["exec_lag_days"], end)
    T = T.astype({"permno": "int64"}).merge(sch, on="date")
    if len(T):
        sub = daily[daily.permno.isin(T.permno.unique())].astype({"permno": "int64"})
        T["R"] = holding_returns(sub, T)
    band = m["no_trade_band"]
    by_date = {d: g for d, g in T.groupby("date")} if len(T) else {}
    prev_w, prev_R = pd.Series(dtype=float), pd.Series(dtype=float)
    out, attrib = [], []
    for _, r in sch.iterrows():
        h = prev_w * (1 + prev_R.reindex(prev_w.index).fillna(0.0))
        if len(h):
            leg = np.sign(prev_w)
            tot = h.groupby(leg).transform("sum").abs()
            h = (h / tot).where(tot > 0, 0.0)
        g = by_date.get(r.date)
        if g is None:
            w, R, net = pd.Series(dtype=float), pd.Series(dtype=float), pd.Series(dtype=float)
        else:
            parts = []
            for _, gn in g.groupby("net"):
                ws = gn.set_index("permno").w
                hn = h.reindex(ws.index).fillna(0.0)
                keep = band > 0 and (ws - hn).abs().sum() < band * ws.abs().sum()
                parts.append(hn if keep else ws)
            w = pd.concat(parts)
            if m.get("band_level", "network") == "stock" and band > 0:  # per-stock band, works across re-formation
                ws_all = g.set_index("permno").w
                hs = h.reindex(ws_all.index).fillna(0.0)
                tol = band * ws_all.abs().mean()
                w = hs.where((ws_all - hs).abs() < tol, ws_all)
            pos, neg = w.clip(lower=0).sum(), (-w).clip(lower=0).sum()
            w = pd.Series(np.where(w > 0, w / pos if pos else 0, np.where(w < 0, w / neg if neg else 0, 0.0)),
                          index=w.index)
            R = g.set_index("permno").R
            net = g.set_index("permno").net
        idx = w.index.union(h.index)
        turnover = float((w.reindex(idx).fillna(0) - h.reindex(idx).fillna(0)).abs().sum())
        pnl = w * R.reindex(w.index)
        out.append({"date": r.date, "exec": r["exec"], "exit": r.exit, "gross": float(pnl.sum()),
                    "turnover": turnover, "n_pos": int((w != 0).sum())})
        if len(pnl):
            attrib.append(pnl.groupby(net.reindex(w.index)).sum().rename("pnl").reset_index().assign(date=r.date))
        prev_w, prev_R = w, R
    per = pd.DataFrame(out)
    att = pd.concat(attrib, ignore_index=True) if attrib else pd.DataFrame(columns=["net", "pnl", "date"])
    return per, att


def run(quarters, daily, p, start, end, nets_by_q=None):
    T, sd, diag, descs, nets = targets(quarters, p, start, end, nets_by_q)
    per, att = backtest(T, sd, daily, p, end)
    return {"periods": per, "attrib": att, "diag": diag, "descs": descs, "nets": nets, "targets": T}


def null_draws(quarters, nets, daily, p, start, end, n, seed):
    """E10: n random-network draws through the same pipeline. Returns list of period frames and fallbacks."""
    pers, fb = [], 0
    for d in range(n):
        nb = []
        for qi, (q, ns) in enumerate(zip(quarters, nets)):
            rn, f = random_networks(q, ns, np.random.default_rng([seed, d, qi]))
            nb.append(rn)
            fb += f
        T, sd, _, _, _ = targets(quarters, p, start, end, nb)
        pers.append(backtest(T, sd, daily, p, end)[0])
    return pers, fb
