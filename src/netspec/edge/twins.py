"""Share-class pairs as stiff springs with dry friction (reports_twins/PREREG.md)."""
from itertools import combinations

import numpy as np
import pandas as pd

from . import data, seal

RAW = seal.ROOT / "data" / "v2" / "raw" / "twins"
LAM, CAP, TOTAL = 100.0, 0.10, 2.0
ST = ["x", "v", "n"]


def pull(y0, y1):
    from podseven.data import connect, query
    assert y0 >= 1997, "1973-1996 is sealed"
    RAW.mkdir(parents=True, exist_ok=True)
    db, a, b = connect(), f"{y0}-01-01", f"{y1}-12-31"
    names = f"from crsp.dsenames where shrcd in (10, 11, 12, 18) and exchcd in (1, 2, 3) and nameendt >= '{a}' and namedt <= '{b}'"
    multi = f"select permco {names} group by permco having count(distinct permno) > 1"
    query(db, f"select permco, permno, namedt, nameendt, exchcd, comnam, shrcls {names} and permco in ({multi})", ["namedt", "nameendt"]).to_parquet(RAW / f"names_{y0}_{y1}.parquet")
    ids = f"select distinct permno {names} and permco in ({multi})"
    query(db, f"select permno, date, prc, ret, vol, bid, ask, cfacpr from crsp.dsf where date between '{a}' and '{b}' and permno in ({ids})", ["date"]).to_parquet(RAW / f"dsf_{y0}_{y1}.parquet")
    query(db, f"select permno, dlstdt, dlret, dlstcd from crsp.dsedelist where dlstdt between '{a}' and '{b}' and dlstcd >= 200 and permno in ({ids})", ["dlstdt"]).to_parquet(RAW / f"del_{y0}_{y1}.parquet")
    db.close()


def load(y0, y1):
    """Per share: midpoint, midpoint total return, dollar volume, half-spread, price. Wide frames, dates by PERMNO."""
    n, d, e = (pd.read_parquet(RAW / f"{k}_{y0}_{y1}.parquet") for k in ("names", "dsf", "del"))
    d = d.drop_duplicates(["permno", "date"]).astype({"permno": int})
    d = d.merge(n.astype({"permno": int}), on="permno")
    d = d[(d.date >= d.namedt) & (d.date <= d.nameendt)].drop_duplicates(["permno", "date"]).sort_values(["permno", "date"])
    p = d.prc.abs()
    good = (d.bid > 0) & (d.ask >= d.bid) & ((d.ask - d.bid) / (d.ask + d.bid) < 0.10)
    d["mid"] = ((d.bid + d.ask) / 2).where(good, p)
    d["hs"] = ((d.ask - d.bid) / (d.ask + d.bid)).where(good)
    k = d.mid / p
    d["r"] = (1 + d.ret) * k / k.groupby(d.permno).shift() - 1
    d["dv"] = p * d.vol * np.where((d.exchcd == 3) & (d.date < "2002-01-01"), 0.5, 1.0)
    d["adj"], d["px"] = d.mid / d.cfacpr, p
    W = {c: d.pivot(index="date", columns="permno", values=c) for c in ("adj", "r", "dv", "hs", "px")}
    for q, t, x in e[["permno", "dlstdt", "dlret"]].itertuples(index=False):  # delisting return on the day after the last price
        if q in W["r"]:
            last = W["px"][q].last_valid_index()
            i = W["r"].index.searchsorted(last) + 1 if last is not None else len(W["r"])
            if i < len(W["r"]):
                W["r"].iloc[i, W["r"].columns.get_loc(q)] = x if pd.notna(x) else -0.3
    co = n.drop_duplicates("permno").astype({"permno": int}).set_index("permno").permco
    pairs = [(a, b) for _, g in co.groupby(co) for a, b in combinations(sorted(g.index), 2) if a in W["px"] and b in W["px"] and (W["px"][a].notna() & W["px"][b].notna()).sum() > 260]
    return W, pairs


def panel(W, pairs):
    """Wide arrays, dates by pair: states at t, daily return difference d (first minus second share), costs, eligibility."""
    a, b = [p[0] for p in pairs], [p[1] for p in pairs]
    take = lambda k, c: W[k][c].set_axis(range(len(pairs)), axis=1)
    G = np.log(take("adj", a) / take("adj", b))
    ra, rb = take("r", a), take("r", b)
    d = (ra.fillna(0) - rb.fillna(0)).where(ra.notna() | rb.notna())
    va, vb = take("dv", a), take("dv", b)
    med = lambda z: z.rolling(60, min_periods=60).median()
    ha, hb = take("hs", a), take("hs", b)
    both = G.notna() & ha.notna() & hb.notna()
    a5, b5 = np.log1p(ra).rolling(5).sum(), np.log1p(rb).rolling(5).sum()
    cor = a5.rolling(250, min_periods=240).corr(b5)
    ok = both & (take("px", a) >= 5) & (take("px", b) >= 5) & (med(va) >= 1e5) & (med(vb) >= 1e5) & (med(ha) <= .01) & (med(hb) <= .01) & (cor >= 0.7) & (G.notna().rolling(250).sum() >= 245)
    s = np.sign(va.rolling(250, min_periods=200).sum() - vb.rolling(250, min_periods=200).sum()).replace(0, 1.0)
    m = G.rolling(120, min_periods=110).mean()
    x, v = (G - m).clip(-.2, .2), (G - G.shift(5)).clip(-.2, .2)
    xs = (x * s).where(ok)
    n = (xs.sum(axis=1).to_numpy()[:, None] - xs) / np.maximum(ok.sum(axis=1).to_numpy()[:, None] - 1, 1)
    cost = np.maximum(med(ha), ha) + np.maximum(med(hb), hb) + 1e-3
    y = d.fillna(0).rolling(10).sum().shift(-11)
    alive = G.notna()
    return dict(ok=ok, s=s, x=x * s, v=v * s, n=n, y=(y * s).where(ok), raw=x, sdG=G.rolling(120, min_periods=110).std(), d=d, var=d.rolling(120, min_periods=110).var().clip(.002 ** 2, None), cost=cost, alive=alive, adv=np.minimum(med(va), med(vb)))


def forecasts(Q, first=1999):
    """Refits each January on outcomes known by then. f: expected daily return difference, first minus second share."""
    ix = Q["ok"].index
    f, T, B = pd.DataFrame(np.nan, ix, Q["ok"].columns), {}, {}
    L = pd.DataFrame({k: Q[k].stack(future_stack=True) for k in ST + ["y", "ok"]})
    L = L[L.ok.astype(bool)].drop(columns="ok").dropna(subset=ST)
    day = L.index.get_level_values(0)
    pos = pd.Series(range(len(ix)), ix)
    for yr in range(first, ix[-1].year + 1):
        i0 = ix.searchsorted(pd.Timestamp(f"{yr}-01-01"))
        tr = (pos[day].to_numpy() + 11 < i0) & L.y.notna().to_numpy()
        D = L[tr]
        w = 1 / D.groupby(level=0).y.transform("size").to_numpy()
        Z = np.column_stack([np.ones(len(D)), D[ST]])
        be = np.linalg.solve((Z * w[:, None]).T @ Z, (Z * w[:, None]).T @ D.y.clip(-.2, .2).to_numpy())
        g = pd.Series(Z @ be, D.index).unstack()
        g0, g1 = g.to_numpy()[:-1], g.to_numpy()[1:]
        k = np.isfinite(g0) & np.isfinite(g1)
        T[yr] = float(np.clip(1 / (1 - np.corrcoef(g0[k], g1[k])[0, 1]), 1, 60))
        row = slice(i0, ix.searchsorted(pd.Timestamp(f"{yr + 1}-01-01")))
        f.iloc[row] = (be[0] + sum(be[j + 1] * Q[c].iloc[row] for j, c in enumerate(ST))) * Q["s"].iloc[row] / 10
        B[yr] = be
    return f.where(Q["ok"]), T, pd.DataFrame(B, index=["const"] + ST).T


def stick(f, s2, prev, k, b, nu=0.0):
    """argmin LAM/2 s2 w^2 - f w + (b + nu)|w| + k|w - prev| on [-CAP, CAP], one pair at a time. Convex, so the best clipped candidate is exact."""
    h = b + nu
    c = np.stack([np.clip((f - p * h - q * k) / (LAM * s2), -CAP, CAP) for p in (1, -1) for q in (1, -1)] + [0 * f, np.clip(prev, -CAP, CAP)])
    J = LAM / 2 * s2 * c ** 2 - f * c + h * np.abs(c) + k * np.abs(c - prev)
    return c[J.argmin(0), np.arange(len(f))]


def book(Q, f=None, T=None, a="1999-01-01", b="2012-12-31", mult=1.0, borrow=0.03):
    """Daily returns on capital. f=None gives PLAIN, the two-standard-deviation rule. Weights decided at t earn from the close of t+1."""
    ix = Q["ok"].index
    A = {k: Q[k].to_numpy() for k in ("ok", "raw", "sdG", "d", "var", "cost", "alive", "adv")}
    F = None if f is None else f.to_numpy()
    w, wait, rows, last = np.zeros(A["ok"].shape[1]), np.zeros(A["ok"].shape[1]), [], np.full(A["ok"].shape[1], 0.01)
    trades = []
    for i in range(ix.searchsorted(pd.Timestamp(a)), len(ix)):
        if ix[i] > pd.Timestamp(b):
            break
        gain = float(np.nansum(w * np.nan_to_num(A["d"][i])))  # held over day i
        fee = borrow / 252 * np.abs(w).sum()
        c = np.where(np.isfinite(A["cost"][i]), A["cost"][i], last) * mult
        last = np.where(np.isfinite(A["cost"][i]), A["cost"][i], last)
        dead = ~A["alive"][i]
        new = np.where(dead, 0.0, wait)  # yesterday's decision is traded at today's close
        dw = np.abs(new - w)
        paid = float((dw * (c + 0.01 * dead)).sum())
        rows.append((ix[i], gain, paid, fee, dw.sum(), np.abs(new).sum(), (new != 0).sum(), int(A["ok"][i].sum())))
        j = dw > 0
        trades.append(np.column_stack([dw[j], A["adv"][i][j]]))
        w = new
        ok = A["ok"][i]
        if F is None:
            x, sd = A["raw"][i], A["sdG"][i]
            wait = np.where(ok & (w == 0) & (np.abs(x) > 2 * sd), -CAP * np.sign(x), np.where(ok & (w * x < 0), w, 0.0))
            wait *= min(1.0, TOTAL / max(np.abs(wait).sum(), 1e-9))
        else:
            wait = np.zeros_like(w)
            z = ok & np.isfinite(F[i]) & np.isfinite(A["var"][i]) & np.isfinite(A["cost"][i])
            q = (F[i][z], A["var"][i][z], w[z], A["cost"][i][z] * mult / T[ix[i].year], borrow / 252)
            s = stick(*q)
            if np.abs(s).sum() > TOTAL:
                lo, hi = 0.0, np.abs(q[0]).max() + q[3].max()
                for _ in range(40):
                    m = (lo + hi) / 2
                    lo, hi = (m, hi) if np.abs(stick(*q, m)).sum() > TOTAL else (lo, m)
                s = stick(*q, hi)
            wait[z] = s
    o = pd.DataFrame(rows, columns="date gross cost borrow to side held pairs".split()).set_index("date")
    o["net"] = o.gross - o.cost - o.borrow
    t = np.vstack(trades)
    t = t[np.isfinite(t[:, 1])]
    if len(t):  # capital at which 90% of traded value stays within 10% of daily volume
        k = np.argsort(0.1 * t[:, 1] / t[:, 0]); share = 1 - np.cumsum(t[k, 0]) / t[:, 0].sum()
        o.attrs["cap_musd"] = float((0.1 * t[k, 1] / t[k, 0])[np.searchsorted(-share, -0.9)] / 1e6)
    return o


def monthly(o):
    m = o[["gross", "cost", "borrow", "net", "to"]].groupby(o.index + pd.offsets.MonthEnd(0)).sum()
    return m.join(o[["side", "held", "pairs"]].groupby(o.index + pd.offsets.MonthEnd(0)).mean())


def factors(Q):
    k = data.kf("F-F_Research_Data_5_Factors_2x3_daily").join(data.kf("F-F_Momentum_Factor_daily")).join(data.kf("F-F_ST_Reversal_Factor_daily"))
    k = k.drop(columns="RF").fillna(0.0).rename(columns=str.strip)
    k["TWINS"] = (Q["d"] * Q["s"]).where(Q["ok"].shift(1, fill_value=False)).mean(axis=1)
    k = k[k.index >= "1997-01-01"].fillna(0.0)
    return k.groupby(k.index + pd.offsets.MonthEnd(0)).sum()
