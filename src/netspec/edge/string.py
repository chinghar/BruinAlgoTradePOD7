"""Treasury bonds as an elastic string: each bond is held by springs to its neighbours on the curve (reports_tsy/PREREG.md)."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from . import cef, data, onsager, seal

RAW = seal.ROOT / "data" / "v2" / "raw" / "tsy"
FORCES = ["peer", "rest", "inertia"]


def pull(y0, y1):
    from podseven.data import connect, query
    RAW.mkdir(parents=True, exist_ok=True)
    db = connect()
    query(db, "select kytreasno id, itype, tcouprt cpn, tdatdt, tmatdt from crsp.tfz_iss where itype in (1, 2)", ["tdatdt", "tmatdt"]).to_parquet(RAW / "iss.parquet")
    for y in range(y0, y1 + 1):
        query(db, f"""select d.kytreasno id, d.caldt date, d.tdbid bid, d.tdask ask, d.tdaccint acc, d.tdretnua ret, d.tdyld yld, d.tdduratn dur from crsp.tfz_dly d
            join crsp.tfz_iss i using (kytreasno) where i.itype in (1, 2) and d.caldt between '{y}-01-01' and '{y}-12-31' and d.tdbid > 0 and i.tmatdt - d.caldt between 200 and 11100""",
              ["date"]).to_parquet(RAW / f"dly_{y}.parquet")
    db.close()


def hat(D, c):
    """H: row i holds the neighbours' weights whose average has bond i's duration and coupon. Rows sum to 1, zero diagonal."""
    h = 0.25 + 0.15 * D
    dD = (D[None, :] - D[:, None]) / h[:, None]
    K = np.exp(-dD ** 2 / 2)
    np.fill_diagonal(K, 0)
    X = np.stack([np.ones_like(dD), dD, (c[None, :] - c[:, None]) / 2], -1)
    A = np.einsum("ij,ija,ijb->iab", K, X, X)
    s = K.sum(1)
    A[:, 1, 1] += 1e-3 * s
    A[:, 2, 2] += 1e-2 * s
    B = np.linalg.solve(A, np.broadcast_to(np.eye(3)[:, :1], (len(D), 3, 1)).copy())[..., 0]
    return np.einsum("ia,ija->ij", B, X) * K


def states(y0, y1, start, lag=1):
    d = pd.concat([pd.read_parquet(RAW / f"dly_{y}.parquet") for y in range(y0, y1 + 1)]).drop_duplicates(["id", "date"])
    iss = pd.read_parquet(RAW / "iss.parquet").set_index("id")
    d = d[(d.ask > d.bid) & (d.yld > -90) & (d.dur > 0)]
    d["ret"] = d.ret.where(d.ret > -90)
    d["hs"] = (d.ask - d.bid) / 2 / ((d.ask + d.bid) / 2 + d.acc)
    d["D"], d["y"] = d.dur / 365.25, d.yld * 365.25
    W = {k: d.pivot(index="date", columns="id", values=k) for k in ("ret", "hs", "D", "y")}
    days, ids = W["y"].index, W["y"].columns
    cpn, born, dies = (iss.loc[ids, k].to_numpy() for k in ("cpn", "tdatdt", "tmatdt"))
    live = W["y"].notna().to_numpy() & ((days.to_numpy()[:, None] - born[None, :]) >= np.timedelta64(90, "D")) & ((dies[None, :] - days.to_numpy()[:, None]) >= np.timedelta64(365, "D"))
    Y, DD = W["y"].to_numpy(), W["D"].to_numpy()

    def one(i):
        j = np.flatnonzero(live[i])
        H = hat(DD[i, j], cpn[j])
        return j, H, Y[i, j] - H @ Y[i, j]

    with ThreadPoolExecutor(6) as ex:
        net = list(ex.map(one, range(len(days))))
    U = np.full(Y.shape, np.nan)
    for i, (j, _, u) in enumerate(net):
        U[i, j] = u
    U = pd.DataFrame(U, days, ids)
    rest, du = U.rolling(252, min_periods=60).mean(), U - U.shift(5)
    sd = du.rolling(252, min_periods=60).std()
    rf = data.kf("F-F_Research_Data_5_Factors_2x3_daily")["RF"].reindex(days).fillna(0)
    cum = (np.log1p(W["ret"].fillna(0)).sub(np.log1p(rf), axis=0)).cumsum().to_numpy()
    hs = W["hs"].ffill(limit=5).to_numpy()
    sig = pd.Series(np.arange(len(days)), days).groupby(days.to_period("W-FRI")).last().to_numpy()
    out = []
    for a, b in zip(sig[:-1], sig[1:]):
        if days[a] < pd.Timestamp(start) or b + lag >= len(days):
            continue
        j, H, u = net[a]
        e0, e1, n, D = a + lag, b + lag, ids[j], DD[a, j]
        r, s = rest.to_numpy()[a, j], sd.to_numpy()[a, j]
        ok = np.isfinite(r) & np.isfinite(s)
        v = np.nan_to_num(du.to_numpy()[a, j])
        c = np.nan_to_num(hs[e0, j], nan=np.nanmedian(hs[e0, j]))
        F = pd.DataFrame({"peer": u, "rest": u - r, "inertia": v}, n)
        F.loc[~ok] = 0.0
        s = np.where(ok, s, np.nanmedian(s))
        out.append(dict(F=F, P=H, u=u, ok=ok, D=D, y=pd.Series(np.expm1(cum[e1, j] - cum[e0, j]) / D, n), hs=c, sd=np.maximum(s, np.quantile(s, 0.2)),
                        signal=days[a], entry=days[e0], exit=days[e1]))
    return out


def fit(S, a, b, forces):
    return cef.fit({s["signal"]: s for s in S}, a, b, forces)


def raw_forecast(s, coef):
    return sum(c * s["F"][k] for k, c in coef.items()) * s["ok"]


def horizon(S, coef, b):
    f = [raw_forecast(s, coef) for s in S if s["exit"] <= pd.Timestamp(b)]
    return 1 / (1 - np.mean([np.corrcoef(*pd.concat([p, q], axis=1).dropna().T.to_numpy())[0, 1] for p, q in zip(f[:-1], f[1:])]))


def backtest(S, a, b, coef=None, T=1.0, mult=1.0, special=0.0020, scale=None):
    """coef None = SORT. z: package positions in duration units; bond positions follow from z' (I - H) / D."""
    z, held, rows = pd.Series(dtype=float), pd.Series(dtype=float), []
    k = 0
    for s in S:
        if s["entry"] < pd.Timestamp(a) - pd.Timedelta(days=100) or s["exit"] > pd.Timestamp(b):
            continue
        n, L, c = s["F"].index, np.eye(len(s["D"])) - s["P"], mult * s["hs"] / s["D"]
        prev = z.reindex(n).fillna(0).to_numpy()
        if coef is None:
            r = s["F"]["peer"].where(s["ok"]).rank(pct=True)
            z = ((r > .8) * 1.0 - (r <= .2) * 1.0) if k % 4 == 0 else pd.Series(prev, n)
            k += 1
        else:
            f = raw_forecast(s, coef).to_numpy()
            pack = c + np.abs(s["P"]) @ c
            w = onsager.step(f, np.eye(len(n)), s["sd"], prev, pack / T, 0.0)
            z = pd.Series(np.where(s["ok"], w, 0.0), n)
        pos = pd.Series(L.T @ z.to_numpy() / s["D"], n)
        al = pos.index.union(held.index)
        dw = (pos.reindex(al).fillna(0) - held.reindex(al).fillna(0)).abs()
        cost = (dw * pd.Series(mult * s["hs"], n).reindex(al).fillna(mult * np.median(s["hs"]))).sum()
        r = s["y"] * s["D"]
        g = (pos * r).sum()
        short, gross = -pos.clip(upper=0).sum(), pos.abs().sum()
        rows.append((s["exit"], s["entry"], g, g - cost - special / 52 * short, dw.sum(), cost, r.mean(), len(n), gross, pos.sum(), (z != 0).sum(), pos.abs().max() / max(gross, 1e-12), 1.0))
        held = pos
    o = pd.DataFrame(rows, columns=["exit", "entry", "gross", "net", "to", "cost", "univ", "n", "lev", "netexp", "held", "maxw", "part"]).set_index("exit")
    o = o[o.entry >= pd.Timestamp(a)]
    q = 10 / o.lev.mean() if scale is None else scale
    o[["gross", "net", "to", "cost", "lev", "netexp"]] *= q
    o.attrs["scale"] = q
    return o


# --- candidate 10: auctions as impulses on the string ---
TERMS = np.array([2, 3, 5, 7, 10, 30])
CUT = 15


def benchmark(y0, y1):
    """Daily frames for the first off-the-run bond of each term, and the auction calendar."""
    d = pd.concat([pd.read_parquet(RAW / f"dly_{y}.parquet") for y in range(y0, y1 + 1)]).drop_duplicates(["id", "date"])
    iss = pd.read_parquet(RAW / "iss.parquet").set_index("id")
    d = d[d.ask > d.bid]
    d["ret"], d["hs"], d["D"] = d.ret.where(d.ret > -90), (d.ask - d.bid) / 2 / ((d.ask + d.bid) / 2 + d.acc), d.dur / 365.25
    W = {k: d.pivot(index="date", columns="id", values=k) for k in ("ret", "hs", "D")}
    days, ids = W["ret"].index, W["ret"].columns
    first = W["D"].notna().to_numpy().argmax(0)
    term = ((iss.loc[ids].tmatdt - iss.loc[ids].tdatdt).dt.days / 365.25).round().to_numpy()
    new = (first > 0) & (np.abs((days[first] - pd.DatetimeIndex(iss.loc[ids].tdatdt)).days) < 40)
    A = [(first[j] - 1, term[j]) for j in np.flatnonzero(new) if term[j] in TERMS]
    have = {(days[i].year, days[i].month, k) for i, k in A}
    for i, k in [a for a in A if a[1] == 3]:
        for t, lag in ((10, 1), (30, 2)):
            if days[i].year >= 2009 and (days[i].year, days[i].month, t) not in have:
                A.append((i + lag, t))
    pick = np.full((len(days), len(TERMS)), -1)
    for c, k in enumerate(TERMS):
        js = np.array(sorted((j for j in np.flatnonzero(term == k) if new[j] or first[j] == 0), key=lambda j: iss.loc[ids[j]].tdatdt))
        dated = iss.loc[ids[js]].tdatdt.to_numpy()
        for i in range(len(days)):
            q = np.flatnonzero((first[js] < i) & (dated <= days[i].to_datetime64()))
            if len(q) >= 2 and (days[i] - pd.Timestamp(dated[q[-1]])).days < 730 and np.isfinite(W["D"].iat[i, js[q[-2]]]):
                pick[i, c] = js[q[-2]]
    return dict(days=days, W={k: v.to_numpy() for k, v in W.items()}, pick=pick, A=np.array(sorted(A), float))


def velocity(n, A, tau, l):
    """n days x terms: minus the expected yield velocity from close t to t+1, summed over auctions."""
    out = np.zeros((n, len(TERMS)))
    for a, k in A:
        a = int(a)
        t = np.arange(max(a - CUT, 0), min(a + CUT, n - 1) + 1)
        s = t + 0.5 - a
        out[t] += np.outer(np.sign(s) * np.exp(-np.abs(s) / tau), np.exp(-np.abs(np.log(TERMS / k)) / l))
    return out


def window(n, A, w=5):
    out = np.zeros((n, len(TERMS)))
    for a, k in A:
        a, c = int(a), int(np.flatnonzero(TERMS == k)[0])
        out[max(a - w, 0):a, c] -= 1
        out[a:a + w, c] += 1
    return out


def auction_book(B, V, a, b, mult=1.0, special=0.0020, scale=None):
    """V: days x terms target in duration units. Monthly returns net of spreads, rolls and short financing."""
    days, W, n = B["days"], B["W"], len(B["days"])
    rf = data.kf("F-F_Research_Data_5_Factors_2x3_daily")["RF"].reindex(days).fillna(0).to_numpy()
    on = B["pick"] >= 0
    j = np.where(on, B["pick"], 0)
    rows_ = np.arange(n)[:, None]
    D = np.where(on, W["D"][rows_, j], np.nan)
    q = np.full(D.shape, np.nan)  # excess return per unit duration from close t to t+1 on the bond chosen at t
    q[:-1] = (np.nan_to_num(W["ret"][rows_[1:], j[:-1]]) - rf[1:, None]) / D[:-1]
    m = pd.Series(np.nanmean(q, axis=1)).shift(1)
    sig = m.rolling(60, min_periods=40).std().to_numpy()
    X = np.where(on, V, 0.0) / sig[:, None] / np.nan_to_num(D, nan=np.inf)  # dollars
    X = np.nan_to_num(X)
    pos, rec = np.zeros(W["D"].shape[1]), []
    hs = pd.DataFrame(W["hs"]).ffill(limit=5).to_numpy()
    for t in range(n - 1):
        new = np.zeros_like(pos)
        np.add.at(new, j[t][on[t]], X[t][on[t]])
        dw = np.abs(new - pos)
        cost = mult * np.nansum(dw * np.nan_to_num(hs[t], nan=5e-4))
        g = np.nansum(X[t] * q[t] * D[t])
        rec.append((days[t + 1], g, g - cost - special / 252 * -new.clip(max=0).sum(), dw.sum(), cost, np.nanmean(q[t] * D[t]), np.abs(new).sum()))
        pos = new
    o = pd.DataFrame(rec, columns=["date", "gross", "net", "to", "cost", "univ", "lev"]).set_index("date")
    o = o[(o.index >= pd.Timestamp(a)) & (o.index <= pd.Timestamp(b))]
    k = 0.10 / (o.net.std() * 252 ** 0.5) if scale is None else scale
    o[["gross", "net", "to", "cost", "lev"]] *= k
    g = o.index + pd.offsets.MonthEnd(0)
    mth = o[["gross", "net", "to", "cost"]].groupby(g).sum().assign(univ=np.expm1(np.log1p(o.univ).groupby(g).sum()), lev=o.lev.groupby(g).mean(), n=6.0)
    mth["entry"] = mth.index - pd.offsets.MonthEnd(1)
    mth.index.name = "exit"
    mth.attrs["scale"] = k
    return mth, q


def amplitude(q, V, days, a, b):
    """Pooled slope of return per unit duration on the predicted velocity, clustered by day."""
    m = (days >= pd.Timestamp(a)) & (days <= pd.Timestamp(b))
    Q, X = q[m], np.where(np.isfinite(q[m]), V[m], 0)
    Q = np.nan_to_num(Q)
    be = (X * Q).sum() / (X ** 2).sum()
    u = (X * (Q - be * X)).sum(1)
    return be, be * (X ** 2).sum() / np.sqrt((u ** 2).sum())
