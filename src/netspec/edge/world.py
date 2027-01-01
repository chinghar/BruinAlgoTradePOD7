"""Peer-gap response function in developed markets outside the US (reports_world/PREREG.md)."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from . import seal

RAW = seal.ROOT / "data" / "v2" / "raw" / "world"
EUR = "GBR FRA DEU CHE ITA ESP SWE NLD BEL FIN NOR DNK AUT IRL PRT".split()
REGION = {**{c: "EUR" for c in EUR}, "JPN": "JPN", "CAN": "CAN", **{c: "APAC" for c in ("AUS", "HKG", "SGP", "NZL")}}
TAX = {"GBR": 50, "IRL": 100, "FRA": 30, "ITA": 10, "HKG": 20, "ESP": 20}
GAPS = "ret_12_1 resff3_12_1 ret_60_12 seas_2_5an be_me ebitda_mev ni_me gp_at ope_be at_gr1 oaccruals_at chcsho_12m rvol_252d niq_su".split()
WAVES = ["ret_1_0", "ret_12_1"]
STYLE = ["beta_60m", "me", "rvol_252d", "ret_12_1", "be_me"]


def _pull(a):
    c, y0, y1 = a
    from podseven.data import connect, query
    cols = ", ".join(sorted(set(GAPS + WAVES + STYLE)))
    db = connect()
    for k in c:
        query(db, f"""select id, excntry, eom, gics, ff49, size_grp, ret_exc_lead1m y, {cols} from contrib_global_factor.global_factor where excntry = '{k}' and eom between '{y0}-01-01' and '{y1}-12-31'
            and common = 1 and exch_main = 1 and primary_sec = 1 and obs_main = 1 and size_grp in ('mega', 'large', 'small')""", ["eom"]).to_parquet(RAW / f"{k}_{y0}_{y1}.parquet")
    db.close()


def pull(y0, y1):
    RAW.mkdir(parents=True, exist_ok=True)
    c = ["JPN", "GBR", "CAN", "AUS", "FRA", "DEU"] + [k for k in REGION if k not in ("JPN", "GBR", "CAN", "AUS", "FRA", "DEU")]
    with ProcessPoolExecutor(4) as ex:
        list(ex.map(_pull, [(c[i::4], y0, y1) for i in range(4)]))


def load(y0, y1):
    d = pd.concat([pd.read_parquet(f) for f in sorted(RAW.glob(f"*_{y0}_{y1}.parquet"))], ignore_index=True)
    num = sorted(set(GAPS + WAVES + STYLE)) + ["y"]
    d[num] = d[num].astype("float32")
    d["region"] = d.excntry.map(REGION)
    g = pd.to_numeric(d.gics, errors="coerce").fillna(0).astype(int).astype(str).str.slice(0, 4)
    d["ind"] = np.where(g.str.len() == 4, g, "f" + pd.to_numeric(d.ff49, errors="coerce").fillna(0).astype(int).astype(str))
    return d.drop_duplicates(["id", "eom"]).sort_values(["eom", "id"]).reset_index(drop=True)


def signals(d, peers=True):
    """Traded universe with the 16 signals. Only same-month information is used."""
    u = d[d.size_grp.isin(["mega", "large"])].copy()
    n = u.groupby(["eom", "excntry"]).id.transform("size")
    u = u[n >= 5].reset_index(drop=True)
    names = sorted(set(GAPS + WAVES))
    R = (u.groupby(["eom", "excntry"])[names].rank(pct=True) - 0.5).fillna(0.0)
    cell, reg = [u.eom, u.region, u.ind], [u.eom, u.region]
    big = (u.groupby(cell).id.transform("size") >= 4).to_numpy()[:, None]
    def mean(keys):  # average of the others in the group
        g = R.groupby(keys)
        k = g[names[0]].transform("size").to_numpy()[:, None]
        return (g.transform("sum").to_numpy() - R.to_numpy()) / np.maximum(k - 1, 1)
    M = pd.DataFrame(np.where(big, mean(cell), mean(reg)), columns=names)
    X = pd.DataFrame({k: (R[k] - M[k]) if peers else R[k] for k in GAPS})
    for k in WAVES:
        X["near_" + k] = M[k] if peers else (R[k] if k == "ret_1_0" else 0.0)
    return u, X


def fit(u, X, b):
    """Pooled OLS of next month's return minus the country mean, months weighted equally, month-clustered t."""
    y = u.y - u.groupby(["eom", "excntry"]).y.transform("mean")
    Z = X - X.groupby([u.eom, u.excntry]).transform("mean")
    m = (y.notna() & (u.eom < pd.Timestamp(b) - pd.Timedelta(days=5))).to_numpy()  # the last month's outcome lies after b
    Z, y, t = Z[m].to_numpy(float), y[m].clip(-.5, .5).to_numpy(float), u.eom[m]
    w = 1 / t.groupby(t).transform("size").to_numpy()
    keep = Z.std(0) > 0
    A = np.linalg.inv((Z[:, keep] * w[:, None]).T @ Z[:, keep])
    be = A @ (Z[:, keep] * w[:, None]).T @ y
    e = pd.DataFrame(Z[:, keep] * (w * (y - Z[:, keep] @ be))[:, None]).groupby(t.to_numpy()).sum().to_numpy()
    se = np.sqrt(np.diag(A @ (e.T @ e) @ A))
    out, ts = np.zeros(Z.shape[1]), np.zeros(Z.shape[1])
    out[keep], ts[keep] = be, be / se
    return pd.Series(out, X.columns), pd.Series(ts, X.columns)


def step(f, A, sd, prev, c, b, tol=1e-6, iters=4000):
    """argmin w'Sw/2 - f'w + sum c|w - prev| + b sum max(-w, 0) with S = sd (I + A A') sd. FISTA with restart in z = w sd."""
    g, p, k, h = f / sd, prev * sd, c / sd, b / sd
    L = 1 + np.linalg.eigvalsh(A.T @ A)[-1]
    z = u = p.copy()
    th = 1.0
    for _ in range(iters):
        v = u - (u + A @ (A.T @ u) - g) / L
        cand = np.stack([v - k / L, v + k / L, v - (k - h) / L, v + (k + h) / L, p, np.zeros_like(p)])
        new = cand[(L / 2 * (cand - v) ** 2 + k * np.abs(cand - p) + h * np.maximum(-cand, 0)).argmin(0), np.arange(len(v))]
        if (u - new) @ (new - z) > 0:
            th = 1.0
        t2 = (1 + np.sqrt(1 + 4 * th * th)) / 2
        u = new + (th - 1) / t2 * (new - z)
        done = np.abs(new - z).max() < tol * max(np.abs(new).max(), 1e-12)
        z, th = new, t2
        if done:
            break
    return z / sd


def exposures(u):
    C, I = pd.get_dummies(u.excntry, dtype=float), pd.get_dummies(u.ind.str.slice(0, 4), prefix="i", dtype=float)
    S = (u.groupby("eom")[STYLE].rank(pct=True) - 0.5).fillna(0.0).add_prefix("s_") * 2
    return pd.concat([C, I, S], axis=1)


def factor_returns(u, B):
    """Monthly cross-sectional regressions of next month's return on the exposures (minimum-norm)."""
    out = {}
    for t, ix in u.groupby("eom").indices.items():
        y = u.y.to_numpy(float)[ix]
        m = np.isfinite(y)
        out[t] = np.linalg.lstsq(B[ix][m], np.clip(y[m], -.5, .5), rcond=1e-8)[0] if m.sum() > 100 else np.full(B.shape[1], np.nan)
    return pd.DataFrame(out).T.sort_index()


def horizon(u, f):
    p = pd.DataFrame({"t": u.eom, "id": u.id, "f": f}).pivot(index="t", columns="id", values="f")
    return 1 / (1 - np.mean([p.iloc[i].corr(p.iloc[i + 1]) for i in range(len(p) - 1)]))


def prepare(u):
    B = exposures(u).to_numpy()
    return B, factor_returns(u, B)


def backtest(u, f, B, FR, T, a, b, bps=15.0, borrow=0.005, scale=None):
    """Months whose return falls in [a, b]. The factor covariance at t uses outcomes known by t only."""
    tax = u.excntry.map(TAX).fillna(0).to_numpy(float) / 2
    cost, y, ids = (bps + tax) / 1e4, u.y.to_numpy(float), u.id.to_numpy()
    tot = (u.rvol_252d.fillna(u.groupby("eom").rvol_252d.transform("median")).to_numpy(float) ** 2 * 21).clip(0.02 ** 2, None)
    prev, rows, pc = pd.Series(dtype=float), [], pd.Series(dtype=float)
    for t, ix in u.groupby("eom").indices.items():
        end = t + pd.offsets.MonthEnd(1)
        if end < pd.Timestamp(a) - pd.DateOffset(months=12) or end > pd.Timestamp(b):
            continue
        H = FR[FR.index < t].iloc[-60:].dropna()
        F = np.cov(H.to_numpy().T) + 1e-10 * np.eye(B.shape[1])
        lam, V = np.linalg.eigh(F)
        G = B[ix] @ (V * np.sqrt(np.clip(lam, 0, None)))
        sd = np.sqrt(np.maximum(tot[ix] - (G ** 2).sum(1), 0.3 * tot[ix]))
        n, c = ids[ix], cost[ix]
        w = step(f[ix], G / sd[:, None], sd, prev.reindex(n).fillna(0).to_numpy(), c / T, borrow / 12)
        w = pd.Series(w, n)
        al = w.index.union(prev.index)
        dw = (w.reindex(al).fillna(0) - prev.reindex(al).fillna(0)).abs()
        paid = (dw * pd.Series(c, n).reindex(al).fillna(pc).fillna(bps / 1e4)).sum()
        r = pd.Series(np.nan_to_num(y[ix]), n)
        rows.append((end, (w * r).sum(), paid, borrow / 12 * -w.clip(upper=0).sum(), dw.sum(), w.abs().sum(), w.sum(), (w != 0).sum(), w.abs().max() / w.abs().sum(), len(n)))
        prev, pc = w * (1 + r), pd.Series(c, n)
    o = pd.DataFrame(rows, columns="exit gross cost borrow to lev netexp held maxw n".split()).set_index("exit")
    o["net"] = o.gross - o.cost - o.borrow
    o = o[o.index >= pd.Timestamp(a)]
    k = 0.10 / (o.net.std() * 12 ** 0.5) if scale is None else scale
    o[["gross", "net", "cost", "borrow", "to", "lev", "netexp"]] *= k
    o.attrs["scale"] = k
    return o


def regional_factors(d):
    """Market, SMB, HML, RMW, CMA, MOM, STR from the same countries: 2x3 value-weighted sorts, breakpoints from the traded half, before costs."""
    out = {}
    for t, g in d[d.y.notna() & (d.me > 0)].groupby("eom"):
        big = g.size_grp.isin(["mega", "large"]).to_numpy()
        y, m = g.y.to_numpy(float), g.me.to_numpy(float)
        vw = lambda k: (y[k] * m[k]).sum() / m[k].sum() if k.any() else np.nan
        r = {"Mkt": vw(np.ones(len(g), bool)), "SMB": vw(~big) - vw(big)}
        for nme, c, s in (("HML", "be_me", 1), ("RMW", "ope_be", 1), ("CMA", "at_gr1", -1), ("MOM", "ret_12_1", 1), ("STR", "ret_1_0", -1)):
            x = g[c].to_numpy(float)
            if np.isfinite(x[big]).sum() < 50:
                r[nme] = np.nan
                continue
            lo, hi = np.nanquantile(x[big], [.3, .7])
            r[nme] = s * np.mean([vw(z & (x >= hi)) - vw(z & (x <= lo)) for z in (big, ~big)])
        out[t + pd.offsets.MonthEnd(1)] = r
    return pd.DataFrame(out).T.sort_index()
