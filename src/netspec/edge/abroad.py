"""Foreign-taught stock selection across countries: data layer (reports_abroad/PREREG.md)."""
import io
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from . import seal

RAW = seal.ROOT / "data" / "v2" / "raw" / "abroad"
DEV = "USA JPN GBR CAN AUS FRA DEU HKG CHE SGP ITA ESP SWE NLD BEL FIN NOR DNK AUT IRL PRT NZL ISR".split()
EM = "KOR TWN IND ZAF BRA MYS IDN CHL MEX TUR THA POL PHL GRC".split()
CHARS = """cowc_gr1a oaccruals_at taccruals_at debt_gr3 fnl_gr1a ncol_gr1a nfna_gr1a noa_at aliq_at at_gr1 be_gr1a capx_gr1 capx_gr3 coa_gr1a col_gr1a emp_gr1 inv_gr1a lnoa_gr1a mispricing_mgmt ncoa_gr1a nncoa_gr1a
noa_gr1a ppeinv_gr1a ret_60_12 sale_gr1 sale_gr3 seas_2_5na age at_be bidaskhl_21d cash_at netdebt_me ni_ivol rd_sale rd5_at tangibility z_score beta_60m betabab_1260d betadown_252d earnings_variability ivol_capm_252d
ivol_ff3_21d rmax5_21d rvol_21d rvol_252d turnover_126d zero_trades_252d prc_highprc_252d resff3_12_1 resff3_6_1 ret_12_1 ret_3_1 ret_6_1 seas_1_1na niq_at_chg1 niq_be_chg1 niq_su ocf_at_chg1 ret_12_7 sale_emp_gr1 saleq_su
seas_1_1an tax_gr1a dolvol_var_126d ebit_bev ebit_sale f_score ni_be o_score ocf_at ope_be turnover_var_126d at_turnover cop_at dgp_dsale gp_at mispricing_perf op_at qmj qmj_growth qmj_safety sale_bev coskew_21d corr_1260d
dbnetis_at kz_index seas_2_5an seas_6_10an iskew_ff3_21d ret_1_0 rmax5_rvol_21d rskew_21d ami_126d market_equity rd_me at_me be_me bev_mev chcsho_12m debt_me div12m_me ebitda_mev eq_dur eqnetis_at eqnpo_12m eqnpo_me fcf_me
ival_me ni_me ocf_me sale_me""".split()
KEEP = "me dolvol_126d rvol_252d beta_60m ret_12_1 ret_1_0 be_me ope_be at_gr1".split()


def _pull(a):
    country, y0, y1 = a
    from podseven.data import connect
    f = RAW / f"{country}_{y0}_{y1}.parquet"
    if f.exists():
        return country, 0
    if country == "USA":
        seal.check(f"{y0}-01-01", f"{y1}-12-31")
    cols = list(dict.fromkeys(CHARS + KEEP))
    db = connect(); b = io.StringIO()
    with db.connection.connection.cursor() as c:
        c.copy_expert(f"""copy (select id, eom, gics, ff49, size_grp, ret_exc_lead1m y, {', '.join(f'({k})::real {k}' for k in cols)} from contrib_global_factor.global_factor
            where excntry = '{country}' and eom between '{y0}-01-01' and '{y1}-12-31' and common = 1 and exch_main = 1 and primary_sec = 1 and obs_main = 1 and size_grp in ('mega', 'large', 'small')) to stdout with csv header""", b)
    db.close(); b.seek(0)
    d = pd.read_csv(b, dtype={k: "float32" for k in cols + ["y"]} | {"gics": "str"}, parse_dates=["eom"]).drop_duplicates(["id", "eom"])
    out = d[["id", "eom", "size_grp", "y"] + KEEP].rename(columns={k: "raw_" + k for k in KEEP})
    g = pd.to_numeric(d.gics, errors="coerce").fillna(0).astype(int).astype(str).str.slice(0, 4)
    out["ind"] = np.where(g.str.len() == 4, g, "f" + pd.to_numeric(d.ff49, errors="coerce").fillna(0).astype(int).astype(str))
    n = d.groupby("eom").id.transform("size").to_numpy()
    R = d.groupby("eom")[CHARS].rank(pct=True).sub(0.5).mul(200).fillna(0).round().astype("int8")  # rank within country and month, -100..100, missing 0
    out = pd.concat([out, R], axis=1)[n >= 10]
    out.insert(1, "excntry", country)
    out.sort_values(["eom", "id"]).to_parquet(f)
    return country, len(out)


def pull(y0, y1, countries=DEV + EM, workers=4):
    RAW.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers) as ex:
        for r in ex.map(_pull, [(c, y0, y1) for c in countries]):
            print(*r, flush=True)


# ---------------------------------------------------------------- model
TAX = {"GBR": 50, "IRL": 100, "FRA": 30, "ITA": 10, "HKG": 20, "ESP": 20, "CHE": 15, "KOR": 30, "TWN": 30, "IND": 20, "ZAF": 25, "IDN": 10, "MYS": 20, "GRC": 20, "PHL": 50, "BEL": 24}  # round trip, bps
BPS = {("dev", "mega"): 10, ("dev", "large"): 15, ("dev", "small"): 30, ("em", "mega"): 25, ("em", "large"): 35, ("em", "small"): 60}
STYLES = ["raw_beta_60m", "raw_me", "raw_rvol_252d", "raw_ret_12_1", "raw_be_me"]


def load(spans, countries=DEV + EM):
    """spans: list of (y0, y1) file suffixes, joined in time. Returns the row table U and the rank matrix X (int8)."""
    cols = ["id", "excntry", "eom", "size_grp", "y", "ind"] + ["raw_" + k for k in KEEP]
    T, Z = [], []
    for c in countries:
        for y0, y1 in spans:
            f = RAW / f"{c}_{y0}_{y1}.parquet"
            if f.exists():
                T.append(pd.read_parquet(f, columns=cols)); Z.append(pd.read_parquet(f, columns=CHARS).to_numpy(np.int8))
    U, X = pd.concat(T, ignore_index=True), np.vstack(Z)
    o = np.lexsort((U.id.to_numpy(), U.eom.to_numpy()))
    U, X = U.iloc[o].reset_index(drop=True), X[o]
    U["s"] = (U.raw_rvol_252d.fillna(U.groupby(["eom", "excntry"]).raw_rvol_252d.transform("median")).fillna(.025) * 21 ** .5).clip(.03, .40).astype("float32")
    U["m"] = (U.eom.dt.year * 12 + U.eom.dt.month - 1).astype(int)
    return U, X


def outcomes(U, H):
    """Average return over the next H months after month m, relative to the country mean, per unit of volatility. NaN unless month m+1 exists; later missing months count as zero."""
    R = U.pivot(index="m", columns="id", values="y")
    R = R.reindex(range(R.index[0], R.index[-1] + 1))
    A = R.fillna(0.0).to_numpy("float32"); S = np.zeros_like(A)
    for h in range(H):
        S[: len(A) - h] += A[h:]
    S[len(A) - H + 1:] = np.nan
    i, j = U.m.to_numpy() - R.index[0], R.columns.get_indexer(U.id)
    v = S[i, j] / H
    v = np.where(U.y.notna(), v, np.nan)
    v = pd.Series(v) - pd.Series(v).groupby([U.m, U.excntry]).transform("mean")
    return (v / U.s * H ** .5).clip(-3, 3).to_numpy("float32")


def moments(U, X, Y):
    """X'X and X'Y by country and month block (quarter), rows weighted by 1/sqrt(country size that month)."""
    C = sorted(U.excntry.unique()); q = (U.m // 3).to_numpy(); q0 = q.min(); Q = q.max() - q0 + 1
    p = X.shape[1]
    G, g, ends = np.zeros((len(C), Q, p, p), "float32"), np.zeros((len(C), Q, p, Y.shape[1]), "float32"), q0
    w = (U.groupby(["m", "excntry"]).id.transform("size") ** -0.5).to_numpy("float32")
    ok = np.isfinite(Y).all(1)
    code = pd.Categorical(U.excntry, C).codes.astype(int)
    key = code * Q + (q - q0)
    o = np.argsort(key, kind="stable"); cut = np.flatnonzero(np.diff(key[o])) + 1
    for ix in np.split(o, cut):
        ix = ix[ok[ix]]
        if len(ix) == 0:
            continue
        k = key[ix[0]]; Z = X[ix].astype("float32") / 100; W = Z * w[ix, None]
        G[k // Q, k % Q], g[k // Q, k % Q] = W.T @ Z, W.T @ Y[ix]
    return C, q0, G, g


def betas(C, q0, G, g, year, H, lam, half=10.0, home_out=True):
    """Ridge coefficients for each country, taught by all other countries (home_out) on outcomes known before January of `year`."""
    last = (year * 12 - H) // 3  # quarters whose months m satisfy m + H < January of `year`
    n = max(last - q0, 0)
    d = 0.5 ** ((n - 1 - np.arange(n)) / 4 / half)
    A, b = np.einsum("cqij,q->cij", G[:, :n], d), np.einsum("cqik,q->cik", g[:, :n], d)
    At, bt, p, out = A.sum(0), b.sum(0), A.shape[1], {}
    for i, c in enumerate(C):
        M, v = (A[i], b[i]) if home_out == "only" else (At - A[i], bt - b[i]) if home_out else (At, bt)
        if np.trace(M) <= 0:
            out[c] = np.zeros_like(v); continue
        out[c] = np.linalg.solve(M.astype(float) + lam * np.trace(M) / p * np.eye(p), v.astype(float))
    return out


def forecasts(U, X, M, H, lam, y0, y1, half=10.0, home_out=True):
    """Monthly return forecast per stock and horizon column, in return units, demeaned by country and month."""
    C, q0, G, g = M
    f = np.full((len(U), g.shape[3]), np.nan, "float32"); yr, co = (U.m // 12).to_numpy(), U.excntry.to_numpy()
    for y in range(y0, y1 + 1):
        B = betas(C, q0, G, g, y, max(H), lam, half, home_out)
        for c in C:
            ix = np.flatnonzero((yr == y) & (co == c))
            if len(ix):
                f[ix] = X[ix].astype("float32") / 100 @ B[c].astype("float32")
    f = pd.DataFrame(f * U.s.to_numpy()[:, None] / np.sqrt(np.array(H, "float32")))
    return (f - f.groupby([U.m, U.excntry]).transform("mean")).to_numpy("float32")


def witness(f, g):
    """Two models that share no data must agree on the sign; the smaller forecast is used."""
    return np.where(np.isnan(f) | np.isnan(g), np.nan, np.where(np.sign(f) == np.sign(g), np.sign(f) * np.minimum(np.abs(f), np.abs(g)), 0.0)).astype("float32")


def calibrate(U, f, prior=.5, years=3, floor=.2):
    """Each year's forecasts times the mean yearly slope of outcome on forecast in earlier forecast years (outcomes of December are left out: not known in time)."""
    y = (U.y - U.y.groupby([U.m, U.excntry]).transform("mean")).clip(-.5, .5).to_numpy(float); w = 1 / U.s.to_numpy(float) ** 2; yr = (U.m // 12).to_numpy()
    ok, k, S, out = np.isfinite(y) & np.isfinite(f) & (U.raw_dolvol_126d >= 2e6).to_numpy() & (U.m % 12 != 11).to_numpy(), {}, [prior] * years, f.copy()
    for t in sorted(set(yr[np.isfinite(f)])):
        k[t] = max(np.mean(S), floor); out[yr == t] *= k[t]; i = ok & (yr == t); d = (w[i] * f[i] ** 2).sum()
        if d > 0:
            S.append((w[i] * f[i] * y[i]).sum() / d)
    return out, k


# ---------------------------------------------------------------- book
def costs(U):
    """One-way cost and yearly borrow fee per stock, as fractions."""
    em = U.excntry.isin(EM).to_numpy()
    b = np.array([BPS[("em" if e else "dev", s)] for e, s in zip(em, U.size_grp)], float)
    return b / 1e4, (U.excntry.map(TAX).fillna(0).to_numpy(float) / 2) / 1e4, np.where(em, .02, .005)


def step(f, A, sd, prev, c, b, cap, tol=2e-5, iters=1500):
    """argmin w'Sw/2 - f'w + sum c|w - prev| + sum b max(-w, 0), |w| <= cap, S = sd (I + AA') sd. FISTA with restart in z = w sd."""
    g, p, k, h, m = f / sd, prev * sd, c / sd, b / sd, cap * sd
    L = 1 + np.linalg.eigvalsh(A.T @ A)[-1]
    z = u = np.clip(p, -m, m); th = 1.0; n = np.arange(len(f))
    for _ in range(iters):
        v = u - (u + A @ (A.T @ u) - g) / L
        q = np.clip(np.stack([v - k / L, v + k / L, v - (k - h) / L, v + (k + h) / L, p, np.zeros_like(p)]), -m, m)
        new = q[(L / 2 * (q - v) ** 2 + k * np.abs(q - p) + h * np.maximum(-q, 0)).argmin(0), n]
        if (u - new) @ (new - z) > 0:
            th = 1.0
        t2 = (1 + np.sqrt(1 + 4 * th * th)) / 2
        u = new + (th - 1) / t2 * (new - z)
        done = np.abs(new - z).max() < tol * max(np.abs(new).max(), 1e-12)
        z, th = new, t2
        if done:
            break
    return z / sd


def exposures(U):
    I = pd.get_dummies(U.ind.str.slice(0, 4), dtype="float32"); I = I.loc[:, I.sum() > 2000]
    S = ((U.groupby(["m", "excntry"])[STYLES].rank(pct=True) - .5) * 2).fillna(0.0).astype("float32")
    return np.hstack([pd.get_dummies(U.excntry, dtype="float32").to_numpy(), I.to_numpy(), S.to_numpy()])


def factor_returns(U, B):
    out, y = {}, U.y.to_numpy(float)
    for m, ix in U.groupby("m").indices.items():
        k = ix[np.isfinite(y[ix])]
        if len(k) > 150:
            Z = B[k].astype(float); G = Z.T @ Z
            out[m] = np.linalg.solve(G + 1e-3 * np.trace(G) / len(G) * np.eye(len(G)), Z.T @ np.clip(y[k], -.5, .5))
    return pd.DataFrame(out).T.sort_index()


def horizon(U, f):
    d = pd.DataFrame({"m": U.m, "id": U.id, "f": f}).dropna(); e = d.assign(m=d.m + 1)
    j = d.merge(e, on=["m", "id"]); r = j.groupby("m").apply(lambda x: x.f_x.corr(x.f_y), include_groups=False)
    return float(1 / (1 - r.mean()))


def backtest(U, f, B, FR, T, a, b, mult=1.0, bmult=1.0, risk=1.0, cap=np.inf, aum=0.0, trade=None):
    """Months whose return falls in month index [a, b]. risk: aversion. aum in $M: positions limited to 5% of ADV x 20 days. Factor covariance from the 60 months known by then, shrunk 30% to its diagonal."""
    bp, tax, fee = costs(U); c, fee, y, ids = bp * mult + tax, fee * bmult, U.y.to_numpy(float), U.id.to_numpy()
    s, adv = U.s.to_numpy(float), U.raw_dolvol_126d.fillna(0).to_numpy(float)
    ok = np.isfinite(f) & (adv >= 2e6) if trade is None else trade
    prev, pc, rows, W = pd.Series(dtype=float), pd.Series(dtype=float), [], {}
    for m, ix in U.groupby("m").indices.items():
        if not a - 1 <= m <= b - 1:
            continue
        ix = ix[ok[ix]]; H = FR[FR.index < m].iloc[-60:].to_numpy()
        F = np.cov(H.T); F = .7 * F + .3 * np.diag(np.diag(F)); lam, V = np.linalg.eigh(F)
        G = B[ix].astype(float) @ (V * np.sqrt(np.clip(lam, 0, None)))
        sd = np.sqrt(np.maximum(s[ix] ** 2 - (G ** 2).sum(1), .3 * s[ix] ** 2))
        n = ids[ix]; q = prev.reindex(n).fillna(0).to_numpy()
        lim = np.minimum(cap, adv[ix] / (aum * 1e6)) if aum else np.full(len(ix), cap)  # 5% of daily volume for 20 days = one day's volume
        r2 = risk ** .5
        w = pd.Series(step(f[ix] / r2, G / sd[:, None], sd, q * r2, c[ix] / T / r2, fee[ix] / 12 / r2, np.minimum(lim * r2, 1e9)) / r2, n)
        gone = prev[~prev.index.isin(n)].abs()
        dw = np.abs(w.to_numpy() - q)
        cost = (dw * c[ix]).sum() + (gone * pc.reindex(gone.index).fillna(.005)).sum()
        r = np.nan_to_num(y[ix])
        rows.append((m + 1, w @ r, cost, (fee[ix] / 12 * np.maximum(-w, 0)).sum(), dw.sum() + gone.sum(), w.abs().sum(), w.sum(), (w != 0).sum(), w.abs().max(), len(n)))
        prev, pc = (w * (1 + r)).loc[lambda z: z != 0], pd.Series(c[ix], n)
        W[m + 1] = w
    o = pd.DataFrame(rows, columns="m gross cost borrow to lev netexp held maxw n".split()).set_index("m")
    o["net"] = o.gross - o.cost - o.borrow
    o.index = pd.to_datetime([f"{i // 12}-{i % 12 + 1:02d}-01" for i in o.index]) + pd.offsets.MonthEnd(0)
    o.attrs["W"] = W
    return o
