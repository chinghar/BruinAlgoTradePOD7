"""Design runs on returns through 2012. Every configuration is logged. Rules: reports_abroad/PREREG.md."""
import hashlib, json, sys, time
import numpy as np, pandas as pd
from netspec.edge import abroad as a, bt, seal, world

ROOT, OUT = seal.ROOT, seal.ROOT / "reports_abroad"
OFF = ["ret_1_0", "rmax5_rvol_21d", "iskew_ff3_21d", "rskew_21d"]
USE = [i for i, k in enumerate(a.CHARS) if k not in OFF]


def global_factors(U):
    d = U[["eom", "size_grp", "y"] + ["raw_" + k for k in ("me", "be_me", "ope_be", "at_gr1", "ret_12_1", "ret_1_0")]].rename(columns=lambda c: c.replace("raw_", ""))
    return world.regional_factors(d)


def stats(o, F=None):
    x = o.net; e = x.cumsum()
    r = dict(n=len(x), gross=bt.sharpe(o.gross, 12), sr=bt.sharpe(x, 12), ann=x.mean() * 12, vol=x.std() * 12 ** .5, maxdd=(e - e.cummax().clip(lower=0)).min(), worst=x.min(), cost=o.cost.mean() * 12, borrow=o.borrow.mean() * 12,
             to=o.to.mean(), lev=o.lev.mean(), netexp=o.netexp.mean(), held=o.held.mean(), maxw=o.maxw.max(), names=o.n.mean())
    if F is not None:
        al, t, _ = bt.alpha(x, F.reindex(x.index), 6); r.update(alpha=al * 12, t=t)
    return r


def log(e):
    e["sha256"] = {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in ("reports_abroad/PREREG.md", "src/netspec/edge/abroad.py", "scripts/abroad/design.py")}
    with open(OUT / "trials.jsonl", "a") as fh:
        fh.write(json.dumps(e, default=float) + "\n")


def scale10(s):
    """The same book sized to 10% volatility, for reading costs and drawdowns on a common scale."""
    k = .10 / s["vol"]
    return {q: round(float(s[q] * (k if q in ("ann", "cost", "borrow", "to", "lev", "maxdd", "worst", "netexp", "maxw", "alpha") else 1)), 3) for q in s}


def prepare(y0=2002, y1=2012, H=(1, 3, 6), lams=(.01, .1), spans=((1992, 2012), (1997, 2012)), tag="design"):
    """Forecasts for every horizon and ridge strength, foreign-taught and home-taught, cached beside the raw data."""
    U, X = a.load(list(spans)); X = X[:, USE]
    assert U.eom.max() <= pd.Timestamp(f"{y1}-12-31") and not ((U.excntry == "USA") & (U.eom < "1997-01-01")).any()
    M = a.moments(U, X, np.column_stack([a.outcomes(U, h) for h in H]))
    for lam in lams:
        for home in (True, False, "only"):
            np.save(a.RAW / f"f_{tag}_{lam}_{ {True: 'out', False: 'in', 'only': 'home'}[home] }.npy".replace(" ", ""), a.forecasts(U, X, M, list(H), lam, y0, y1, home_out=home))
    U.to_parquet(a.RAW / f"U_{tag}.parquet"); np.save(a.RAW / f"B_{tag}.npy", a.exposures(U))
    a.factor_returns(U, np.load(a.RAW / f"B_{tag}.npy")).to_parquet(a.RAW / f"FR_{tag}.parquet")
    global_factors(U).to_parquet(a.RAW / f"GF_{tag}.parquet")
    print("rows", len(U), "countries", U.excntry.nunique(), "months", U.m.nunique(), "names per month", U.groupby("m").size().iloc[[0, -1]].tolist())


def ready(tag="design"):
    FR, GF = pd.read_parquet(a.RAW / f"FR_{tag}.parquet"), pd.read_parquet(a.RAW / f"GF_{tag}.parquet")
    FR.columns = range(FR.shape[1])
    return pd.read_parquet(a.RAW / f"U_{tag}.parquet"), np.load(a.RAW / f"B_{tag}.npy", mmap_mode="r"), FR, GF


def one(c):
    """c: H index list, lam, out/in, where, risk, cap, mult. Design years 2002-2012 only."""
    U, B, FR, GF = ready(); H = [1, 3, 6]; j = H.index(c["H"])
    g = lambda t: np.load(a.RAW / f"f_design_{c['lam']}_{t}.npy")[:, j]
    f = a.witness(g("out"), g("home")) if c["teach"] == "witness" else g(c["teach"])
    f, K = a.calibrate(U, f) if c.get("cal") else (f, {})
    w = {"all": np.ones(len(U), bool), "xUS": (U.excntry != "USA").to_numpy(), "dev": U.excntry.isin(a.DEV).to_numpy(), "US": (U.excntry == "USA").to_numpy()}[c.get("where", "all")]
    f = np.where(w, f, np.nan); k = (U.m >= 2002 * 12).to_numpy(); T = a.horizon(U[k], f[k])
    o = a.backtest(U, f, B, FR, T, 2002 * 12 + 1, 2012 * 12 + 11, c.get("mult", 1.), c.get("mult", 1.), risk=c.get("risk", 1.), cap=c.get("cap", np.inf))
    return c, stats(o, GF) | {"T": T, "k": round(float(np.mean(list(K.values()))), 2) if K else 1.0}, o.net


def show(cs, workers=3):
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    out = []
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex:
        for c, s, x in ex.map(one, cs):
            z = scale10(s); log({"mode": "design", "config": c, "results": s}); out.append(x)
            print(c, {q: z[q] for q in ("gross", "sr", "t", "ann", "cost", "borrow", "to", "lev", "maxdd", "held", "maxw", "T", "k")}, (x.groupby(x.index.year).sum() * .1 / s["vol"] * 100).round(0).astype(int).tolist(), flush=True)
    return out


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        t = time.time(); prepare(); print("seconds", round(time.time() - t))
    else:
        show(json.loads(sys.argv[2]))
