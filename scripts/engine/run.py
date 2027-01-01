"""The day-night engine. Rules: reports_engine/PREREG.md. Usage: run.py design | test | last"""
import hashlib, json, os, sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np, pandas as pd
from scipy.stats import norm
from netspec.edge import bt, data, engine as g, ratchet as rt, seal

ROOT, OUT, RISK = seal.ROOT, seal.ROOT / "reports_engine", 230.0
CASES = {"FULL": (1.5, .005), "FULL stress": (3.0, .01)}


def factors(o):
    k = data.kf("F-F_Research_Data_5_Factors_2x3_daily").join(data.kf("F-F_Momentum_Factor_daily")).join(data.kf("F-F_ST_Reversal_Factor_daily")).rename(columns=str.strip)
    return k.drop(columns="RF").reindex(o.index).fillna(0.0).assign(NIGHT=o.mktnight.fillna(0.0))


def stats(o, cut):
    x = o.net; k = .10 / (x.std() * 252 ** .5); e = (x * k).cumsum(); a, t, _ = bt.alpha(x * k, factors(o), 10); m = (x * k).groupby(x.index + pd.offsets.MonthEnd(0)).sum()
    return dict(n=len(x), vol=x.std() * 252 ** .5, gross=bt.sharpe(o.gross, 252), night=bt.sharpe(o.night, 252), day=bt.sharpe(o.day, 252), sr=bt.sharpe(x, 252), sr_month=bt.sharpe(m, 12), sr_lo=rt.lo_sharpe(m), t=t, alpha=a * 252, cost=o.cost.mean() * k * 252, borrow=o.borrow.mean() * k * 252, to=o.to.mean() * k,
                lev=(o.lev * k).mean(), levday=(o.levday * k).mean(), maxdd=(e - e.cummax().clip(lower=0)).min(), worst=(x * k).min(), early=(x * k)[:cut].mean() * 252, late=(x * k)[cut:].mean() * 252, held=o.held.mean(), names=o.n.mean(), maxw=(o.maxw * k).max(), net_n=(o.netnight * k).mean())


def log(e):
    e["sha256"] = {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in ("reports_engine/PREREG.md", "src/netspec/edge/engine.py", "scripts/engine/run.py")}
    with open(OUT / "trials.jsonl", "a") as fh:
        fh.write(json.dumps(e, default=float) + "\n")


def dsr(x, n):
    z, T = x.mean() / x.std(), len(x); top = ((1 - np.euler_gamma) * norm.ppf(1 - 1 / n) + np.euler_gamma * norm.ppf(1 - 1 / n / np.e)) / np.sqrt(T - 1)
    return norm.cdf((z - top) * np.sqrt(T - 1) / np.sqrt(1 - x.skew() * z + (x.kurt() + 2) / 4 * z ** 2))


def book(a):
    """One case over a stretch of years, from cash; the first five days warm the book up and are cut."""
    (y0, y1), (bps, bor) = a; P = g.load(max(y0 - 2, 2004), y1); _, S = g.states(P); F = {k: pd.read_parquet(OUT / f"f_{k}.parquet").pipe(lambda d: d.set_axis(d.columns.astype(int), axis=1)).reindex(index=P["days"], columns=P["ids"]).to_numpy() for k in ("night", "day")}
    E = g.exposures(P); R = g.factor_returns(P, E); return g.backtest(P, F, S, E, R, P["days"][np.searchsorted(P["days"].year, y0) - 5], f"{y1}-12-31", bps, bor, RISK).loc[f"{y0}-01-01":]


def run(mode):
    a, b, cut = {"design": ("2006-01-01", "2012-12-31", "2009-06-30"), "test": ("2013-01-01", "2024-12-31", "2018-12-31"), "last": ("2025-01-01", "2025-12-31", "2025-06-30")}[mode]; y0, y1 = int(a[:4]), int(b[:4])
    P = g.load(2004, y1); y = P["days"].year; print("stocks per day", P["ok"].sum(axis=1).groupby(y).mean().round(0).to_dict(), "| universe days without an official open", round(float(1 - (P["open"] & P["ok"]).sum().sum() / P["ok"].sum().sum()), 4))
    assert P["days"][-1] <= pd.Timestamp(b) and P["ok"][y >= y0].sum(axis=1).median() > 300, "data problem: stop before the run is used"
    if mode != "design":
        os.close(os.open(OUT / f"{mode}.lock", os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    X, S = g.states(P, g.peers(P)); F, B = g.forecasts(P, X, S, y0, y1); [print(k, j, np.round(v * 1e3, 1).tolist()) for (k, j), v in B.items() if j in (y0 * 4, (y0 + y1) // 2 * 4, y1 * 4 + 3)]; print("columns: own night 5, 21, 126, 252; own day 5, 21, 126, 252; peers night 21, day 21 (x1000)")
    [pd.DataFrame(F[k], P["days"], P["ids"].astype(str)).to_parquet(OUT / f"f_{k}.parquet") for k in F]; del P, X, S, F
    spans = [(j, min(j + 1, y1)) for j in range(y0, y1 + 1, 2)]; jobs = [(q, c) for c in CASES.values() for q in spans]
    with ProcessPoolExecutor(4, mp_context=get_context("spawn")) as ex:
        O = list(ex.map(book, jobs))
    O = {n: pd.concat(O[i * len(spans):(i + 1) * len(spans)]) for i, n in enumerate(CASES)}; R = {n: stats(o, cut) for n, o in O.items()}; print(pd.DataFrame(R).T.astype(float).round(3).to_string())
    o = O["FULL"]; x = o.net * 10 / (o.net.std() * 252 ** .5); print("net % by year at 10% vol", x.groupby(x.index.year).sum().round(1).to_dict()); h = o.groupby(o.index.year); print("edge per dollar traded, bps", (h.gross.sum() / h.to.sum() * 1e4).round(2).to_dict()); r, z = R["FULL"], R["FULL stress"]; m = o.net.groupby(o.index + pd.offsets.MonthEnd(0)).sum(); d = dsr(m, 69)
    if mode == "last":
        bar = {"return > 0": m.sum() > 0, "Sharpe >= 0.5": min(r["sr"], r["sr_month"]) >= .5}
    else:
        bar = {"net Sharpe >= 1": min(r["sr"], r["sr_month"]) >= 1, "alpha t >= 2": r["t"] >= 2, "both halves": min(r["early"], r["late"]) > 0, "stress > 0": z["sr"] > 0} | ({"Lo >= 1": r["sr_lo"] >= 1, "Deflated Sharpe": d >= .95} if mode == "test" else {})
    o.to_csv(OUT / f"{mode}_daily.csv"); bar = {q: bool(v) for q, v in bar.items()}; print("Deflated Sharpe", round(d, 3), bar, "PASS" if all(bar.values()) else "FAIL"); log({"mode": mode, "results": R, "dsr": d, "bar": bar, "risk": RISK})


if __name__ == "__main__":
    run(sys.argv[1])
