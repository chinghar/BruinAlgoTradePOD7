"""Sister springs. Rules: reports_sisters/PREREG.md. Usage: run.py design | test | last"""
import hashlib, json, os, sys
import numpy as np, pandas as pd
from scipy.stats import norm
from netspec.edge import bt, data, ratchet as rt, seal, sisters as s

ROOT, OUT, RISK = seal.ROOT, seal.ROOT / "reports_sisters", 1.0


def load(y0, y1):
    q = pd.concat([pd.read_parquet(s.RAW / f"iid_{y}.parquet") for y in range(y0, y1 + 1)]); q["id"] = q.root + "." + q.suf
    d = pd.concat([pd.read_parquet(f) for f in sorted(s.RAW.glob("div_*.parquet")) if int(f.stem[4:8]) <= y1]); return s.panel(q, d)


def factors(ix, univ):
    k = data.kf("F-F_Research_Data_5_Factors_2x3_daily").join(data.kf("F-F_Momentum_Factor_daily")).join(data.kf("F-F_ST_Reversal_Factor_daily")).rename(columns=str.strip)
    return k.drop(columns="RF").reindex(ix).fillna(0.0).assign(PREF=univ, PREFLAG=univ.shift().fillna(0.0))


def stats(o, cut):
    x = o.net; k = .10 / (x.std() * 252 ** .5); e = (x * k).cumsum(); a, t, _ = bt.alpha(x * k, factors(x.index, o.univ), 10); m = (x * k).groupby(x.index + pd.offsets.MonthEnd(0)).sum()
    return dict(n=len(x), vol=x.std() * 252 ** .5, gross=bt.sharpe(o.gross, 252), sr=bt.sharpe(x, 252), sr_month=bt.sharpe(m, 12), sr_lo=rt.lo_sharpe(m), t=t, alpha=a * 252, cost=o.cost.mean() * k * 252, borrow=o.borrow.mean() * k * 252, to=o.to.mean() * k, lev=(o.lev * k).mean(), maxdd=(e - e.cummax().clip(lower=0)).min(),
                worst=(x * k).min(), early=(x * k)[:cut].mean() * 252, late=(x * k)[cut:].mean() * 252, held=o.held.mean(), names=o.n.mean(), maxw=(o.maxw * k).max(), netexp=(o.netexp * k).mean())


def log(e):
    e["sha256"] = {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in ("reports_sisters/PREREG.md", "src/netspec/edge/sisters.py", "scripts/sisters/run.py")}
    with open(OUT / "trials.jsonl", "a") as fh:
        fh.write(json.dumps(e, default=float) + "\n")


def dsr(x, n):
    z, T = x.mean() / x.std(), len(x); top = ((1 - np.euler_gamma) * norm.ppf(1 - 1 / n) + np.euler_gamma * norm.ppf(1 - 1 / n / np.e)) / np.sqrt(T - 1)
    return norm.cdf((z - top) * np.sqrt(T - 1) / np.sqrt(1 - x.skew() * z + (x.kurt() + 2) / 4 * z ** 2))


def run(mode):
    a, b, cut = {"design": ("2006-01-01", "2012-12-31", "2009-06-30"), "test": ("2013-01-01", "2024-12-31", "2018-12-31"), "last": ("2025-01-01", "2025-12-31", "2025-06-30")}[mode]
    P = load(2004, int(b[:4])); S = s.states(P); y = P["days"].year; ok = S["ok"]; print("days", pd.Series(y).value_counts().sort_index().to_dict()); print("tradable series per day", ok.sum(axis=1).groupby(y).mean().round(0).to_dict())
    print("half-spread bps", (P["h1"].where(ok).stack().groupby(level=0).median().groupby(lambda d: d.year).mean() * 1e4).round(1).to_dict(), "| residual vol per day bps", round(S["s"].where(ok).stack().median() * 1e4, 1))
    k = y >= int(a[:4]); assert P["days"][-1] <= pd.Timestamp(b) and ok[k].sum(axis=1).median() > 30, "data problem: stop before the run is used"
    if mode != "design":
        os.close(os.open(OUT / f"{mode}.lock", os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    f, B, life = s.forecasts(P, S, int(a[:4]), int(b[:4])); print("force by speed 20, 60 days", {j: np.round(v, 4).tolist() for j, v in B.items()}, "| forecast life days", {j: round(v, 1) for j, v in life.items()})
    R = {}
    for tag, m, bo in (("FULL", 1.0, .03), ("FULL stress", 2.0, .06)):
        o = s.backtest(P, S, f, life, a, b, m, bo, risk=RISK); R[tag] = stats(o, cut)
        if tag == "FULL":
            keep = o; x = o.net * 10 / (o.net.std() * 252 ** .5); print("net % by year at 10% vol", x.groupby(x.index.year).sum().round(1).to_dict())
    print(pd.DataFrame(R).T.astype(float).round(3).to_string()); r, z = R["FULL"], R["FULL stress"]; m = keep.net.groupby(keep.index + pd.offsets.MonthEnd(0)).sum(); d = dsr(m, 67)
    if mode == "last":
        bar = {"return > 0": m.sum() > 0, "Sharpe >= 0.5": min(r["sr"], r["sr_month"]) >= .5}
    else:
        bar = {"net Sharpe >= 1": min(r["sr"], r["sr_month"]) >= 1, "alpha t >= 2": r["t"] >= 2, "both halves": min(r["early"], r["late"]) > 0, "stress > 0": z["sr"] > 0} | ({"Lo >= 1": r["sr_lo"] >= 1, "Deflated Sharpe": d >= .95} if mode == "test" else {})
    keep.to_csv(OUT / f"{mode}_daily.csv"); bar = {q: bool(v) for q, v in bar.items()}; print("Deflated Sharpe", round(d, 3), bar, "PASS" if all(bar.values()) else "FAIL"); log({"mode": mode, "results": R, "dsr": d, "bar": bar})


if __name__ == "__main__":
    run(sys.argv[1])
