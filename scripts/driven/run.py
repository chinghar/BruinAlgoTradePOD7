"""Scheduled flows with one relaxation law. Rules: reports_driven/PREREG.md"""
import hashlib, json, os, sys
import numpy as np, pandas as pd
from scipy.stats import norm
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "close"))
from netspec.edge import close, data, driven as d, seal
from run import stats

ROOT, OUT = seal.ROOT, seal.ROOT / "reports_driven"


def log(e):
    e["sha256"] = {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in ("reports_driven/PREREG.md", "src/netspec/edge/driven.py", "scripts/driven/run.py")}
    with open(OUT / "trials.jsonl", "a") as fh:
        fh.write(json.dumps(e, default=float) + "\n")


def factors(P):
    k = data.kf("F-F_Research_Data_5_Factors_2x3_daily").join(data.kf("F-F_Momentum_Factor_daily")).join(data.kf("F-F_ST_Reversal_Factor_daily")).rename(columns=str.strip); rf = k.RF.reindex(P["days"]).fillna(0)
    return k.drop(columns="RF").fillna(0).join(P["hold"].sub(rf, axis=0)).dropna(), rf


def score(P, B, F, rf, a, b, cut):
    R, X = {}, {}
    for name, w in B.items():
        for tag, m, v in (("", 1.0, w), (" x2 cost", 2.0, w), (" one day late", 1.0, w.shift())):
            o = d.backtest(P, v, rf, a, b, m); R[name + tag] = stats(o, F, cut)
            if not tag:
                X[name] = o.net
                x = o.net * .1 / (o.net.std() * 252 ** .5) * 100; print(name, "net % by year at 10% vol", x.groupby(x.index.year).sum().round(1).to_dict())
    print(pd.DataFrame(R).T.drop(columns=["active", "held"]).astype(float).round(3).to_string()); return R, X


def dsr(x, n):
    """Deflated Sharpe of monthly returns x against the best of n trials (Bailey and Lopez de Prado)."""
    s, T = x.mean() / x.std(), len(x); top = ((1 - np.euler_gamma) * norm.ppf(1 - 1 / n) + np.euler_gamma * norm.ppf(1 - 1 / n / np.e)) / np.sqrt(T - 1)
    return norm.cdf((s - top) * np.sqrt(T - 1) / np.sqrt(1 - x.skew() * s + (x.kurt() + 2) / 4 * s ** 2))


def run(mode):
    spans = [(2004, 2012)] + ([(2013, 2024)] if mode != "design" else []) + ([(2025, 2025)] if mode == "last" else [])
    a, b, cut = {"design": ("2005-07-01", "2012-12-31", "2008-12-31"), "test": ("2013-01-01", "2024-12-31", "2018-12-31"), "last": ("2025-01-01", "2025-12-31", "2025-06-30")}[mode]
    Q, ret, prc, first = d.load(spans); P = d.panel(Q, ret, prc); A = d.auction_calendar(first, P["days"]); assert P["days"][-1] <= pd.Timestamp(b)
    y = P["days"].year; print("days", pd.Series(y).value_counts().sort_index().to_dict()); print("auctions", pd.Series([x[0].year for x in A]).value_counts().sort_index().to_dict()); print("half-spreads bps", (P["hs"][y >= int(a[:4])].median() * 1e4).round(2).to_dict())
    late = P["days"] >= a; assert P["hold"][late].notna().mean().min() > .99 and P["move"][late].abs().max().max() < .2, "data problem: stop before the run is used"
    if mode != "design":
        os.close(os.open(OUT / f"{mode}.lock", os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    B = d.positions(P, A); F, rf = factors(P); R, X = score(P, B, F, rf, a, b, cut); r, z = R["ALL"], R["ALL x2 cost"]
    k = .1 / (X["ALL"].std() * 252 ** .5); m = (X["ALL"] * k).groupby(X["ALL"].index + pd.offsets.MonthEnd(0)).sum(); X = pd.DataFrame(X); X.to_csv(OUT / f"{mode}_daily.csv")
    ds = dsr(m, 63); print("Deflated Sharpe 63 / 200 strategies", round(ds, 3), round(dsr(m, 200), 3), "| monthly alpha check, positive months", round((m > 0).mean(), 2))
    if mode == "last":
        bar = {"return > 0": r["alpha"] == r["alpha"] and X["ALL"].sum() > 0, "Sharpe >= 0.5": min(r["sr"], r["sr_month"]) >= .5}
    else:
        bar = {"net Sharpe >= 1": min(r["sr"], r["sr_month"]) >= 1, "alpha t >= 2": r["t"] >= 2, "both halves": min(r["early"], r["late"]) > 0, "doubled costs": z["sr"] > 0, "Deflated Sharpe": ds >= .95}
    bar = {k: bool(v) for k, v in bar.items()}; print(bar, "PASS" if all(bar.values()) else "FAIL"); log({"mode": mode, "results": R, "dsr": ds, "bar": bar})


if __name__ == "__main__":
    run(sys.argv[1])
