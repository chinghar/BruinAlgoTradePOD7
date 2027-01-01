"""Newton's law of cooling on the fear curve. Rules: reports_cooling/PREREG.md. Usage: run.py design"""
import hashlib, json, os, sys
import numpy as np, pandas as pd
from scipy.stats import norm
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "close"))
from netspec.edge import close, cooling as c, data, seal
from run import stats

ROOT, OUT = seal.ROOT, seal.ROOT / "reports_cooling"


def log(e):
    e["sha256"] = {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in ("reports_cooling/PREREG.md", "src/netspec/edge/cooling.py", "scripts/cooling/run.py")}
    with open(OUT / "trials.jsonl", "a") as fh:
        fh.write(json.dumps(e, default=float) + "\n")


def books(S, R, first_k, first, use=("s", "c", "v")):
    G, K = c.force(S, first_k); G = {e: g.reindex(R.index).ffill(limit=3) for e, g in G.items()}; F, B = c.forecast(G, R, first, use=use); Fs, Bs = c.forecast(G, R, first, use=("s",))
    sd = R.rolling(60, min_periods=50).std(); const = pd.DataFrame({"front": -sd["front"], "mid": 0.0 * sd["mid"]}).where(F["front"].notna())  # same Sharpe expected every day, hedged with SPY only
    W = {"FULL": c.positions(F, R), "SLOPE": c.positions(Fs, R)}; q = R.copy(); q["mid"] = 0.0; q["mid"] += np.random.default_rng(0).normal(0, 1e-3, len(q)); W["CONST"] = c.positions(const, q).assign(mid=0.0)
    return W, K, B, Bs


def score(W, R, a, b, cut):
    k = data.kf("F-F_Research_Data_5_Factors_2x3_daily").join(data.kf("F-F_Momentum_Factor_daily")).join(data.kf("F-F_ST_Reversal_Factor_daily")).rename(columns=str.strip); rf = k.RF
    O = {(n, m): c.backtest(w, R, rf, a, b, m) for n, w in W.items() for m in (1.0, 2.0)}; F = k.drop(columns="RF").join(R["SPY"].rename("SPY")).join(O["CONST", 1.0].net.rename("CONST"), how="right").fillna(0.0); T = {}
    for (n, m), o in O.items():
        T[n + ("" if m == 1 else " x2 cost")] = stats(o, F.drop(columns="CONST") if n == "CONST" else F, cut)
        if m == 1:
            x = o.net * 10 / (o.net.std() * 252 ** .5); print(n, "net % by year at 10% vol", x.groupby(x.index.year).sum().round(1).to_dict(), "| corr with CONST", round(o.net.corr(O["CONST", 1.0].net), 2))
    print(pd.DataFrame(T).T.drop(columns=["active", "held"]).astype(float).round(3).to_string()); return T, O


def dsr(x, n):
    s, T = x.mean() / x.std(), len(x); top = ((1 - np.euler_gamma) * norm.ppf(1 - 1 / n) + np.euler_gamma * norm.ppf(1 - 1 / n / np.e)) / np.sqrt(T - 1)
    return norm.cdf((s - top) * np.sqrt(T - 1) / np.sqrt(1 - x.skew() * s + (x.kurt() + 2) / 4 * s ** 2))


def final(mode):
    """The one run on 2013-2024 (test) and, only after a pass, on 2025 (last)."""
    later = [(2013, 2024)] + ([(2025, 2025)] if mode == "last" else []); a, b, cut = {"test": ("2013-01-01", "2024-12-31", "2018-12-31"), "last": ("2025-01-01", "2025-12-31", "2025-06-30")}[mode]
    if mode == "last":
        assert json.loads(open(OUT / "trials.jsonl").readlines()[-1]).get("mode") == "test" and all(json.loads(open(OUT / "trials.jsonl").readlines()[-1])["bar"].values()), "2025 is opened only by a pass"
    S = c.surface((1996, 2012), *later); r, _ = close.crsp(1998, 2012); syn = c.synthetic(S); real, d = c.funds(*later); real = real[real.index <= S.index[-1]]; R = pd.concat([syn.join(r["SPY"]).loc["1998-01-01":"2012-12-31"], real])
    w = np.log1p(syn.join(real[["front", "mid"]], rsuffix="_real").loc[a:b].dropna()).groupby(pd.Grouper(freq="W")).sum(); fc, mc = w["front"].corr(w["front_real"]), w["mid"].corr(w["mid_real"]); k = real.loc[a:b]
    print("surface to", S.index[-1].date(), "funds", k.index[0].date(), k.index[-1].date(), len(k), "days, missing", k.isna().mean().round(4).to_dict(), "without surface", int((~k.index.isin(S.index)).sum()), "weekly corr real/synthetic", round(fc, 3), round(mc, 3)); z = d[d.date >= a]
    print("quoted closing spread bps", (((z.ask - z.bid) / z.prc * 1e4).groupby(z.ticker).median()).round(1).to_dict())
    assert fc >= .8 and mc >= .7 and k.isna().mean().max() <= .01 and (~k.index.isin(S.index)).mean() < .01, "data problem: stop before the run is used"
    os.close(os.open(OUT / f"{mode}.lock", os.O_CREAT | os.O_EXCL | os.O_WRONLY)); b = str(min(pd.Timestamp(b), R.index[-1]).date())
    W, K, B, _ = books(S, R, 1998, 2000); W["FULL one day late"] = W["FULL"].shift(); print("force on return: slope, cooling, velocity", {y: np.round(v, 3).tolist() for y, v in B.items() if y in (2013, 2018, 2024, 2025)}); print("mean weights", {n: q.loc[a:b].mean().round(3).to_dict() for n, q in W.items()})
    T, O = score(W, R, a, b, cut); f, x2 = T["FULL"], T["FULL x2 cost"]; x = O["FULL", 1.0].net; m = x.groupby(x.index + pd.offsets.MonthEnd(0)).sum(); ds = dsr(m, 64); pd.DataFrame({n: O[n, 1.0].net for n in W}).to_csv(OUT / f"{mode}_daily.csv")
    bar = {"return > 0": x.sum() > 0, "Sharpe >= 0.5": min(f["sr"], f["sr_month"]) >= .5} if mode == "last" else {"net Sharpe >= 1": min(f["sr"], f["sr_month"]) >= 1, "alpha t >= 2": f["t"] >= 2, "both halves": min(f["early"], f["late"]) > 0, "doubled costs": x2["sr"] > 0, "Deflated Sharpe": ds >= .95}
    bar = {q: bool(v) for q, v in bar.items()}; print("Deflated Sharpe", round(ds, 3), bar, "PASS" if all(bar.values()) else "FAIL"); log({"mode": mode, "results": T, "dsr": ds, "bar": bar})


if __name__ == "__main__":
    if sys.argv[1:] in (["test"], ["last"]):
        final(sys.argv[1]); sys.exit()
    S = c.surface((1996, 2012)); r, _ = close.crsp(1998, 2012); R = c.synthetic(S).join(r["SPY"]).loc["1998-01-01":]; assert S.index[-1].year <= 2012
    q = close.quotes("2009-01-01", "2012-12-31")[close.OUT]["mid"]["VXX"].dropna(); v = q.pct_change(); v = v.where(v.abs() < 1.5, q / q.shift() / 4 - 1)  # two 1-for-4 reverse splits
    j = pd.DataFrame({"syn": R["front"], "vxx": v}).dropna(); w = np.log1p(j).groupby(j.index.to_period("W")).sum(); print("VXX check: days", len(j), "daily corr", round(j.corr().iloc[0, 1], 3), "weekly corr", round(w.corr().iloc[0, 1], 3), "yearly log return syn/vxx", (np.log1p(j).mean() * 252).round(2).to_dict(), "vol", (j.std() * 252 ** .5).round(2).to_dict())
    W, K, B, Bs = books(S, R, 1998, 2000); print("cooling half-life in days", {y: round(np.log(2) / k, 0) for y, k in K.items() if y % 4 == 0}); print("force on return: slope, cooling, velocity", {y: np.round(b, 3).tolist() for y, b in B.items() if y % 4 == 0}, "slope", {y: np.round(b, 3).tolist() for y, b in Bs.items() if y % 6 == 0})
    print("mean weights", {n: w[w.index >= "2000"].mean().round(3).to_dict() for n, w in W.items()})
    T, O = score(W, R, "2000-02-01", "2012-12-31", "2006-12-31"); r, z = T["FULL"], T["FULL x2 cost"]
    ok = {"VXX match": bool(w is not None and np.log1p(j).groupby(j.index.to_period("W")).sum().corr().iloc[0, 1] >= .8), "net Sharpe >= 1": min(r["sr"], r["sr_month"]) >= 1, "alpha t >= 2": r["t"] >= 2, "both halves": min(r["early"], r["late"]) > 0, "doubled costs": z["sr"] > 0}
    ok = {k: bool(v) for k, v in ok.items()}; print(ok, "GO ON" if all(ok.values()) else "STOP BAR"); log({"mode": "design round 2", "results": T, "bar": ok})
