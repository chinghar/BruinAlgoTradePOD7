"""Damping into the close. Rules: reports_close/PREREG.md. Usage: run.py design [round]"""
import hashlib, json, os, sys
import numpy as np, pandas as pd
from scipy.stats import norm
from netspec.edge import bt, close as c, data, seal

ROOT, OUT = seal.ROOT, seal.ROOT / "reports_close"


def factors(P):
    k = data.kf("F-F_Research_Data_5_Factors_2x3_daily").join(data.kf("F-F_Momentum_Factor_daily")).join(data.kf("F-F_ST_Reversal_Factor_daily")).drop(columns="RF").fillna(0.0).rename(columns=str.strip)
    return k.assign(LAST=P["y"][[x for x in P["cols"] if x in c.EQ]].mean(axis=1)).dropna()


def stats(o, F, cut):
    x = o.net; k = .10 / (x.std() * 252 ** .5); e = (x * k).cumsum(); al, t, _ = bt.alpha(x * k, F, 10); m = (x * k).groupby(x.index + pd.offsets.MonthEnd(0)).sum()
    return dict(n=len(x), gross=bt.sharpe(o.gross, 252), sr=bt.sharpe(x, 252), sr_month=bt.sharpe(m, 12), t=t, alpha=al * 252, cost=o.cost.mean() * k * 252, lev=(o.lev * k).mean(), maxlev=(o.lev * k).max(), maxdd=(e - e.cummax().clip(lower=0)).min(),
                worst=(x * k).min(), early=(x * k)[:cut].mean() * 252, late=(x * k)[cut:].mean() * 252, active=(o.held > 0).mean(), held=o.held.mean(), skew=x.skew())


def plain(P):
    w = pd.DataFrame(0.0, P["days"], P["cols"])
    for s in ("SPY", "QQQ", "IWM"):
        if s in w:
            w[s] = np.sign(P["x"][s]) / P["sl"][s] / 3
    return w


def log(e):
    e["sha256"] = {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in ("reports_close/PREREG.md", "src/netspec/edge/close.py", "scripts/close/run.py")}
    with open(OUT / "trials.jsonl", "a") as fh:
        fh.write(json.dumps(e, default=float) + "\n")


def table(P, books, a, b, cut, mode):
    F, R = factors(P), {}
    for name, (f, fixed) in books.items():
        for tag, m in (("", 1.0), (" x2 cost", 2.0)):
            o = c.backtest(P, f, a, b, m, fixed=fixed)
            if o.net.std() > 0:
                R[name + tag] = stats(o, F, cut)
            if name == "FULL" and not tag:
                Y = o.net / (o.net.std() * 252 ** .5) * 10
    T = pd.DataFrame(R).T; print(T.astype(float).round(3).to_string()); print("FULL net % by year at 10% vol", Y.groupby(Y.index.year).sum().round(1).to_dict())
    log({"mode": mode, "results": R}); return T


def final(mode):
    """The one run on 2013-2024 (test) and, only after a pass, on 2025 (last)."""
    a, b, cut, later = {"test": ("2013-01-01", "2024-12-31", "2018-12-31", [(2013, 2024)]), "last": ("2025-01-01", "2025-12-31", "2025-06-30", [(2013, 2024), (2025, 2025)])}[mode]
    if mode == "last":
        assert json.loads(open(OUT / "trials.jsonl").readlines()[-1]).get("bar_pass"), "2025 is opened only by a pass"
    ret, prc = c.crsp_all(later); P = c.panel(c.quotes("2004-01-01", b), ret, prc, auction=True); y = P["days"].year
    print("days", pd.Series(y).value_counts().sort_index().to_dict()); print("funds traded per day", P["ok"].sum(axis=1).groupby(y).mean().round(1).to_dict())
    k = y >= int(a[:4]); assert P["y"][k].where(P["ok"][k]).abs().max().max() < .25 and P["ok"][k].sum(axis=1).median() > 20 and P["days"][-1] <= pd.Timestamp(b), "data problem: stop before the run is used"
    S, h = c.split(P); os.close(os.open(OUT / f"{mode}.lock", os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    f, B = c.forecast(P, S, h, hot=False); [print(q, np.round(v, 3).tolist()) for q, v in B.items() if q[1] in (2013, 2019, 2024)]
    books = {"FULL": (f, None), "MODE": (c.forecast(P, S, h, use=("cx", "cv"), hot=False)[0], None), "GAP": (c.forecast(P, S, h, use=("gx", "gv"), hot=False)[0], None), "PLAIN": (pd.DataFrame(1.0, P["days"], P["cols"]), plain(P))}
    T = table(P, books, a, b, cut, mode); r, z = T.loc["FULL"], T.loc["FULL x2 cost"]; o = c.backtest(P, f, a, b); m = o.net.groupby(o.index + pd.offsets.MonthEnd(0)).sum(); o.to_csv(OUT / f"{mode}_daily.csv")
    s, n, t = m.mean() / m.std(), 63, len(m); top = ((1 - np.euler_gamma) * norm.ppf(1 - 1 / n) + np.euler_gamma * norm.ppf(1 - 1 / n / np.e)) / np.sqrt(t - 1); ds = norm.cdf((s - top) * np.sqrt(t - 1) / np.sqrt(1 - m.skew() * s + (m.kurt() + 2) / 4 * s ** 2))
    bar = {"return > 0": m.sum() > 0, "Sharpe >= 0.5": min(r.sr, r.sr_month) >= .5} if mode == "last" else {"net Sharpe >= 1": min(r.sr, r.sr_month) >= 1, "alpha t >= 2": r.t >= 2, "both halves": min(r.early, r.late) > 0, "doubled costs": z.sr > 0, "Deflated Sharpe": ds >= .95}
    bar = {q: bool(v) for q, v in bar.items()}; print("Deflated Sharpe", round(ds, 3), bar, "PASS" if all(bar.values()) else "FAIL"); log({"mode": mode + " verdict", "bar": bar, "dsr": ds, "bar_pass": all(bar.values())})


if __name__ == "__main__":
    if sys.argv[1:] in (["test"], ["last"]):
        final(sys.argv[1]); sys.exit()
    two = sys.argv[1:] == ["2"]
    ret, prc = c.crsp(1998, 2012); P = c.panel(c.quotes("2004-01-01", "2012-12-31"), ret, prc, auction=two); assert P["days"][-1].year <= 2012
    S, h = c.split(P); hot = not two; f, B = c.forecast(P, S, h, hot=hot)
    print("days", len(P["days"]), "funds traded per day by year", P["ok"].sum(axis=1).groupby(P["days"].year).mean().round(1).to_dict())
    print("coefficients: common x, v; gap x, v; then times heat"); [print(k, np.round(v, 3).tolist()) for k, v in B.items() if k[1] in (2006, 2009, 2012)]
    w = plain(P); one = pd.DataFrame(1.0, P["days"], P["cols"])
    books = {"FULL": (f, None), "MODE": (c.forecast(P, S, h, use=("cx", "cv"), hot=hot)[0], None), "GAP": (c.forecast(P, S, h, use=("gx", "gv"), hot=hot)[0], None), "PLAIN": (one, w)}
    if not two:
        books["NOHEAT"] = (c.forecast(P, S, h, hot=False)[0], None)
    T = table(P, books, "2006-01-01", "2012-12-31", "2009-12-31", "design round 2" if two else "design"); r = T.loc["FULL"]
    ok = {"net Sharpe >= 1": r.sr >= 1, "alpha t >= 2": r.t >= 2, "both halves": min(r.early, r.late) > 0}
    print({k: bool(v) for k, v in ok.items()}, "GO ON" if all(ok.values()) else "STOP BAR")
