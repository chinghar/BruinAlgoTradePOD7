"""Peer gaps in the ETF network. `cal`: book 2005-2012, refitted on past data only. Rules: reports_etf/PREREG.md."""
import hashlib, json, sys
import numpy as np, pandas as pd
from netspec.edge import bt, coins as c, etf, seal

ROOT, OUT = seal.ROOT, seal.ROOT / "reports_etf"
CODE = ["reports_etf/PREREG.md", "scripts/etf/run.py"] + [f"src/netspec/edge/{k}.py" for k in ("etf", "coins", "perp", "world")]


def stats(o, F, base=None):
    q = o.index + pd.offsets.MonthEnd(0); m = o[["price", "cost", "net", "to"]].groupby(q).sum(); x = m.net; e = x.cumsum(); G = F.reindex(x.index)
    a, t, _ = bt.alpha(x, G, 6)
    r = dict(n=len(x), gross=bt.sharpe(m.price, 12), sr=bt.sharpe(x, 12), ann=x.mean() * 12, vol=x.std() * 12 ** .5, maxdd=(e - e.cummax().clip(lower=0)).min(), worst=x.min(), alpha=a * 12, t=t,
             cost=m.cost.mean() * 12, to_day=o.to.mean(), lev=o.lev.mean(), netexp=o.netexp.mean(), maxw=o.maxw.max(), funds=o.n.mean())
    if base is not None:
        r["t_raw"] = bt.alpha(x, G.assign(RAW=base.net.groupby(q).sum()), 6)[1]
    return r


def log(e):
    e["sha256"] = {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in CODE}
    with open(OUT / "trials.jsonl", "a") as fh:
        fh.write(json.dumps(e, default=float) + "\n")


def table(P, K, a, b, scale=None):
    O, F = {}, etf.factors(P)
    for k, cols in (("RAW", etf.OWN), ("FULL", etf.FULL)):
        f, T, B = c.forecasts(P, cols, "2005-01-01", pd.Timedelta(days=6), 1825)
        O[k] = c.backtest(P, K, f, T, a, b, scale=scale and scale[k], borrow=.01, days=252)
        O[k + " stress"] = c.backtest(P, K, f, T, a, b, 2.0, O[k].attrs["scale"], borrow=.02, days=252)
        print(k, "response x1000, yearly", (B.loc[a:].iloc[::36] * 1000).round(1).to_dict("list"), "| T days %.1f" % T.iloc[-1])
    R = {k: stats(o, F, O["RAW" + k[4:]] if k.startswith("FULL") else None) for k, o in O.items()}
    print(pd.DataFrame(R).T.astype(float).round(3).to_string())
    for k in ("FULL", "RAW"):
        print(k, "net % by year", (O[k].net.groupby(O[k].index.year).sum() * 100).round(1).to_dict())
    return O, R


def cal():
    P, K = etf.panel(etf.load(1998, 2012))
    print("first day", P.t.min().date(), "funds a day", P.groupby(P.t.dt.year).apply(lambda d: len(d) / d.t.nunique()).round(0).astype(int).to_dict(), "| median cost bps %.1f" % (P[P.t >= "2005"].cost.median() * 1e4))
    O, R = table(P, K, "2005-01-01", "2012-12-26")
    r = R["FULL"]; go = bool(r["sr"] >= 1 and r["t"] >= 2 and R["FULL stress"]["ann"] > 0)
    print("STOP BAR:", "continue" if go else "DROP")
    json.dump({"scale": {k: O[k].attrs["scale"] for k in ("FULL", "RAW")}}, open(OUT / "frozen.json", "w"))
    log({"mode": "cal", "results": R, "continue": go})


if __name__ == "__main__":
    {"cal": cal}[sys.argv[1]]()
