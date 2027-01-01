"""Pressure and heat gaps in the coin network. `cal`: book on 2021-2022. Rules: reports_pressure/PREREG.md."""
import hashlib, json, sys
import numpy as np, pandas as pd
from netspec.edge import bt, coins as c, perp, seal

ROOT, OUT = seal.ROOT, seal.ROOT / "reports_pressure"
CODE = ["reports_pressure/PREREG.md", "src/netspec/edge/coins.py", "src/netspec/edge/perp.py", "src/netspec/edge/world.py", "scripts/pressure/run.py"]
LAGS = 14


def hac_sharpe(x):
    e = (x - x.mean()).to_numpy(); n = len(e)
    v = e @ e / n + 2 * sum((1 - k / (LAGS + 1)) * (e[k:] @ e[:-k]) / n for k in range(1, LAGS + 1))
    return x.mean() / np.sqrt(v) * 365 ** .5


def stats(o, A, B, base=None):
    x = o.net; e = x.cumsum()
    a, t, _ = bt.alpha(x, A.reindex(x.index), LAGS)
    r = dict(n=len(x), gross=bt.sharpe(o.price + o.fund, 365), sr=bt.sharpe(x, 365), sr_hac=hac_sharpe(x), ann=x.mean() * 365, vol=x.std() * 365 ** .5, maxdd=(e - e.cummax().clip(lower=0)).min(), worst=x.min(),
             alpha=a * 365, tA=t, tB=bt.alpha(x, B.reindex(x.index), LAGS)[1], fund=o.fund.mean() * 365, cost=o.cost.mean() * 365, to=o.to.mean(), lev=o.lev.mean(), netexp=o.netexp.mean(), maxw=o.maxw.max(), n_coins=o.n.mean())
    if base is not None:
        r["t_plain"] = bt.alpha(x, A.reindex(x.index).assign(PLAIN=base.net), LAGS)[1]
    return r


def log(e):
    e["sha256"] = {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in CODE}
    with open(OUT / "trials.jsonl", "a") as fh:
        fh.write(json.dumps(e, default=float) + "\n")


def runs(P, K, a, b, scale=None):
    O, coef = {}, {}
    for k, cols in (("PLAIN", c.PLAIN), ("FULL", c.PRESSURE)):
        f, T, B = c.forecasts(P, cols)
        O[k] = c.backtest(P, K, f, T, a, b, scale=scale and scale[k])
        O[k + " stress"] = c.backtest(P, K, f, T, a, b, 2.0, O[k].attrs["scale"])
        coef[k] = dict(B=B, T=T)
    return O, coef


def table(O, A, B):
    R = {k: stats(o, A, B, O["PLAIN" + k[4:]] if k.startswith("FULL") else None) for k, o in O.items()}
    print(pd.DataFrame(R).T.round(3).to_string())
    for k in ("FULL", "PLAIN"):
        x = O[k].net
        print(k, "net % by quarter", (x.groupby(pd.PeriodIndex(x.index, freq="Q")).sum() * 100).round(1).tolist())
    return R


def cal():
    a, b = "2021-01-01", "2022-12-30"
    M = perp.load(2020, 2022); P, K = c.panel(M)
    print("coins per day", P.groupby(P.t.dt.year).apply(lambda d: len(d) / d.t.nunique()).round(0).to_dict())
    O, coef = runs(P, K, a, b)
    for k in coef:
        print(k, "response x1000 by refit", (coef[k]["B"].loc["2021":].iloc[::6] * 1000).round(1).to_dict("list"), "| T days %.1f" % coef[k]["T"].iloc[-1])
    A, B = c.factors(P)
    R = table(O, A, B); w = B.loc[a:b]
    print("factor Sharpe", (w.mean() / w.std() * 365 ** .5).round(2)[["BTC", "COINS", "cMOM", "cREV", "cCARRY", "cSIZE", "cLOWV"]].to_dict())
    r = R["FULL"]; go = bool(min(r["sr"], r["sr_hac"]) >= 1 and (r["tA"] >= 2 or r["sr"] >= 1.5) and R["FULL stress"]["ann"] > 0)
    print("STOP BAR:", "continue" if go else "DROP")
    json.dump({"scale": {k: O[k].attrs["scale"] for k in ("FULL", "PLAIN")}}, open(OUT / "frozen.json", "w"))
    log({"mode": "cal", "results": R, "continue": go})


if __name__ == "__main__":
    {"cal": cal}[sys.argv[1]]()
