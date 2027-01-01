"""Stick-slip springs on perpetual futures. `cal`: 2020-2022. Rules: reports_perp/PREREG.md."""
import hashlib, json, sys
import numpy as np, pandas as pd
from netspec.edge import bt, perp as p, seal

ROOT, OUT = seal.ROOT, seal.ROOT / "reports_perp"
CODE = ["reports_perp/PREREG.md", "src/netspec/edge/perp.py", "scripts/perp/run.py"]
LAGS = 12


def hac_sharpe(x):
    e = (x - x.mean()).to_numpy(); n = len(e)
    v = e @ e / n + 2 * sum((1 - k / (LAGS + 1)) * (e[k:] @ e[:-k]) / n for k in range(1, LAGS + 1))
    return x.mean() / np.sqrt(v) * 52 ** .5


def stats(o, F, base=None):
    x = o.net; G = F.reindex(x.index)
    a, t, _ = bt.alpha(x, G, LAGS)
    e = x.cumsum()
    r = dict(n=len(x), sr=bt.sharpe(x, 52), sr_hac=hac_sharpe(x), ann=x.mean() * 52, vol=x.std() * 52 ** .5, maxdd=(e - e.cummax().clip(lower=0)).min(), worst=x.min(), pos=(x > 0).mean(), alpha=a * 52, t=t,
             carry=o.carry.mean() * 52, basis=(o.gross - o.carry).mean() * 52, cost=o.cost.mean() * 52, rf=o.rf.mean() * 52, inv=o.inv.mean(), held=o.held.mean(), to=o.to.mean())
    if base is not None:
        r["t_plain"] = bt.alpha(x, G.assign(PLAIN=base.net), LAGS)[1]
    return r


def log(e):
    e["sha256"] = {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in CODE}
    with open(OUT / "trials.jsonl", "a") as fh:
        fh.write(json.dumps(e, default=float) + "\n")


def runs(P, coef, a, b):
    O = {}
    for k in ("FULL", "OWN", "PLAIN"):
        f = p.forecast(P, pd.Series(coef[k]["coef"]) if k != "PLAIN" else None)
        for m, tag in ((1.0, ""), (2.0, " stress")):
            O[k + tag] = p.backtest(P, f, coef[k]["T"], a, b, m)
    return O


def table(O, F):
    R = {k: stats(o, F, None if "PLAIN" in k else O["PLAIN" + (" stress" if "stress" in k else "")]) for k, o in O.items()}
    print(pd.DataFrame(R).T.round(3).to_string())
    print("net % by half year", {k: (O[k].net.groupby([O[k].index.year, (O[k].index.month > 6) + 1]).sum() * 100).round(1).tolist() for k in ("FULL", "OWN", "PLAIN")})
    return R


def cal():
    a, b = "2020-01-01", "2022-12-31"
    M = p.load(2020, 2022); P = p.panel(M)
    print("weeks", P.t.nunique(), "first", P.t.min().date(), "coins per week by year", P.groupby(P.t.dt.year).apply(lambda d: len(d) / d.t.nunique()).round(0).to_dict(), "delisted while eligible", int((P.dead == True).sum()))
    coef = {"PLAIN": {"T": p.horizon(P, p.forecast(P, None))}}
    for k, c in p.SETS.items():
        be, ts = p.fit(P, c, b)
        coef[k] = dict(coef=be.to_dict(), t=ts.to_dict(), T=p.horizon(P, p.forecast(P, be)))
        print(k, "coef", be.round(4).to_dict(), "t", ts.round(1).to_dict())
    print("horizon weeks", {k: round(float(c["T"]), 1) for k, c in coef.items()})
    O = runs(P, coef, a, b)
    F = p.weekly_factors(M, O["FULL"].index)
    R = table(O, F)
    r = R["FULL"]; go = bool(min(r["sr"], r["sr_hac"]) >= 1 and r["t"] >= 2 and R["FULL stress"]["ann"] > 0 and r["t_plain"] >= 2)
    print("STOP BAR:", "continue" if go else "DROP")
    json.dump(coef, open(OUT / "frozen.json", "w"), default=float)
    log({"mode": "cal", "results": R, "coef": coef, "continue": go})


if __name__ == "__main__":
    {"cal": cal}[sys.argv[1]]()
