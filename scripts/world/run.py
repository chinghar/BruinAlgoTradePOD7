"""Peer-gap response in 21 markets. `cal`: 1995-2012. Rules: reports_world/PREREG.md."""
import hashlib, json, sys
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import numpy as np, pandas as pd
from netspec.edge import bt, seal, world as w

ROOT, OUT = seal.ROOT, seal.ROOT / "reports_world"
CODE = ["reports_world/PREREG.md", "src/netspec/edge/world.py", "scripts/world/run.py"]


def stats(o, F):
    x = o.net
    a, t, _ = bt.alpha(x, F.reindex(x.index), 6)
    e = x.cumsum()
    return dict(n=len(x), sr_gross=bt.sharpe(o.gross, 12), sr=bt.sharpe(x, 12), ann=x.mean() * 12, vol=x.std() * 12 ** .5, maxdd=(e - e.cummax().clip(lower=0)).min(), worst=x.min(),
                alpha=a * 12, t=t, cost=o.cost.mean() * 12, to=o.to.mean(), lev=o.lev.mean(), netexp=o.netexp.mean(), held=o.held.mean(), maxw=o.maxw.max())


def _run(a):
    u, f, B, FR, T, lo, hi, kw = a
    return w.backtest(u, f, B, FR, T, lo, hi, **kw)


def log(e):
    e["sha256"] = {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in CODE}
    with open(OUT / "trials.jsonl", "a") as fh:
        fh.write(json.dumps(e, default=float) + "\n")


def cal():
    a, b = "1995-01-01", "2012-12-31"
    d = w.load(1990, 2012); F = w.regional_factors(d)
    jobs, coef = {}, {}
    for name, peers, end, lo in (("FULL", True, b, a), ("RAW", False, b, a), ("SPLIT", True, "2003-12-31", "2004-01-01")):
        u, X = w.signals(d, peers)
        if name != "SPLIT":
            B, FR = w.prepare(u)
            if name == "FULL": keep = B, FR
        else:
            B, FR = keep
        m = (u.eom >= "1994-12-01").to_numpy()
        be, ts = w.fit(u[m].reset_index(drop=True), X[m].reset_index(drop=True), end)
        f = X.to_numpy() @ be.to_numpy(); T = w.horizon(u, f)
        coef[name] = dict(coef=be.to_dict(), t=ts.to_dict(), T=T)
        jobs[name] = (u, f, B, FR, T, lo, b, {})
    print(pd.DataFrame({k: pd.Series(c["t"]) for k, c in coef.items()}).round(1).T.to_string()); print("horizon months", {k: round(c["T"], 2) for k, c in coef.items()})
    with ProcessPoolExecutor(3, mp_context=mp.get_context("spawn")) as ex:
        O = dict(zip(jobs, ex.map(_run, jobs.values())))
        z = {k: jobs[k][:7] + (dict(bps=30.0, borrow=0.01, scale=O[k].attrs["scale"]),) for k in jobs}
        Z = dict(zip(z, ex.map(_run, z.values())))
    rows = {k: stats(o, F) for k, o in O.items()}
    rows.update({k + " stress": stats(o, F) for k, o in Z.items()})
    print(pd.DataFrame(rows).T.round(3).to_string())
    print("factor Sharpe", (F.loc[a:b].mean() / F.loc[a:b].std() * 12 ** .5).round(2).to_dict())
    print("FULL net by year %", (O["FULL"].net.groupby(O["FULL"].index.year).sum() * 100).round(1).to_dict())
    r = rows["FULL"]; go = bool(r["sr"] >= 1 and r["t"] >= 2 and rows["FULL stress"]["ann"] > 0)
    print("STOP BAR:", "continue" if go else "DROP")
    json.dump({k: {**coef[k], "scale": O[k].attrs["scale"]} for k in O}, open(OUT / "frozen.json", "w"), default=float)
    log({"mode": "cal", "results": rows, "continue": go})


if __name__ == "__main__":
    {"cal": cal}[sys.argv[1]]()
