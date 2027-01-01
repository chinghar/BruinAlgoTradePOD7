"""Share-class pairs. `cal`: book 1999-2012, refitted on past data only. Rules: reports_twins/PREREG.md."""
import hashlib, json, sys
import numpy as np, pandas as pd
from netspec.edge import bt, seal, twins as t

ROOT, OUT = seal.ROOT, seal.ROOT / "reports_twins"
CODE = ["reports_twins/PREREG.md", "src/netspec/edge/twins.py", "scripts/twins/run.py"]


def stats(o, F, base=None):
    m = t.monthly(o); x = m.net; G = F.reindex(x.index); e = x.cumsum()
    a, tt, _ = bt.alpha(x, G, 6)
    r = dict(n=len(x), gross=bt.sharpe(m.gross, 12), sr=bt.sharpe(x, 12), ann=x.mean() * 12, vol=x.std() * 12 ** .5, maxdd=(e - e.cummax().clip(lower=0)).min(), worst=x.min(), pos=(x > 0).mean(), alpha=a * 12, t=tt,
             cost=m.cost.mean() * 12, borrow=m.borrow.mean() * 12, to_yr=m.to.mean() * 12, side=m.side.mean(), held=m.held.mean(), pairs=m.pairs.mean(), cap_musd=o.attrs.get("cap_musd"))
    if base is not None:
        r["t_plain"] = bt.alpha(x, G.assign(PLAIN=t.monthly(base).net), 6)[1]
    return r


def log(e):
    e["sha256"] = {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in CODE}
    with open(OUT / "trials.jsonl", "a") as fh:
        fh.write(json.dumps(e, default=float) + "\n")


def table(Q, f, T, a, b):
    S = dict(mult=1.5, borrow=.06); F = t.factors(Q)
    O = {"PLAIN": t.book(Q, a=a, b=b), "PLAIN stress": t.book(Q, a=a, b=b, **S), "FULL": t.book(Q, f, T, a, b), "FULL stress": t.book(Q, f, T, a, b, **S)}
    R = {k: stats(o, F, O["PLAIN" + k[4:]] if k.startswith("FULL") else None) for k, o in O.items()}
    print(pd.DataFrame(R).T.astype(float).round(3).to_string())
    for k in ("FULL", "PLAIN"):
        print(k, "net % by year", (O[k].net.groupby(O[k].index.year).sum() * 100).round(1).to_dict())
    return O, R


def cal():
    W, pairs = t.load(1997, 2012); Q = t.panel(W, pairs); f, T, B = t.forecasts(Q)
    print("response of the next 10 days\n", B.assign(T=pd.Series(T)).iloc[[0, 4, 9, 13]].round(3).to_string())
    O, R = table(Q, f, T, "1999-01-01", "2012-12-31")
    r = R["FULL"]; go = bool(r["sr"] >= 1 and r["t"] >= 2 and R["FULL stress"]["ann"] > 0 and r["t_plain"] >= 2)
    print("STOP BAR:", "continue" if go else "DROP")
    log({"mode": "cal", "results": R, "continue": go})


if __name__ == "__main__":
    {"cal": cal}[sys.argv[1]]()
