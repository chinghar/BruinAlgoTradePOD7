"""`cal`: design screen 2005-2012. `test`: FULL once on 2013-2024. Rules: reports_ratchet/PREREG.md."""
import hashlib, json, os, sys
import numpy as np, pandas as pd
from netspec.edge import bt, cef, seal, ratchet as rt

OUT = seal.ROOT / "reports_ratchet"


def log(e):
    e["sha256"] = {f: hashlib.sha256((seal.ROOT / f).read_bytes()).hexdigest() for f in ("reports_ratchet/PREREG.md", "src/netspec/edge/ratchet.py", "scripts/ratchet/run.py")}
    with open(OUT / "trials.jsonl", "a") as fh:
        fh.write(json.dumps(e, default=float) + "\n")


def stats(o, base=None):
    f = cef.factors(o)[cef.FAC]
    al, t, _ = bt.alpha(o["net"], f if base is None else f.assign(base=base), 6)
    e = o["net"].cumsum()
    return dict(n=len(o), sr_gross=bt.sharpe(o["gross"], 12), sr_net=bt.sharpe(o["net"], 12), sr_lo=rt.lo_sharpe(o["net"]), ann_net=o["net"].mean() * 12, vol=o["net"].std() * 12 ** .5, maxdd=(e - e.cummax().clip(lower=0)).min(),
                worst=o["net"].min(), alpha=al * 12, t=t, cost=o["cost"].mean() * 12, held=o["n"].mean(), invested=o["inv"].mean(), pos=(o["net"] > 0).mean())


def table(M, a, b):
    H = {"NAIVE": rt.holdings(M, False), "FULL": rt.holdings(M)}
    nets = {k: rt.backtest(M, h, a, b) for k, h in H.items()}
    rows = {}
    for k, o in nets.items():
        z = rt.backtest(M, H[k], a, b, 2.0)
        rows[k] = {**stats(o), "stress_sr": bt.sharpe(z["net"], 12), "stress_ann": z["net"].mean() * 12}
    rows["FULL"]["t_over_NAIVE"] = stats(nets["FULL"], nets["NAIVE"]["net"])["t"]
    return rows, nets, H


def cal():
    M = rt.load(2012)
    y = pd.Series(M["days"][M["a"]].year).value_counts().sort_index().to_dict()
    print("SPACs by listing year", y, "| liquidated or merged:", int((M["end"] < len(M["days"])).sum()), "| median half-spread bps %.0f" % (np.nanmedian(M["hs"][np.isfinite(M["mid"])]) * 1e4))
    rows, nets, _ = table(M, "2005-01-01", "2012-12-31")
    print(pd.DataFrame(rows).T.round(3).to_string())
    r, o = rows["FULL"], nets["FULL"]
    print("FULL net by year %", (o.net.groupby(o.index.year).sum() * 100).round(1).to_dict(), "held", o.n.groupby(o.index.year).mean().round(0).to_dict())
    go = bool(r["sr_net"] >= 1 and r["t"] >= 2 and r["stress_ann"] > 0 and r["t_over_NAIVE"] >= 2)
    print("STOP BAR:", "continue" if go else "DROP")
    log({"mode": "cal", "results": rows, "continue": go})


def test():
    a, b = "2013-01-01", "2024-12-31"
    last = [json.loads(x) for x in open(OUT / "trials.jsonl")][-1]
    f = "src/netspec/edge/ratchet.py"
    assert last["mode"] == "cal" and last["sha256"][f] == hashlib.sha256((seal.ROOT / f).read_bytes()).hexdigest(), "model code changed since the screen"
    M = rt.load(2024)
    y = pd.Series(M["days"][M["a"]].year).value_counts().sort_index().to_dict()
    print("SPACs by listing year", y, "| last day", M["days"][-1].date(), "| median half-spread bps %.0f" % (np.nanmedian(M["hs"][np.isfinite(M["mid"])]) * 1e4))
    assert sum(v for k, v in y.items() if k >= 2013) >= 100 and M["days"][-1] <= pd.Timestamp(b), "data problem: stop before the run is used"
    os.close(os.open(OUT / "test_2013_2024.lock", os.O_CREAT | os.O_EXCL | os.O_WRONLY))  # one run only
    rows, nets, H = table(M, a, b)
    o = nets["FULL"]
    for n, c in (("FULL 2013-2018", o[o.index <= "2018-12-31"]), ("FULL 2019-2024", o[o.index > "2018-12-31"])):
        rows[n] = stats(c)
    print(pd.DataFrame(rows).T.round(3).to_string())
    for k in nets:
        g = nets[k].groupby(nets[k].index.year)
        print(k, "net by year %", (g.net.sum() * 100).round(1).to_dict(), "held", g.n.mean().round(0).astype(int).to_dict())
    r = rows["FULL"]
    bar = {"1 net Sharpe >= 1": r["sr_net"] >= 1, "1b Lo Sharpe >= 1": r["sr_lo"] >= 1, "2 alpha t >= 2": r["t"] >= 2, "3 halves > 0": min(rows["FULL 2013-2018"]["ann_net"], rows["FULL 2019-2024"]["ann_net"]) > 0,
           "3b stress > 0": r["stress_ann"] > 0, "4 physics t >= 2": r["t_over_NAIVE"] >= 2}
    bar = {k: bool(v) for k, v in bar.items()}
    print(bar, "PASS" if all(bar.values()) else "FAIL")
    o.to_csv(OUT / "test_monthly.csv")
    log({"mode": "test", "override": True, "results": rows, "bar": bar})


if __name__ == "__main__":
    {"cal": cal, "test": test}[sys.argv[1]]()
